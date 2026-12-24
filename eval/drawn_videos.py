"""Are the solver's 95% ranges honest? Drawn videos know where their camera was, so they can tell.

One video is 80 pictures of one arm, in one room, seen by one camera, moving the way a real arm once moved. The network
finds the joints, the C++ solver finds the camera, and the truth says how far off it is and whether the range held it.
100 videos are for tuning. The other 300 are scored once, after the rules are frozen (git tag `ranges-frozen`).
The ranges turned out too careful, so they were set again on all 400 and proven on 300 new videos (set `score2`, tag `ranges-frozen-2`).

    python eval/drawn_videos.py draw tune       # about 3 minutes with 8 processes; `score` takes three times as long
    python eval/drawn_videos.py find tune       # needs the graphics card
    python eval/drawn_videos.py solve tune
"""
import functools
import json
import subprocess
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, uniform_filter

from armcam import door, draw
from armcam.arm import load, load_arm, points, sagged, turn
from armcam.camera import Lens, project
from armcam.clips import fetch_dataset, practice
from armcam.models import DATA, ROOT
from armcam.solve import INSIDE_95, load_rules, log_at

FPS, PICTURES, CONVENTION = 30, 80, draw.CONVENTION
MOTOR_STEP = 360 / 4096                                # degrees; the motors can't report anything finer
VISIBLE_PICTURES, VISIBLE_POINTS, MOVING_CM = 40, 3, 15
HOME, RESULTS = DATA / "drawn_videos", ROOT / "runs" / "drawn_videos"
# Zero errors and give of the nine practice arms, as part 1 solved them. They turn a log into the pose the arm really had.
STOOD = {"dice2": ([1.7, -5.8, -9.8, 8, 3.5], .2), "dorayaki": ([-2.1, -6.7, -6.9, 2.4, 3.8], 6.8), "rasmus": ([1.1, -5.8, -3.2, 1.3, 4.1], 1.1),
         "mwuqiu": ([10.9, .2, -6.5, 4.7, -5.7], -.3), "voic": ([-4.9, 1.6, 1.8, -4.3, -1.6], .6), "dragon": ([-2.5, 5.5, -2, -5.8, -2.2], .7),
         "cscsxx": ([-.8, 5.6, -1.7, 1.1, 2.4], 1.4), "aractingi": ([-4.9, -2.1, -4.2, -5.8, 13], -.3), "mohamedal": ([0, -1.1, -6.1, 3.1, 12.5], 2.3)}


@dataclass(frozen=True)
class Set:
    seed: int
    count: int
    episodes: range          # the network trained on poses from episodes 0 to 11
    split: str
    photo_range: slice = slice(None)
    tag: str = ""            # a set with a tag is scored once, with the rules that carry it
    arms: tuple = tuple(STOOD)

    def photos(self):
        return draw.photos(self.split)[self.photo_range]


SETS = {"tune": Set(20261225, 100, range(12, 17), "check", slice(0, 125)),
        "score": Set(20261224, 300, range(17, 30), "check", slice(125, 500), "ranges-frozen"),
        "score2": Set(20261226, 300, range(30, 50), "new", tag="ranges-frozen-2", arms=tuple(t for t in STOOD if t not in ("aractingi", "mohamedal")))}     # those two have 30 episodes


class Dice(draw.Dice):
    """Random choices for one part of one video. The same part makes the same choices in every picture."""

    def __init__(self, which, k, part):
        super().__init__(0, "check")
        self.g, self.photos = np.random.default_rng([SETS[which].seed, k, *part.encode()]), SETS[which].photos()


# ---- one video -------------------------------------------------------------------------------------------------------

@dataclass
class Video:
    which: str
    k: int
    arm: str
    source: str              # which real recording lent its movement
    stood: np.ndarray        # (T,6) how the arm really stood, written as a log without any error
    log: np.ndarray          # (T,6) what its motors reported
    frames: np.ndarray       # (80,)
    aim: tuple               # camera place, what it looks at, roll
    truth: dict

    @property
    def lens(self):
        return Lens(self.truth["focal_px"], self.truth["k1"], (draw.W, draw.H))

    @property
    def poses(self):
        """How the arm stands in each picture: the video lags behind the log."""
        return log_at(self.stood, self.frames - self.truth["delay_ms"] / 1000 * FPS)[0]

    @property
    def moves_cm(self):
        tip = points(load_arm(self.arm), self.poses)[:, 7]
        return float(np.linalg.norm(tip[:, None] - tip[None], axis=-1).max() * 100)


@functools.cache
def _logs(tag, episode):
    import pyarrow.parquet as pq
    r, file = next(r for r in practice() if r.tag == tag), f"data/chunk-000/episode_{episode:06d}.parquet"
    home = fetch_dataset(r.dataset, [file])
    return np.array(pq.read_table(home / file, columns=["observation.state"])["observation.state"].to_pylist(), float)


def plan(which, k, give=None) -> Video:
    """Every choice that makes video k, without drawing anything. A set `give` is only for the tests."""
    dice, side = Dice(which, k, "movement"), SETS[which]
    g, tags = dice.g, side.arms
    name, tag, episode = "so101" if dice.chance(.42) else "so100", tags[g.integers(len(tags))], int(g.choice(side.episodes))
    arm, log = load_arm(name), _logs(tag, episode)
    length = min(len(log), int(g.integers(250, 900)))
    first = int(g.integers(len(log) - length + 1))
    their_zeros, their_give = STOOD[tag]
    stood = sagged(arm, log[first:first + length], their_give, CONVENTION)
    stood[:, :5] -= their_zeros

    zeros, drawn, delay_ms = g.uniform(-12, 12, 5), g.uniform(0, 6), g.uniform(0, 200)
    give = drawn if give is None else give
    log = stood.copy()                                      # the motors report the true pose, plus their zero errors, minus what gave way
    log[:, :5] += zeros - give * load(arm, stood, CONVENTION) * arm.conventions[CONVENTION]["sign"]
    log[:, :5] = np.round(log[:, :5] / MOTOR_STEP) * MOTOR_STEP
    frames = np.linspace(0, length - 1, PICTURES).astype(int)
    X = points(arm, log_at(stood, frames - delay_ms / 1000 * FPS)[0], convention=CONVENTION)

    dice = Dice(which, k, "camera")
    g = dice.g
    while True:                                             # the same kind of places as in training, but with a lens of 400 to 900 px at 640 wide
        focal, k1 = g.uniform(400, 900), g.uniform(-.1, .05)
        at = X.mean((0, 1)) + g.normal(0, [.06, .06, .05])
        up, around = np.radians(g.uniform(-4, 88) if dice.chance(.6) else g.uniform(5, 40)), g.uniform(0, 2 * np.pi)
        far, roll = g.uniform(.14, .62) * focal / 240 * .62, g.normal(0, .08)
        place = at + far * np.array([np.cos(up) * np.cos(around), np.cos(up) * np.sin(around), np.sin(up)])
        if place[2] < .03 or np.linalg.norm(place - X, axis=-1).min() < .09:
            continue
        R, lens = _facing(place, at, roll), Lens(focal * draw.W / 640, k1, (draw.W, draw.H))
        uv, ahead = project(X, lens, R, -R @ place), ((X - place) @ R[2]) > .02
        if ((ahead & (uv > 0).all(-1) & (uv < lens.size).all(-1)).sum(1) >= 5).mean() >= .5:
            break
    axis, base = arm.rotation[0] @ arm.axis[0], arm.position[0]
    by_log = base + turn(axis, np.radians([arm.conventions[CONVENTION]["sign"][0] * zeros[0]]))[0] @ (place - base)
    truth = dict(camera_arm=by_log.tolist(), camera_base=place.tolist(), R=R.tolist(), focal_px=lens.focal_px, k1=k1, delay_ms=delay_ms,
                 zeros_deg=zeros.tolist(), give=give)
    return Video(which, k, name, f"{tag} {episode}", stood, log, frames, (place, at, roll), truth)


def _facing(place, at, roll):
    """World-to-camera rotation (x right, y down, z ahead), as Stage.look turns its camera."""
    z = (place - at) / np.linalg.norm(place - at)
    x = np.cross([0, 0, 1.], z)
    x /= np.linalg.norm(x)
    y, c, s = np.cross(z, x), np.cos(roll), np.sin(roll)
    return np.stack([c * x + s * y, -(c * y - s * x), -z])


def _bend(lens):
    """Where each pixel of a bent picture comes from in a straight one, and how much wider the straight one has to look."""
    u, v = np.meshgrid(np.arange(draw.W) + .5 - draw.W / 2, np.arange(draw.H) + .5 - draw.H / 2)
    bent = np.hypot(u, v) / lens.focal_px
    straight = bent.copy()
    for _ in range(30):
        straight = bent / (1 + lens.k1 * straight ** 2)
    wider = (straight / bent).max()
    scale = straight / bent / wider
    return np.stack([v * scale + draw.H / 2 - .5, u * scale + draw.W / 2 - .5]), wider


def paint(video: Video, i: int, extras=()):
    """Picture i before the camera's own faults, and how many of the 12 points can be seen in it."""
    dice, s, pose = (lambda part: Dice(video.which, video.k, part)), draw.stage(video.arm), video.poses[i]
    from_where, wider = _bend(video.lens)
    place, at, roll = video.aim
    lowest = points(s.arm, video.poses, convention=CONVENTION)[:, :10, 2].min()
    s.model.geom_pos[s.table][2] = min(-.0024 if video.arm == "so101" else 0, lowest - .002)      # no arm reaches through its table
    s.pose(pose)
    gloss, too_bright = draw._paint_arm(dice("arm"), s)
    s.look(place, at, 2 * np.degrees(np.arctan(draw.H / 2 / (video.lens.focal_px / wider))), roll)
    color, number, depth = s.render([*draw._things(dice("things"), s), *extras], gloss)
    seen = int(s.labels(depth)[:, 3].sum())
    solid = np.isin(number, s.visual) | (number == draw.EXTRA)
    color, edge = draw._clean_edges(color, solid)
    table = dice("table")
    color, there = draw._table(table, s, color, number == s.table)
    if too_bright > 1:
        color = color * np.where(solid, too_bright, dice("light").g.uniform(.4, 1))[..., None]
    behind, room = (number < 0) | ((number == s.table) & ~there), dice("room")
    im = np.where(behind[..., None], room.photo(draw.W, draw.H) * room.g.uniform(.4, 1.1), np.clip(color, 0, 1))
    im[edge] = uniform_filter(im, (3, 3, 0))[edge]
    im = np.stack([map_coordinates(im[..., c], from_where, order=1, mode="nearest") for c in range(3)], -1)
    return im, seen, too_bright


def picture(video: Video, i: int) -> np.ndarray:
    im, _, too_bright = paint(video, i)
    return _finish(video, i, im, too_bright)


def _finish(video, i, im, too_bright):
    """What the camera adds: a thing right in front of it that never moves, blur, wrong colors, and new grain in every picture."""
    where = np.column_stack([project(points(load_arm(video.arm), video.poses[:1])[0], video.lens, np.array(video.truth["R"]),
                                     -np.array(video.truth["R"]) @ video.truth["camera_base"]), np.ones((12, 2))])
    im, _ = draw._cover(Dice(video.which, video.k, "cover"), im, where)
    return draw._camera_faults(Dice(video.which, video.k, "faults"), im, too_bright, noise=np.random.default_rng([SETS[video.which].seed, video.k, 999, i]))


def problem(video: Video, found) -> dict:
    """What the solver gets to see: the points, the log, and nothing about the truth."""
    return door.problem(found, video.log, FPS, (draw.W, draw.H), load_arm(video.arm), load_rules(), CONVENTION)


# ---- all of them -----------------------------------------------------------------------------------------------------

def _draw_one(job):
    which, k = job
    home = HOME / which / f"{k:03d}"
    if (home / "video.json").exists():
        return
    home.mkdir(parents=True, exist_ok=True)
    v, seen = plan(which, k), []
    quality = int(Dice(which, k, "file").g.integers(45, 95))
    for i in range(PICTURES):
        im, count, too_bright = paint(v, i)
        Image.fromarray(_finish(v, i, im, too_bright)).save(home / f"{i:02d}.jpg", quality=quality)
        seen.append(count)
    about = dict(arm=v.arm, source=v.source, visible=sum(c >= VISIBLE_POINTS for c in seen) >= VISIBLE_PICTURES, moving=v.moves_cm >= MOVING_CM,
                 moves_cm=v.moves_cm, truth=v.truth)
    (home / "video.json").write_text(json.dumps(about, indent=1), encoding="utf-8")


def draw_all(which):
    SETS[which].photos()
    for tag in SETS[which].arms:
        for episode in SETS[which].episodes:
            _logs(tag, episode)
    with ProcessPoolExecutor(8) as pool:
        for k, _ in enumerate(pool.map(_draw_one, [(which, k) for k in range(SETS[which].count)])):
            if k % 25 == 24:
                print(f"{k + 1} videos drawn", flush=True)


class _Everything:
    """All pictures of a set, one after the other, as if they were one long clip."""
    size = (draw.W, draw.H)

    def __init__(self, which):
        self.files = [HOME / which / f"{k:03d}" / f"{i:02d}.jpg" for k in range(SETS[which].count) for i in range(PICTURES)]

    def walk(self, indices):
        with ThreadPoolExecutor(4) as pool:
            for first in range(0, len(indices), 256):
                some = indices[first:first + 256]
                yield from zip(some, pool.map(lambda i: np.asarray(Image.open(self.files[i])), some))


def find_all(which):
    from armcam.finder import find
    clip = _Everything(which)
    f = find(clip, range(len(clip.files)), batch=64)
    for k in range(SETS[which].count):
        rows = slice(k * PICTURES, (k + 1) * PICTURES)
        np.savez(HOME / which / f"{k:03d}" / "found.npz", xy=f.xy[rows], sigma=f.sigma[rows], seen=f.seen[rows])
    print(f"points found in {len(clip.files)} pictures")


def problem_of(which, k):
    from armcam.finder import Found
    v = plan(which, k)
    with np.load(HOME / which / f"{k:03d}" / "found.npz") as z:
        return problem(v, Found(v.frames, z["xy"], z["sigma"], z["seen"]))


def frozen(tag, rules=ROOT / "eval" / "rules.toml") -> bool:
    """Are these the very rules that carry this git tag?"""
    then = subprocess.run(["git", "show", f"{tag}:eval/rules.toml"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    return then.returncode == 0 and tomllib.loads(then.stdout) == tomllib.loads(rules.read_text(encoding="utf-8"))


def _rules(which):
    """The tuning videos are solved without any widening, because the widening gets worked out from them."""
    rules = load_rules()
    if which == "tune":
        rules["ranges"]["widen"] = 1.
    return rules


def _only_once(which, name):
    if not SETS[which].tag:
        return
    if (RESULTS / f"{name}.json").exists():
        raise SystemExit(f"the 300 are scored once, and that's already done: {RESULTS / name}.json")
    if not frozen(SETS[which].tag):
        raise SystemExit(f"the 300 are scored once, and only with the rules that carry the git tag {SETS[which].tag}")


def _save(name, rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")


def solve_all(which, save=True):
    """Every video's answer from the points alone, next to its truth."""
    _only_once(which, which)
    rules = _rules(which)

    def one(k):
        p = problem_of(which, k)
        about = json.loads((HOME / which / f"{k:03d}" / "video.json").read_text(encoding="utf-8"))
        return dict(about, k=k, answer=door.cpp(p | {"rules": rules}))
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(one, range(SETS[which].count)))
    if save:
        _save(which, rows)
    return rows


def _outline_one(job):
    from armcam.finder import Found
    from armcam.outline import sharpen
    which, k, row = job
    v, folder = plan(which, k), HOME / which / f"{k:03d}"
    at = {int(f): folder / f"{i:02d}.jpg" for i, f in enumerate(v.frames)}
    clip = SimpleNamespace(log=v.log, fps=FPS, size=(draw.W, draw.H), walk=lambda some: ((int(f), np.asarray(Image.open(at[int(f)]))) for f in some))
    with np.load(folder / "found.npz") as z:
        found = Found(v.frames, z["xy"], z["sigma"], z["seen"])
    return row | {"answer": door.as_dict(sharpen(door.answer(row["answer"]), found, clip, load_arm(v.arm), _rules(which)))}


def outline_all(which):
    """The same videos, with the camera also lined up with the arm's outline in the pictures. Starts from what solve_all saved."""
    _only_once(which, f"{which}-outline")
    rows = json.loads((RESULTS / f"{which}.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(_outline_one, [(which, r["k"], r) for r in rows]))
    _save(f"{which}-outline", rows)
    return rows


def off(row):
    """How far off the camera is, in cm, and as a share of how far its 95% region reaches in that direction."""
    a = row["answer"]
    miss = np.subtract(a["camera_arm"], row["truth"]["camera_arm"])
    return np.linalg.norm(miss) * 100, float(np.sqrt(miss @ np.linalg.solve(np.array(a["camera_cov"]), miss) / INSIDE_95))


def score(rows) -> dict:
    answered = [r for r in rows if r["answer"]["status"] == "answer"]
    could = [r for r in rows if r["visible"] and r["moving"]]
    far = [off(r) for r in answered]
    outside = sum(share > 1 for _, share in far)
    done = sum(r["answer"]["status"] == "answer" for r in could)
    return dict(videos=len(rows), answered=len(answered), outside=outside, share_outside=outside / max(len(answered), 1),
                could_answer=len(could), share_answered=done / max(len(could), 1), typical_cm=float(np.median([cm for cm, _ in far] or [np.nan])),
                worst=[r.get("k") for _, r in sorted(zip(far, answered), key=lambda x: -x[0][1])[:10]])


if __name__ == "__main__":
    step, which = sys.argv[1:]
    done = {"draw": draw_all, "find": find_all, "solve": solve_all, "outline": outline_all}[step](which)
    if step in ("solve", "outline"):
        print(json.dumps(score(done), indent=1))
