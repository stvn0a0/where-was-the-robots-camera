"""Work out what the page shows. Needs the trained point finder.

usage: python page/build.py game        the two cameras: the arm as each would see it, and how far off each one is in every frame
       python page/build.py solve       the recordings a visitor can solve: what the network found, and the answers to expect
       python page/build.py ten         the final test: every number from its saved result, and one marked picture of each recording
       python page/build.py steps       the four pictures that explain the tool (needs the drawn pictures and the C++ solver)
       python page/build.py readme      the moving picture at the top of README.md, from what `game` made
       python page/build.py licenses    the licenses of everything in the page (needs the C++ build and Emscripten)
"""
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent          # what the page is made from. Only site/ gets published.
SITE = HERE.parent / "site"
CLIP, SOLVE, TEN, STEPS = (SITE / name for name in ("clip", "solve", "ten", "steps"))
MOVING = SITE.parent / "docs" / "two-cameras.gif"
FIRST, LAST = 2, 240        # the log doesn't cover the first two frames; after the last, the gripper seems to lean on the base
STILL = 235                 # the picture the page opens with, counted in the recording
OTHER_FOCAL = 660           # the wrong camera's lens, in pixels
HEIGHT = 360                # the bottom of the video is empty table
JOINTS = 6                  # the first six points are the two sides of the shoulder, elbow and wrist
SOLVABLE = {                # what it's called on the page, what happens in it, and the frame shown before anything plays
    "dice2": ("Green arm", "puts a cube on a plate", 170),
    "r06": ("White arm", "puts a brick in a box", 112),
    "r08": ("Blue arm", "puts a cup on a ring", 319),
    "r04": ("Black arm", "puts a bottle in a box", 141),
    "r03": ("Gray arm", "moves a small block", 125)}
REMARKS = {"r03": "This video is mirrored, so no camera can match it. The tool doesn’t know that. It only knows that it isn’t sure."}

NOT_SHOWN = {"r02"}         # still in the public collection, but its owner has taken the dataset itself down
SOMEBODY = {"r07": {13, 40, 66, 93}, "r10": {614}}      # marked pictures with a hand in them
BLURRED = {"r05": (541, 0, 640, 200)}                   # a hand and framed photos on a shelf
DRAWINGS = ("0/00112", "0/00238", "0/00252", "0/00378")  # four without a background photo, as those have licenses of their own
START_SHOWN = 1                                         # one of the cameras the solver starts from
SHORT = 3                                               # seconds of the green arm that aren't enough
ROOM_AROUND, NARROWEST = 36, 420        # around the arm in a picture of the ten, in pixels


def calmed(values, reach=2):
    """The median over a few neighboring frames."""
    n = len(values)
    return np.array([np.median(values[max(0, i - reach):i + reach + 1]) for i in range(n)])


def simpler(line, off=.35):
    """The same line with fewer points, nowhere more than `off` pixels from the old one (Douglas-Peucker)."""
    keep, todo = {0, len(line) - 1}, [(0, len(line) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        way, between = line[b] - line[a], line[a + 1:b] - line[a]
        long = np.linalg.norm(way)
        far = np.abs(way[0] * between[:, 1] - way[1] * between[:, 0]) / long if long > 1e-9 else np.linalg.norm(between, axis=1)
        if far.max() > off:
            k = a + 1 + int(far.argmax())
            keep.add(k)
            todo += [(a, k), (k, b)]
    return line[sorted(keep)]


def packed(line):
    """Tenths of a pixel: the first point, then only the steps. Half the size of plain numbers."""
    whole = np.round(np.asarray(line) * 10).astype(int)
    return np.concatenate([whole[:1], np.diff(whole, axis=0)]).ravel().tolist()


def joint_misses(answer, arm, found, log, fps):
    """(n,) how far the drawn joints typically are from the found ones, whichever side of a joint is nearer."""
    from armcam.solve import drawn_points
    drawn = drawn_points(answer, arm, log, fps, found.frames)[:, :JOINTS]
    apart = np.linalg.norm(drawn[:, :, None] - found.xy[:, None, :JOINTS], axis=-1)
    miss = np.stack([np.minimum(apart[:, k, k], apart[:, k, k ^ 1]) for k in range(JOINTS)], 1)
    return np.median(miss, axis=1)


def save_clip(clip, frames, path, high=HEIGHT, crf="22"):
    """H.264, because older iPhones and Macs can't play the recording's AV1; a full picture every 10 frames, to jump around."""
    import av
    with av.open(str(path), "w", options={"movflags": "faststart"}) as out:
        v = out.add_stream("libx264", rate=Fraction(clip.fps).limit_denominator(1000), options={"crf": crf, "preset": "slow", "g": "10"})
        v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = clip.size[0], high, "yuv420p"
        for _, picture in clip.walk(frames):
            out.mux(v.encode(av.VideoFrame.from_ndarray(picture[:high], format="rgb24")))
        out.mux(v.encode())


def save(path, what):
    path.write_text(json.dumps(what, separators=(",", ":")), encoding="utf-8", newline="\n")


def shorter(problem):
    """The same problem with fewer digits: hundredths of a pixel, thousandths of a degree. Moves the camera by less than 0.02 mm."""
    digits = {"log": 3, "xy": 2, "sigma": 2, "seen": 3}
    return problem | {k: np.round(np.array(problem[k], float), n).tolist() for k, n in digits.items()}


def solve_page():
    """For each recording: the problem as the browser gets it, the C++ solver's answer to it, and the whole tool's, outline step included."""
    from PIL import Image

    from armcam import door
    from armcam.arm import load_arm
    from armcam.clips import final, load_clip, practice
    from armcam.finder import Found, find
    from armcam.gate import answered
    from armcam.models import ROOT
    from armcam.solve import load_rules
    SOLVE.mkdir(exist_ok=True)
    where, told, gate = {r.tag: r for r in practice() + final()}, [], ROOT / "runs" / "gate"
    scored = json.loads((gate / "final.json").read_text(encoding="utf-8"))["answers"]
    for tag, (title, does, still) in SOLVABLE.items():
        clip = load_clip(tag)
        if tag in scored:                          # nothing from the test is worked out a second time
            with np.load(gate / f"final-{tag}.npz") as z:
                found, full = Found(z["frames"], z["xy"], z["sigma"], z["seen"]), scored[tag]
        else:
            found = find(clip, np.arange(len(clip)), weights=ROOT / "runs" / "finder" / "finder.pt")
            full = door.as_dict(answered(found, clip))
        problem = shorter(door.problem(found, clip.log, clip.fps, clip.size, load_arm("so100"), load_rules()))
        quick = door.cpp(problem)
        save(SOLVE / f"{tag}.json", {"problem": problem, "quick": quick, "full": full})
        save_clip(clip, range(len(clip)), SOLVE / f"{tag}.mp4", clip.size[1], "25" if len(clip) < 600 else "29")
        Image.fromarray(clip.frames([still])[0]).save(SOLVE / f"{tag}.jpg", quality=85)
        told.append({"tag": tag, "title": title, "does": does, "by": where[tag].account, "dataset": where[tag].dataset, "license": "Apache-2.0",
                     "changed": "converted to another video format", "seconds": round(len(clip) / clip.fps, 1), "size": list(clip.size),
                     "still": still, "status": quick["status"]} | ({"remark": REMARKS[tag]} if tag in REMARKS else {}))
        print(tag, quick["status"], quick["reason"], {p.suffix: f"{p.stat().st_size / 1e3:.0f} KB" for p in SOLVE.glob(f"{tag}.*")})
    save(SOLVE / "index.json", told)


def path(lines):
    """Closed lines as an SVG path, in whole pixels."""
    return "".join("M" + "L".join(f"{x:.0f} {y:.0f}" for x, y in simpler(np.asarray(line, float), .7)) + "Z" for line in lines if len(line) > 2)


def around(points, size):
    """A 4:3 piece of the picture with all these points in it: left, top, width, height."""
    low, high = np.clip(points.min(0) - ROOM_AROUND, 0, size), np.clip(points.max(0) + ROOM_AROUND, 0, size)
    wide = min(max(high[0] - low[0], 4 / 3 * (high[1] - low[1]), NARROWEST), size[0], 4 / 3 * size[1])
    box = np.array([wide, .75 * wide])
    corner = np.clip((low + high) / 2 - box / 2, 0, size - box)
    return [int(x) for x in (*corner, *box)]


def the_typical_picture(clear, off, typical, but=()):
    """The marked picture whose miss is closest to the recording's typical one, so nobody chose a flattering one."""
    frames = sorted({m["frame"] for m in clear} - set(but))
    each = {f: np.median([o for m, o in zip(clear, off) if m["frame"] == f]) for f in frames if sum(m["frame"] == f for m in clear) > 1}
    return min(each, key=lambda f: (abs(each[f] - typical), f))


def ten():
    from PIL import Image, ImageFilter
    from scipy.stats import beta

    from armcam import gate
    from armcam.arm import facing, load_arm, sagged
    from armcam.camera import Lens
    from armcam.clips import final, final_file, load_clip
    from armcam.models import ROOT
    from armcam.outline import drawn_lines
    from armcam.solve import Answer, drawn_points, log_at
    sys.path.insert(0, str(ROOT))              # `eval` isn't installed, it's only a folder here
    from eval.final import FOLDER, the_file
    saved = json.loads((ROOT / "runs" / "gate" / "final.json").read_text(encoding="utf-8"))
    key = json.loads((ROOT / "marker" / "out" / "key-final.json").read_text(encoding="utf-8"))
    by_clip, _ = gate.sort_marks(json.loads(the_file(FOLDER).read_text(encoding="utf-8")), key)
    arm, where, picks, rows = load_arm("so100"), {r.tag: r for r in final()}, final_file(), []
    collection = {a: "v1" for a in picks["accounts"]} | {a: more["collection"][-2:] for more in picks["after"] for a in more["accounts"]}
    TEN.mkdir(exist_ok=True)
    for tag, s in saved["clips"].items():
        a, clip = saved["answers"][tag], load_clip(tag)
        answer = Answer(a["status"], a["reason"], Lens(a["lens"]["focal_px"], a["lens"]["k1"], tuple(a["lens"]["size"])), a["focal_px"], np.array(a["R"]),
                        np.array(a["t"]), zeros_deg=np.array(a["zeros_deg"]), delay_ms=a["delay_ms"], give=a["give"], convention=a["convention"])
        clear = [m for m in by_clip[tag] if m["kind"] == "clear"]
        log, frames, joint = np.asarray(clip.log, float), np.array([m["frame"] for m in clear]), np.array([gate.JOINTS.index(m["joint"]) for m in clear])
        then, _ = log_at(sagged(arm, log, answer.give), frames - answer.delay_ms / 1000 * clip.fps)
        side = facing(arm, then, -answer.R.T @ answer.t, answer.zeros_deg)[np.arange(len(clear)), joint]
        drawn = drawn_points(answer, arm, log, clip.fps, frames)[np.arange(len(clear)), 2 * joint + side]
        off = np.linalg.norm(drawn - [[m["x"], m["y"]] for m in clear], axis=1) * 640 / clip.size[0]
        assert abs(np.median(off) - s["typical_px"]) < 1e-6
        frame = the_typical_picture(clear, off, s["typical_px"], SOMEBODY.get(tag, ()))
        lines, marks = drawn_lines(answer, arm, log, clip.fps, [frame])[0], np.array([[m["x"], m["y"]] for m in clear if m["frame"] == frame])
        x, y, w, h = box = around(np.concatenate([*lines, marks]), np.array(clip.size))
        if tag not in NOT_SHOWN:
            picture = Image.fromarray(clip.frames([frame])[0])
            if tag in BLURRED:
                picture.paste(picture.crop(BLURRED[tag]).filter(ImageFilter.GaussianBlur(8)), BLURRED[tag])
            picture.crop((x, y, x + w, y + h)).save(TEN / f"{tag}.jpg", quality=80)
        unknown = a["reason"].startswith("the points don't match")            # then no camera is worth telling
        by, dataset = (None, None) if tag in NOT_SHOWN else (where[tag].account, where[tag].dataset)
        rows.append(dict(tag=tag, by=by, dataset=dataset, collection=collection.get(where[tag].account), clear=s["clear"], miss_px=round(s["typical_px"], 4), status=s["status"],
                         reason=a["reason"], good=s["status"] == "answer" and s["typical_px"] <= gate.PASS_PX and s["clear"] >= gate.CLEAR_NEEDED,
                         far_cm=None if unknown else round(100 * float(np.linalg.norm(a["camera_arm"]))), reach_cm=None if unknown else round(a["width_cm"]),
                         shown=tag not in NOT_SHOWN, frame=frame, box=box, drawn=path(lines), marks=np.round(marks).astype(int).tolist()))
        print(tag, frame, box, len(rows[-1]["drawn"]), "characters")
    good, n = sum(r["good"] for r in rows), len(rows)
    answered = [r["miss_px"] for r in rows if r["status"] == "answer"]
    told = dict(verdict=dict(fail="failed", **{"pass": "passed"})[saved["verdict"]], good=good, of=n, needed=gate.GOOD_NEEDED, limit_px=gate.PASS_PX,
                answered=len(answered), refused=n - len(answered), least_px=f"{min(answered):.1f}", most_px=f"{max(answered):.1f}",
                own_px=round(saved["his_own_difference_px"], 2), share_from=round(100 * beta.ppf(.025, good, n - good + 1)), share_to=round(100 * beta.ppf(.975, good + 1, n - good)),
                read=picks["read"], taken=len(picks["clip"]), passed_over=picks["read"] - len(picks["clip"]), ten=rows)
    save(HERE / "results.json", told)
    fill()


def ten_shown(results):
    """The ten recordings as a list for the page, in the order they were picked."""
    out = []
    for n, r in enumerate(results["ten"], 1):
        x, y, w, h = r["box"]
        refused = r["status"] == "cannot tell"
        picture = (f'<img src="ten/{r["tag"]}.jpg" width="{w}" height="{h}" loading="lazy" alt="Recording {n}: a robot arm with the drawn arm over it.">'
                   if r["shown"] else "")
        rings = "".join(f'<circle cx="{a}" cy="{b}" r="9"/>' for a, b in r["marks"])
        camera = "doesn’t match the arm model" if r["reach_cm"] is None else f'could be {r["reach_cm"]} cm off' if refused else f'its 95% range: {r["reach_cm"]} cm'
        out.append(f'<li class="{"refused" if refused else "answered"}" data-tag="{r["tag"]}"><div class="shot">{picture}'
                   f'<svg viewBox="{x} {y} {w} {h}" aria-hidden="true"><path d="{r["drawn"]}"/>{rings}</svg></div>'
                   f'<p><b>{"Cannot tell" if refused else "Answer"}</b> <span>{r["miss_px"]:.1f} px from my marks</span> <span>{camera}</span></p></li>')
    return '<ol class="ten">\n' + "\n".join(out) + "\n</ol>"


def first_part(problem, seconds):
    """The same problem with only the pictures from the first seconds, as the page's slider cuts it."""
    keep = [f < seconds * problem["fps"] for f in problem["frames"]]
    return problem | {k: [x for x, ok in zip(problem[k], keep) if ok] for k in ("frames", "xy", "sigma", "seen")}


def steps():
    from PIL import Image

    from armcam import door
    from armcam.arm import load_arm, points
    from armcam.camera import Lens
    from armcam.clips import load_clip
    from armcam.finder import Found
    from armcam.models import ROOT
    from armcam.outline import drawn_lines
    from armcam.solve import Answer, _prepare, _starts, load_rules
    STEPS.mkdir(exist_ok=True)
    saved, clip, arm, rules = json.loads((SOLVE / "dice2.json").read_text(encoding="utf-8")), load_clip("dice2"), load_arm("so100"), load_rules()
    problem, whole, frame = saved["problem"], saved["quick"], SOLVABLE["dice2"][2]
    four = Image.new("RGB", (640, 480))
    for n, name in enumerate(DRAWINGS):
        four.paste(Image.open(ROOT / "data" / "drawn" / "check" / f"{name}.jpg").convert("RGB").resize((318, 238), Image.LANCZOS), (n % 2 * 322, n // 2 * 242))
    four.save(STEPS / "drawings.jpg", quality=82)
    Image.fromarray(clip.frames([frame])[0]).save(STEPS / "points.jpg", quality=80)

    log, row = np.asarray(clip.log, float), problem["frames"].index(frame)
    solved = Answer("answer", "", Lens(whole["focal_px"], whole["lens"]["k1"], tuple(clip.size)), whole["focal_px"], np.array(whole["R"]), np.array(whole["t"]),
                    zeros_deg=np.array(whole["zeros_deg"]), delay_ms=whole["delay_ms"], give=whole["give"])
    found = Found(*(np.array(problem[k]) for k in ("frames", "xy", "sigma", "seen")))
    tries = [Answer("answer", "", Lens(550, 0, tuple(clip.size)), 550, R, v[5:8], zeros_deg=np.zeros(5), delay_ms=0., give=0.)
             for v, R in list(_starts(_prepare(found, log, clip.fps, clip.size, arm, rules, "lerobot-old")[0]))]
    short, g = door.cpp(first_part(problem, SHORT)), np.random.default_rng(1)
    dots = {k: np.round(1000 * g.multivariate_normal(a["camera_arm"], a["camera_cov"], 250)[:, :2]).astype(int).tolist() for k, a in (("short", short), ("whole", whole))}
    bones = points(arm, log[[frame]], np.array(whole["zeros_deg"]))[0]
    told = dict(whole_s=f"{len(log) / clip.fps:.1f}", short_s=str(SHORT), whole_cm=round(whole["width_cm"]), short_cm=round(short["width_cm"]), starts=len(tries),
                pictures="60,000", step_points=[[round(x), round(y)] for (x, y), s in zip(problem["xy"][row], problem["seen"][row]) if s > rules["use"]["seen"]],
                step_start=path(drawn_lines(tries[START_SHOWN], arm, log, clip.fps, [frame])[0]),
                step_solved=path(drawn_lines(solved, arm, log, clip.fps, [frame])[0]), step_dots=dots,
                step_arm=np.round(1000 * np.array([bones[k, :2].mean(0) for k in ([0, 1], [2, 3], [4, 5], [7])])).astype(int).tolist())
    save(HERE / "steps.json", told)
    print({k: v for k, v in told.items() if not k.startswith("step_")}, {k: len(str(v)) for k, v in told.items()})
    fill()


def steps_shown(r):
    """The four steps as a list for the page."""
    def shot(name, alt, over=""):
        return f'<img src="steps/{name}.jpg" width="640" height="480" loading="lazy" alt="{alt}">{over}'
    def over(what):
        return f'<svg viewBox="0 0 640 480" aria-hidden="true">{what}</svg>'
    def flat(points):                                                        # from above: x to the right, y up
        return [(x, -y) for x, y in points]
    corners = np.array(flat(r["step_dots"]["short"] + r["step_arm"]))
    (x, y), (w, h) = corners.min(0) - 40, np.ptp(corners, 0) + 80
    wide = max(w, 4 / 3 * h)
    x, y, w, h = (round(float(v)) for v in (x - (wide - w) / 2, y - (.75 * wide - h) / 2, wide, .75 * wide))
    dots = "".join(f'<g class="{k}">' + "".join(f'<circle cx="{a}" cy="{b}" r="{wide / 160:.0f}"/>' for a, b in flat(r["step_dots"][k])) + "</g>" for k in ("short", "whole"))
    arm = '<polyline points="' + " ".join(f"{a},{b}" for a, b in flat(r["step_arm"])) + '"/>'
    n = lambda k: f'<span data-result="{k}">{r[k]}</span>'                                                                     # noqa: E731
    four = (
        (shot("drawings", "Four drawn pictures of the robot arm in random colors and places."), "Learn the arm from drawings",
         f"A neural network practiced on {n('pictures')} drawn pictures of this arm, with random cameras, colors, light and clutter. It started from a network trained on "
         "ordinary photos, but it never saw a real photo of the arm in training."),
        (shot("points", "A green robot arm with a dot on each joint the network found.", over("".join(f'<circle cx="{a}" cy="{b}" r="7"/>' for a, b in r["step_points"]))),
         "Find the joints", "In every picture of the recording, the network looks for a dozen points on the arm and says how sure it is of each."),
        (shot("points", "The same arm with a drawn arm that points the wrong way, and one that fits.", over(f'<path class="try" d="{r["step_start"]}"/><path d="{r["step_solved"]}"/>')),
         "Move the camera until it fits", f"The solver starts from {n('starts')} cameras around the arm. The pale arm is what one of them would see. The solver moves them until the arm, bent the way its log says, lands on those "
         "points in all pictures at once. The lens, the errors in the logged angles and the video’s delay are worked out along the way."),
        (f'<svg class="above-it" viewBox="{x} {y} {w} {h}" role="img" aria-label="Seen from above: the arm, a wide cloud of possible cameras and a small one inside it.">{dots}{arm}</svg>',
         "Ask what else would fit", f"Seen from above, the dots show where the camera may stand, as far as the recording can tell. With {n('short_s')} seconds of this recording (pale) they reach {n('short_cm')} cm "
         f"from the best guess, so the answer is “cannot tell”. With all {n('whole_s')} seconds (orange) it’s {n('whole_cm')} cm."))
    return '<ol class="steps">\n' + "\n".join(f'<li class="step"><div class="shot">{picture}</div><h3>{title}</h3><p>{text}</p></li>' for picture, title, text in four) + "\n</ol>"


def results():
    return {k: v for name in ("results", "steps") for k, v in json.loads((HERE / f"{name}.json").read_text(encoding="utf-8")).items()}


def fill():
    page = SITE / "index.html"
    page.write_text(filled(page.read_text(encoding="utf-8"), results()), encoding="utf-8", newline="\n")


def recorded(results):
    """Who recorded what is shown from the test, and what I changed about it."""
    parts = []
    for which, name in (("v1", "first"), ("v2", "second"), ("v3", "third")):
        *most, last = [f"“{r['dataset'].split('/')[1]}” by {r['by']}" for r in results["ten"] if r["shown"] and r["collection"] == which] or [""]
        parts.append(f'from the <a href="https://huggingface.co/datasets/HuggingFaceVLA/community_dataset_{which}">{name}</a>: {" and ".join([", ".join(most), last] if most else [last])}')
    return (f'<p class="recorded">The recordings from the test are from the three community datasets, {"; ".join(parts)}. '
            'Four of them can be solved here, converted to another video format. The still pictures are cropped, and part of the background is blurred in one. '
            'All recordings on this page are under the <a href="https://www.apache.org/licenses/LICENSE-2.0">Apache License 2.0</a>.</p>')


def filled(page, results):
    """The page with these results in it."""
    page = re.sub(r'<p class="recorded">.*?</p>', lambda _: recorded(results), page, flags=re.S)
    page = re.sub(r'<ol class="ten">.*?</ol>', lambda _: ten_shown(results), page, flags=re.S)
    page = re.sub(r'<ol class="steps">.*?</ol>', lambda _: steps_shown(results), page, flags=re.S)
    return re.sub(r'(<span data-result="(\w+)">)[^<]*(</span>)', lambda m: f"{m[1]}{results[m[2]]}{m[3]}", page)


def game():
    from PIL import Image
    from scipy.ndimage import gaussian_filter1d

    from armcam.arm import load_arm, points
    from armcam.camera import across
    from armcam.clips import load_clip
    from armcam.finder import find
    from armcam.models import ROOT
    from armcam.outline import drawn_lines
    from armcam.solve import load_rules, other_camera, solve
    clip, arm, rules = load_clip("dice2"), load_arm("so100"), load_rules()
    log, frames = np.asarray(clip.log, float), np.arange(FIRST, LAST + 1)
    found = find(clip, np.arange(len(clip)), weights=ROOT / "runs" / "finder" / "finder.pt")
    a = solve(found, log, clip.fps, clip.size, arm, rules)
    b = other_camera(a, found, log, clip.fps, clip.size, arm, rules, [STILL], OTHER_FOCAL)
    CLIP.mkdir(exist_ok=True)
    save_clip(clip, frames, CLIP / "dice2.mp4")
    Image.fromarray(clip.frames([STILL])[0][:HEIGHT]).save(CLIP / "still.jpg", quality=90)

    page, lines = {"fps": clip.fps, "size": [clip.size[0], HEIGHT], "frames": len(frames), "still": STILL - FIRST}, {}
    for name, x in (("A", a), ("B", b)):
        miss = np.round(joint_misses(x, arm, found, log, clip.fps)[frames], 2)
        ahead = x.R[2, :2] / np.linalg.norm(x.R[2, :2])
        page[name] = {"place": np.round(x.camera_arm, 4).tolist(), "ahead": np.round(ahead, 4).tolist(), "focal_px": round(x.focal_px, 1), "k1": round(x.lens.k1, 4),
                      "miss": miss.tolist(), "line": np.round(calmed(miss), 2).tolist()}
        lines[name] = [[packed(simpler(line)) for line in f] for f in drawn_lines(x, arm, log, clip.fps, frames)]
    place = {k: np.array(page[k]["place"]) for k in "AB"}
    miss, line = ({k: np.array(page[k][w]) for k in "AB"} for w in ("miss", "line"))
    page["numbers"] = {
        "apart_cm": round(100 * float(np.linalg.norm(place["A"] - place["B"]))),
        "still_within_px": int(np.ceil(max(miss[k][page["still"]] for k in "AB") + 1e-6)),
        "seconds": round(len(frames) / clip.fps), "left_out_s": round((len(clip) - 1 - LAST) / clip.fps, 1)}
    for k in "AB":
        page["numbers"] |= {f"{k.lower()}_typical_px": round(float(np.median(miss[k])), 1), f"{k.lower()}_most_px": round(float(line[k].max()), 1),
                            f"{k.lower()}_far_cm": round(100 * float(np.linalg.norm(place[k]))),
                            f"{k.lower()}_wide_deg": round(across(page[k]["focal_px"], page[k]["k1"], clip.size[0]))}
    elbow = gaussian_filter1d(found.xy[:, 2:4].mean(1), 2, axis=0)[frames]
    page["elbow"] = np.round(elbow, 1).tolist()
    page["arm_from_above"] = np.round([points(arm, log[[STILL]], a.zeros_deg)[0][k, :2].mean(0) for k in ([0, 1], [2, 3], [4, 5], [7])], 3).tolist()
    page["outline"] = {k: lines[k][page["still"]] for k in "AB"}
    for name, what in (("dice2.json", page), ("dice2-outlines.json", lines)):
        save(CLIP / name, what)
    print(json.dumps(page["numbers"], indent=1), page["A"]["place"], page["B"]["place"], page["arm_from_above"])
    print({p.name: f"{p.stat().st_size / 1e3:.0f} KB" for p in CLIP.iterdir()})


def unpacked(line):
    """The other way round than `packed`: back to points in pixels."""
    return np.cumsum(np.reshape(line, (-1, 2)), axis=0) / 10


def readme(every=3, hold=20, wide=410, gap=8):
    """The two cameras side by side over the same video. It begins with the moment in which both fit, held for a while."""
    import av
    from PIL import Image, ImageDraw, ImageFont
    page, lines = (json.loads((CLIP / name).read_text(encoding="utf-8")) for name in ("dice2.json", "dice2-outlines.json"))
    with av.open(str(CLIP / "dice2.mp4")) as v:
        video = [f.to_ndarray(format="rgb24") for f in v.decode(video=0)]
    reach = np.concatenate([unpacked(line) for name in "AB" for frame in lines[name] for line in frame])
    (left, _), (right, low) = np.maximum(0, reach.min(0) - 24), np.minimum(page["size"], reach.max(0) + 24)
    sharp, high, foot = 2 * wide / (right - left), round(wide * low / (right - left)), 34          # drawn at twice the size, then made smaller: smooth lines
    font, out = ImageFont.truetype(str(SITE / "fonts" / "barlow-semi-condensed-600.woff2"), 36), []
    colors = {"A": (56, 163, 224), "B": (240, 154, 46)}
    for n, frame in enumerate([page["still"]] * hold + list(range(0, len(video), every))):
        both = Image.new("RGB", (2 * wide + gap, high + foot), "#1e1512")
        for k, name in enumerate("AB"):
            side = Image.fromarray(video[frame]).resize((2 * wide, 2 * high), Image.LANCZOS, box=(left, 0, right, low))
            draw = ImageDraw.Draw(side)
            for line in lines[name][frame]:
                at = [tuple(sharp * (x - (left, 0))) for x in unpacked(line)]
                draw.line([*at, at[0]], fill=colors[name], width=7, joint="curve")
            both.paste(side.resize((wide, high), Image.LANCZOS), (k * (wide + gap), 0))
            label = Image.new("RGB", (2 * wide, 2 * foot), "#1e1512")
            told = "both fit this picture" if n < hold else ("still fits", "comes off")[k]
            ImageDraw.Draw(label).text((4, 12), f"Camera {name}: {told}", font=font, fill=colors[name])
            both.paste(label.resize((wide, foot), Image.LANCZOS), (k * (wide + gap), high))
        out.append(both)
    few = Image.new("RGB", (out[0].width, 4 * out[0].height))                      # one palette for all, or the background flickers
    for k, n in enumerate((0, len(out) // 3, len(out) // 2, len(out) - 1)):
        few.paste(out[n], (0, k * out[0].height))
    some = few.quantize(90, method=Image.Quantize.MEDIANCUT).getpalette()[:270]
    palette = Image.new("P", (1, 1))
    palette.putpalette(some + [c for color in colors.values() for part in (1, .6) for c in (int(part * x) for x in color)])
    small = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in out]
    small[0].save(MOVING, save_all=True, append_images=small[1:], duration=round(1000 * every / page["fps"]), loop=0, optimize=True)
    print(len(small), "pictures", small[0].size, f"{MOVING.stat().st_size / 1e6:.1f} MB")


def licenses():
    built, emscripten = HERE.parent / "cpp" / "build" / "_deps", HERE.parent / "tools" / "emsdk" / "upstream" / "emscripten"
    parts = (
        ("The recordings, and the still pictures made from them",
         "From the LeRobot community datasets, https://huggingface.co/HuggingFaceVLA, under the Apache License 2.0 (its text is the next one below). The recording of the green arm is "
         "Bartm3/dice2. index.html names everybody else and says what was changed.", None),
        ("The robot arm's 3D model, from which the outlines are drawn",
         "SO-ARM100 by The Robot Studio, https://github.com/TheRobotStudio/SO-ARM100, by way of MuJoCo Menagerie, https://github.com/google-deepmind/mujoco_menagerie. "
         "Changed: reduced to outlines and joint positions.", HERE.parent / "data" / "models" / "so100" / "trs_so_arm100" / "LICENSE"),
        ("Eigen 3.4.1, in solver/solver.wasm", "Not changed. The source code: https://gitlab.com/libeigen/eigen/-/archive/3.4.1/eigen-3.4.1.tar.gz", built / "eigen-src" / "COPYING.MPL2"),
        ("JSON for Modern C++ 3.12.0, in solver/solver.wasm", "https://github.com/nlohmann/json", built / "json-src" / "LICENSE.MIT"),
        ("Emscripten, in solver/solver.js and solver/solver.wasm", "https://emscripten.org", emscripten / "LICENSE"),
        ("musl, the C library in solver/solver.wasm", "https://musl.libc.org", emscripten / "system" / "lib" / "libc" / "musl" / "COPYRIGHT"),
        ("LLVM's C++ library, in solver/solver.wasm", "https://libcxx.llvm.org", emscripten / "system" / "lib" / "libcxx" / "LICENSE.TXT"),
        ("Barlow, the typeface", "Its license is in fonts/OFL.txt.", None))
    rule = "=" * 100
    text = "What this page is made with, and under which licenses.\n" + "".join(
        f"\n{rule}\n{name}\n{rule}\n\n{about}\n" + (f"\n{file.read_text(encoding='utf-8').strip()}\n" if file else "") for name, about, file in parts)
    (SITE / "licenses.txt").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    {"licenses": licenses, "readme": readme, "game": game, "solve": solve_page, "ten": ten, "steps": steps}[sys.argv[1]]()
