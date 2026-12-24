"""The check on Steven's marks: does the arm, drawn from the solved camera, land where a person sees it?

usage: python -m armcam.gate practice          the rules are in docs/practice-rules.md
       python -m armcam.gate final             the rules are in docs/final-rules.md; works once
"""
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from armcam import door
from armcam.arm import facing, load_arm, sagged
from armcam.clips import FINAL_TAG, final_file, load_clip
from armcam.finder import WEIGHTS, find
from armcam.models import ROOT
from armcam.outline import sharpen
from armcam.solve import Answer, drawn_points, load_rules, log_at, solve

JOINTS = ("shoulder", "elbow", "wrist")
PASS_PX, CLEAR_NEEDED, GOOD_NEEDED = 3, 20, 5
FINAL_COUNT = 10
BONES = ((0, 2), (2, 4), (1, 3), (3, 5), (4, 6), (5, 6), (6, 7), (0, 1), (2, 3), (4, 5))


@dataclass
class ClipScore:
    typical_px: float        # at 640 by 480
    clear: int               # how many clear marks it was measured on
    status: str              # what the solver said


def sort_marks(raw, key):
    """Marks per recording, and the pairs of marks he made on the hidden repeats. A repeat's second mark isn't scored."""
    by_clip, first, pairs = defaultdict(list), {}, []
    for m in raw:
        where = key[m["id"]]
        m = {**where, **m}
        again = first.setdefault((m["clip"], m["frame"], m["joint"]), m)
        if again is m:
            by_clip[m["clip"]].append(m)
        else:
            pairs.append((again, m))
    return dict(by_clip), pairs


def own_difference(pairs) -> float:
    """How far apart he puts the same joint when he sees the same picture twice (typical, clear marks)."""
    far = [np.hypot(a["x"] - b["x"], a["y"] - b["y"]) for a, b in pairs if a["kind"] == b["kind"] == "clear"]
    return float(np.median(far)) if far else np.nan


def score(answer, marks, clip) -> ClipScore:
    clear = [m for m in marks if m["kind"] == "clear"]
    if answer.lens is None or not clear:
        return ClipScore(np.inf, len(clear), answer.status)
    arm, frames = load_arm("so100"), np.array([m["frame"] for m in clear])
    joint = np.array([JOINTS.index(m["joint"]) for m in clear])
    log = np.asarray(clip.log, float)
    then, _ = log_at(sagged(arm, log, answer.give), frames - answer.delay_ms / 1000 * clip.fps)
    rows = np.arange(len(clear))
    face = facing(arm, then, -answer.R.T @ answer.t, answer.zeros_deg)[rows, joint]
    drawn = drawn_points(answer, arm, log, clip.fps, frames)[rows, 2 * joint + face]
    off = np.linalg.norm(drawn - [[m["x"], m["y"]] for m in clear], axis=1) * 640 / clip.size[0]
    return ClipScore(float(np.median(off)), len(clear), answer.status)


def taken(order, by_clip) -> list[str]:
    """The final test's ten: the first in the order they were picked that have enough clear marks. marker.js uses the same rule."""
    enough = [t for t in order if sum(m["kind"] == "clear" for m in by_clip.get(t, [])) >= CLEAR_NEEDED]
    if len(enough) < FINAL_COUNT:
        raise SystemExit(f"only {len(enough)} recordings have {CLEAR_NEEDED} clear marks: pick more from the list, before the tool runs on any")
    return enough[:FINAL_COUNT]


def changed_since_the_freeze() -> str:
    """Which part of the tool isn't the frozen one. Empty when all of it is."""
    now = subprocess.run(["git", "diff", "--name-only", FINAL_TAG, "--", "src/armcam", "eval/rules.toml"], cwd=ROOT, capture_output=True, text=True)
    if now.returncode:
        return f"there is no tag {FINAL_TAG}"
    other = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != final_file()["network"]
    return now.stdout.strip() or ("the network" if other else "")


def allowed(batch, out) -> None:
    """The final test runs once, with the tool as it was frozen."""
    if batch != "final":
        return
    if (out / "final.json").exists():
        raise SystemExit(f"already scored: {json.loads((out / 'final.json').read_text(encoding='utf-8'))['verdict']}. It runs only once")
    if changed := changed_since_the_freeze():
        raise SystemExit(f"this isn't the frozen tool: {changed}")


def verdict(scores) -> str:
    good = sum(s.status == "answer" and s.clear >= CLEAR_NEEDED and s.typical_px <= PASS_PX for s in scores)
    return "pass" if good >= GOOD_NEEDED else "fail"


def sheet(answer, marks, clip, title) -> Image.Image:
    """The marked pictures with the drawn arm (green) and his marks (red clear, orange estimate)."""
    frames = sorted({m["frame"] for m in marks})
    w, h = 480, round(480 * clip.size[1] / clip.size[0])
    page = Image.new("RGB", (4 * w, 24 + -(-len(frames) // 4) * h), (18, 20, 24))
    ImageDraw.Draw(page).text((8, 6), title, (230, 230, 230))
    drawn = None if answer.lens is None else \
        drawn_points(answer, load_arm("so100"), np.asarray(clip.log, float), clip.fps, np.array(frames)) * w / clip.size[0]
    for n, picture in enumerate(clip.frames(frames)):
        p = Image.fromarray(picture).resize((w, h))
        d = ImageDraw.Draw(p)
        if drawn is not None:
            for a, b in BONES:
                d.line([tuple(drawn[n, a]), tuple(drawn[n, b])], (60, 230, 120), 2)
        for m in marks:
            if m["frame"] == frames[n] and m["x"] is not None:
                x, y, c = m["x"] * w / clip.size[0], m["y"] * w / clip.size[0], (255, 60, 60) if m["kind"] == "clear" else (255, 170, 40)
                d.ellipse((x - 4, y - 4, x + 4, y + 4), outline=c, width=2)
        page.paste(p, (n % 4 * w, 24 + n // 4 * h))
    return page


def answered(found, clip) -> Answer:
    """The tool's answer. If the solver crashes, that's a miss for this recording, and the others still get their score."""
    arm, rules = load_arm("so100"), load_rules()
    try:
        return sharpen(solve(found, clip.log, clip.fps, clip.size, arm, rules), found, clip, arm, rules)
    except (MemoryError, OSError):       # the PC's trouble, not the solver's: stop, nothing is scored
        raise
    except Exception as why:
        return Answer("cannot tell", f"the solver crashed: {why!r}")


def _one(job):
    tag, marks, picture = job
    clip = load_clip(tag)
    found = find(clip, np.arange(len(clip)))
    a = answered(found, clip)
    s = score(a, marks, clip)
    sheet(a, marks, clip, f"{tag}: {s.typical_px:.1f} px, {s.status}").save(picture, quality=90)
    np.savez_compressed(picture.with_suffix(".npz"), frames=found.frames, xy=found.xy, sigma=found.sigma, seen=found.seen)
    return s, door.as_dict(a)


def main(batch, marks_file=None, out=ROOT / "runs/gate"):
    allowed(batch, out)
    marks_file = marks_file or Path.home() / "iCloudDrive/Desktop/Robot camera" / f"marks-{batch}.json"
    marks = json.loads(Path(marks_file).read_text(encoding="utf-8"))
    key = json.loads((ROOT / "marker/out" / f"key-{batch}.json").read_text(encoding="utf-8"))
    by_clip, pairs = sort_marks(marks, key)
    out.mkdir(parents=True, exist_ok=True)
    tags = taken(final_file()["clip"], by_clip) if batch == "final" else list(dict.fromkeys(k["clip"] for k in key.values()))
    with ProcessPoolExecutor(3) as pool:
        done = list(pool.map(_one, [(t, by_clip.get(t, []), out / f"{batch}-{t}.jpg") for t in tags]))
    for tag, (s, a) in zip(tags, done):
        print(f"{tag:10} {s.typical_px:6.2f} px on {s.clear:2} clear marks  {s.status} {a['reason']}")
    rows = {t: s for t, (s, _) in zip(tags, done)}
    result = dict(verdict=verdict(rows.values()), his_own_difference_px=own_difference(pairs),
                  network=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(), clips={t: asdict(s) for t, s in rows.items()},
                  answers={t: a for t, (_, a) in zip(tags, done)})
    (out / f"{batch}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"{result['verdict']}; his own difference on repeats: {result['his_own_difference_px']:.2f} px")


if __name__ == "__main__":
    main(sys.argv[1])
