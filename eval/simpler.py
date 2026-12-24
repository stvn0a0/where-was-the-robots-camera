"""What is each part of the solver worth? The same videos with one part left out at a time.

    python -m eval.simpler [how many of the 300, for a quick look]       # about 5 minutes with 8 processes
    python -m eval.simpler marks                                         # on the final test's ten, against the marks

Uses the last 300 drawn videos (set score2) and the final test's ten recordings, both after their score was in. Nothing is tuned here.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")            # 8 processes, one thread each

import json                                                     # noqa: E402
import sys                                                      # noqa: E402
from concurrent.futures import ProcessPoolExecutor              # noqa: E402
from dataclasses import asdict                                  # noqa: E402

import numpy as np                                              # noqa: E402

from armcam import draw, gate, solve as solver                  # noqa: E402
from armcam.arm import load_arm                                 # noqa: E402
from armcam.clips import load_clip                              # noqa: E402
from armcam.finder import Found                                 # noqa: E402
from armcam.models import ROOT                                  # noqa: E402
from eval import drawn_videos as dv                             # noqa: E402

SURE = 1e-5                                                     # so sure of a number that no video can change it
LENS = {0: np.log(320 / np.tan(np.radians(30))), 1: 0.}         # 60 degrees wide, no bend: what one would guess for a webcam
LOG_IS_RIGHT = {**{8 + j: 0. for j in range(5)}, 14: 0.}        # no zero errors, and no joint gives way
VERSIONS = {"the whole solver": {}, "a guessed lens": LENS, "no delay": {13: 0.}, "the log's angles as they are": LOG_IS_RIGHT,
            "all three left out": {**LENS, 13: 0., **LOG_IS_RIGHT}}


def solve_without(fixed, *problem, **more):
    """The solver with some of its unknowns held at a value: {number of the unknown: value}."""
    own = solver.BELIEF.copy()
    try:
        for i, value in fixed.items():
            solver.BELIEF[i] = value, SURE
        return solver.solve(*problem, **more)
    finally:
        solver.BELIEF[:] = own


def _one(k):
    v, out = dv.plan("score2", k), {}
    about = json.loads((dv.HOME / "score2" / f"{k:03d}" / "video.json").read_text(encoding="utf-8"))
    with np.load(dv.HOME / "score2" / f"{k:03d}" / "found.npz") as z:
        found = Found(v.frames, z["xy"], z["sigma"], z["seen"])
    for name, fixed in VERSIONS.items():
        a = solve_without(fixed, found, v.log, dv.FPS, (draw.W, draw.H), load_arm(v.arm), solver.load_rules(), dv.CONVENTION)
        far = np.inf if a.camera_arm is None else 100 * float(np.linalg.norm(a.camera_arm - v.truth["camera_arm"]))
        out[name] = dict(status=a.status, off_cm=far, miss_px=float(a.typical_miss_px))
    return dict(k=k, counts=about["visible"] and about["moving"], **{"versions": out})


def on_marks(found, clip, marks) -> dict:
    """How far each version's drawn arm is from a person's marks. A refused version's best guess is scored too."""
    out = {}
    for name, fixed in VERSIONS.items():
        a = solve_without(fixed, found, clip.log, clip.fps, clip.size, load_arm("so100"), solver.load_rules())
        out[name] = asdict(gate.score(a, marks, clip))
    return out


def _marked(job):
    tag, marks = job
    with np.load(ROOT / "runs" / "gate" / f"final-{tag}.npz") as z:
        return on_marks(Found(z["frames"], z["xy"], z["sigma"], z["seen"]), load_clip(tag), marks)


def on_the_ten():
    """The points alone, without the outline step, as on the drawn videos."""
    from eval.final import FOLDER, the_file
    tested = json.loads((ROOT / "runs" / "gate" / "final.json").read_text(encoding="utf-8"))["clips"]       # only after the verdict
    key = json.loads((ROOT / "marker" / "out" / "key-final.json").read_text(encoding="utf-8"))
    by_clip, _ = gate.sort_marks(json.loads(the_file(FOLDER).read_text(encoding="utf-8")), key)
    with ProcessPoolExecutor(5) as pool:
        rows = dict(zip(tested, pool.map(_marked, [(t, by_clip[t]) for t in tested])))
    (ROOT / "runs" / "simpler-marks.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("typical miss against the marks, px at 640 by 480".ljust(32), *(f"{t:>6}" for t in rows))
    for name in VERSIONS:
        print(f"{name:48}", *(f"{r[name]['typical_px']:6.2f}" for r in rows.values()))


def main(count=300):
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(_one, range(count)))
    dv._save("simpler", rows)
    could = [r["versions"] for r in rows if r["counts"]]
    answered = [r for r in could if r["the whole solver"]["status"] == "answer"]
    print(f"camera error in cm, typical and worst tenth: {len(answered)} videos the whole solver answers, and all {len(could)} where the arm can be seen and moves")
    for name in VERSIONS:
        few, every = ([r[name]["off_cm"] for r in some] for some in (answered, could))
        print(f"{name:30} {np.median(few):5.2f} {np.percentile(few, 90):6.2f}    {np.median(every):5.2f} {np.percentile(every, 90):6.2f}"
              f"    points missed by {np.median([r[name]['miss_px'] for r in answered]):.1f} px")


if __name__ == "__main__":
    on_the_ten() if sys.argv[1:] == ["marks"] else main(*map(int, sys.argv[1:]))
