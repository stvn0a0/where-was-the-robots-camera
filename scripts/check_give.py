"""Does letting a joint give under the arm's own weight help on recordings nobody tuned it on?

Takes the next two episodes after each practice episode (never marked, not from the sealed accounts), solves each one
with a constant joint error and with give, and measures how far the drawn joints are from the ones the network found,
in pixels at 640 by 480. "carried" uses the practice video's answer as it is, without solving again.

    python scripts/check_give.py            # about a minute, three processes
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from armcam import solve as solver
from armcam.arm import load_arm
from armcam.clips import Recording, fetch, fetch_dataset, practice, read_clip
from armcam.finder import find

WEIGHTS = Path("runs/finder/finder.pt")
FOLDED = 150     # the logged shoulder angle above which the arm lies folded back at rest


def misses(answer, arm, found, log, fps, size):
    """Typical miss of the three joints, whichever face is nearer: in working poses, and at rest."""
    u = 640 / size[0]
    drawn = solver.drawn_points(answer, arm, log, fps, found.frames)[:, :6] * u
    apart = np.linalg.norm(drawn[:, :, None] - found.xy[:, None, :6] * u, axis=-1)
    joints = np.stack([np.minimum(apart[:, k, k], apart[:, k, k ^ 1]) for k in range(6)], 1)
    joints[found.seen[:, :6] < .3] = np.nan
    rest = log[found.frames, 1] > FOLDED
    return [np.nanmedian(m) if np.isfinite(m).any() else np.nan for m in (joints[~rest], joints[rest])]


def compare(rec):
    arm, rules, lines, own = load_arm("so100"), solver.load_rules(), [], None
    for later in (0, 1, 2):
        r = Recording(rec.tag, rec.dataset, rec.episode + later, rec.camera)
        clip = read_clip(r, fetch_dataset(r.dataset, (r.video, r.log)) if later else fetch(rec.tag))
        log, found = np.asarray(clip.log, float), find(clip, np.arange(len(clip)), weights=WEIGHTS)
        answers = []
        for freedom in (1e-6, 5):
            solver.BELIEF[14] = 0, freedom
            answers.append(solver.solve(found, log, clip.fps, clip.size, arm, rules))
        own = own or answers
        for name, (constant, give) in {"solved": answers, "carried": own}.items():
            if later == 0 and name == "carried" or constant.lens is None or give.lens is None:
                continue
            (w0, r0), (w1, r1) = (misses(a, arm, found, log, clip.fps, clip.size) for a in (constant, give))
            low, high = give.ranges["give"]
            lines.append(f"{rec.tag:10} +{later} {name:8} working {w0:4.1f} -> {w1:4.1f}   resting {r0:4.1f} -> {r1:4.1f}   "
                         f"give {give.give:4.1f} ({low:.1f} to {high:.1f})")
    return lines


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for lines in pool.map(compare, practice()):
            print("\n".join(lines), flush=True)
