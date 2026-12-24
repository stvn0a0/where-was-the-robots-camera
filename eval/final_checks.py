"""Three checks on the final test's recordings that need no marks and have no pass or fail (docs/final-rules.md):
two halves of a recording, two fixed cameras of the same recording, and a video that lags 100 ms more.

    python -m eval.final_checks        # after `python -m eval.final score`, whose found points it reuses
"""
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from armcam.clips import BadClip, fetch_dataset, final, final_file, load_clip, read_clip
from armcam.finder import Found, find
from armcam.gate import answered
from armcam.models import ROOT
from armcam.solve import INSIDE_95, JOINTS

OUT, LATER_S = ROOT / "runs" / "gate", .1


def some_of(found, rows) -> Found:
    return Found(*(np.asarray(x)[rows].copy() for x in (found.frames, found.xy, found.sigma, found.seen)))


def later(found, clip, frames):
    """The same recording if its video lagged this many frames more: picture i shows what picture i - frames showed before."""
    moved = Found(np.asarray(found.frames) + frames, found.xy.copy(), found.sigma.copy(), found.seen.copy())
    slow = SimpleNamespace(tag=clip.tag, log=clip.log, fps=clip.fps, size=clip.size,
                           walk=lambda some: ((i + frames, picture) for i, picture in clip.walk([int(i) - frames for i in some])))
    return some_of(moved, moved.frames < len(clip.log)), slow


def added(fps) -> tuple[int, int]:
    """The closest to 100 ms that whole pictures allow: how many, and how many ms that is."""
    frames = round(LATER_S * fps)
    return frames, round(1000 * frames / fps)


def places_agree(a, b) -> dict:
    """Do two answers put the camera in the same place, as far as their ranges can tell? Two refusals don't agree on anything."""
    if a.camera_arm is None or b.camera_arm is None:
        return dict(status=[a.status, b.status], reason=[a.reason, b.reason])
    apart = a.camera_arm - b.camera_arm
    share = float(np.sqrt(apart @ np.linalg.solve(a.camera_cov + b.camera_cov, apart) / INSIDE_95))
    return dict(status=[a.status, b.status], reason=[a.reason, b.reason], apart_cm=100 * float(np.linalg.norm(apart)), share_of_the_range=share,
                agree=share <= 1 if a.status == b.status == "answer" else None)


def joints_agree(a, b) -> dict:
    out = {}
    for j, name in enumerate(JOINTS):
        half = [np.ptp(x.ranges[f"{name}_deg"]) / 2 for x in (a, b)]
        out[name] = dict(degrees=[float(a.zeros_deg[j]), float(b.zeros_deg[j])], agree=bool(abs(a.zeros_deg[j] - b.zeros_deg[j]) <= np.hypot(*half)))
    return out


def second_camera(rec, whole, camera) -> dict:
    """The same joint errors, found through another fixed camera of the same recording? Which one was written down before the marks came in."""
    if camera == "none":
        return dict(camera="there's no second fixed camera")
    second = replace(rec, tag=f"{rec.tag}b", camera=camera)
    try:
        clip = read_clip(second, fetch_dataset(second.dataset, (second.video, second.log, second.stats)))
    except (BadClip, OSError) as why:
        return dict(camera=camera, status=[whole.status, "can't be read"], reason=[whole.reason, str(why)])
    b = answered(find(clip, np.arange(len(clip))), clip)
    joints = joints_agree(whole, b) if whole.status == b.status == "answer" else None
    return dict(camera=camera, status=[whole.status, b.status], reason=[whole.reason, b.reason], joints=joints)


def _found(tag) -> Found:
    with np.load(OUT / f"final-{tag}.npz") as z:
        return Found(z["frames"], z["xy"], z["sigma"], z["seen"])


def main():
    out, other = {}, final_file()["second_camera"]
    tested = json.loads((OUT / "final.json").read_text(encoding="utf-8"))["clips"]
    for rec in final():
        if rec.tag not in tested:
            continue
        clip, found = load_clip(rec.tag), _found(rec.tag)
        whole, n = answered(some_of(found, slice(None)), clip), len(found.frames) // 2
        halves = [answered(some_of(found, s), clip) for s in (slice(0, n), slice(n, None))]
        frames, ms = added(clip.fps)
        delayed = answered(*later(found, clip, frames))
        row = dict(halves=places_agree(*halves), delay=dict(places_agree(whole, delayed), added_ms=ms))
        if whole.lens and delayed.lens:
            row["delay"]["delay_ms"] = [whole.delay_ms, delayed.delay_ms]
        row["second_camera"] = second_camera(rec, whole, other[rec.tag])
        out[rec.tag] = row
        print(rec.tag, json.dumps(row, default=float))
    (OUT / "final-checks.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
