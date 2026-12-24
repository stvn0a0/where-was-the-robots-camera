"""Antares' camera fit (https://github.com/yih0nk/antares at c28b031, MIT) on the same recordings. Its own code, unchanged; only
the pictures and joint angles are handed to it from here instead of from a dataset on the Hugging Face Hub.

    python -m eval.other_antares drawn [how many]     # the first of the last 300 drawn videos in which the arm can be seen and moves
    python -m eval.other_antares helped [how many]    # the same, but it's handed the true joint angles: no zero errors, no delay
    python -m eval.other_antares why                  # after `helped`: does its own score prefer its camera to the true one?
    python -m eval.other_antares measured             # the recording whose camera was measured
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import json                                                     # noqa: E402
import sys                                                      # noqa: E402
import time                                                     # noqa: E402
from concurrent.futures import ProcessPoolExecutor              # noqa: E402

import numpy as np                                              # noqa: E402
from PIL import Image                                           # noqa: E402

from armcam.arm import load_arm, model_angles                   # noqa: E402
from armcam.models import DATA, ROOT                            # noqa: E402
from eval import drawn_videos as dv, measured_camera as measured  # noqa: E402

sys.path[:0] = [str(DATA / "others" / "antares-src"), str(ROOT / "tools" / "antares-packages")]


def _handed_over(pictures, qpos, robot, fps):
    """The recording as their code expects it, and the 40 pictures for the fit."""
    from antares import video
    from antares.data import Dataset, Episode
    from antares.sim import Arm, UnitMap
    high, wide = pictures[0].shape[:2]
    names = "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"
    data = Dataset("local", robot, fps, names, (Episode(0, fps, names, qpos, qpos),))
    video.find_camera = lambda *_: video.CameraInfo("front", "observation.images.front", wide, high, fps, True)
    video.frames = lambda repo, camera, episode, some, dataset=None, cache=True: np.stack([pictures[i] for i in some])
    spread = np.linspace(0, len(pictures) - 1, 40).round().astype(int)
    arm = Arm(robot=robot, unit_map=UnitMap(np.ones(6), np.zeros(6)))        # the angles are the model's own already
    return data, arm, [(0, int(i)) for i in spread]


def fit(pictures, qpos, robot, fps):
    """Their fit_camera with its own settings: 40 pictures for the fit, 12 others to check it."""
    from antares.camera import fit_camera
    data, arm, spread = _handed_over(pictures, qpos, robot, fps)
    return fit_camera(data, "front", spread, arm=arm)


def _told(f, true_cm, focal_px, wide):
    at = 100 * np.array(f.pos)
    return dict(off_cm=float(np.linalg.norm(at - true_cm)), camera_cm=at.tolist(), focal_px=float(f.height / 2 / np.tan(np.radians(f.fovy) / 2)),
                true_focal_px=focal_px, wide=wide, overlap=f.heldout_iou, seconds=f.elapsed_s)


def _drawn(job):
    k, helped = job
    v = dv.plan("score2", k)
    pictures = [np.asarray(Image.open(dv.HOME / "score2" / f"{k:03d}" / f"{i:02d}.jpg")) for i in range(dv.PICTURES)]
    arm = load_arm(v.arm)
    f = fit(pictures, model_angles(arm, v.poses if helped else v.log[v.frames], np.zeros(5), dv.CONVENTION), v.arm, dv.FPS)
    # the log's angles are turned by the base's zero error, and the camera with them; the true angles aren't
    return dict(k=k, **_told(f, 100 * np.array(v.truth["camera_base" if helped else "camera_arm"]), v.truth["focal_px"], v.lens.size[0]))


def _true_overlap(k):
    """Their own score for the true camera, on the same 12 pictures they score their own camera on."""
    from antares.camera import SilhouetteObjective, posed_points, prepare_frames, spread_frames
    from antares.project import Camera, arm_hulls, mat_to_rotvec
    v = dv.plan("score2", k)
    pictures = [np.asarray(Image.open(dv.HOME / "score2" / f"{k:03d}" / f"{i:02d}.jpg")) for i in range(dv.PICTURES)]
    data, arm, spread = _handed_over(pictures, model_angles(load_arm(v.arm), v.poses, np.zeros(5), dv.CONVENTION), v.arm, dv.FPS)
    held = spread_frames(data.episodes, 1, 12, phase=.5)
    masks, hulls = prepare_frames(data, "front", spread, held)[1], arm_hulls(arm.model)
    (wide, high), turned = v.lens.size, np.array(v.truth["R"]).T @ np.diag([1, -1, -1])         # their camera looks along -z
    fovy = float(np.degrees(2 * np.arctan(high / 2 / v.lens.focal_px)))
    true = Camera(np.array(v.truth["camera_base"]), mat_to_rotvec(turned), fovy, wide, high)
    return float(SilhouetteObjective(hulls, posed_points(arm, hulls, data, held), masks).ious(true).mean())


def why():
    rows = json.loads((ROOT / "runs" / "antares-helped.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(4) as pool:
        true = np.array(list(pool.map(_true_overlap, [r["k"] for r in rows])))
    theirs = np.array([r["overlap"] for r in rows])
    print(f"overlap, typical: {np.median(theirs):.2f} with their camera, {np.median(true):.2f} with the true one. "
          f"Theirs is as good (within 0.02) or better in {(theirs >= true - .02).sum()} of {len(rows)}. "
          f"The true one reaches at most 0.41 in {(true <= .41).sum()}, and under 0.5 in {(true < .5).sum()}")
    out = [dict(k=r["k"], theirs=a, true=b, off_cm=r["off_cm"]) for r, a, b in zip(rows, theirs.tolist(), true.tolist())]
    (ROOT / "runs" / "antares-why.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def main(what, count=30):
    if what == "why":
        return why()
    if what == "measured":
        clip, (R, base) = measured.recording(), measured.base_in_E()
        f = fit([p for _, p in clip.walk(range(len(clip.log)))], model_angles(load_arm("so101"), clip.log, np.zeros(5), "lerobot-new"), "so101", clip.fps)
        rows = _told(f, 100 * R.T @ (measured.LENS_E - base), measured.FOCAL[0], 640)
        print(json.dumps(rows, indent=1))
    else:
        ours = [r for r in json.loads((dv.RESULTS / "score2.json").read_text(encoding="utf-8")) if r["visible"] and r["moving"]][:count]
        start = time.time()
        with ProcessPoolExecutor(4) as pool:
            rows = list(pool.map(_drawn, [(r["k"], what == "helped") for r in ours]))
        for r, o in zip(rows, ours):
            r["this_tool"] = dict(status=o["answer"]["status"], off_cm=float(dv.off(o)[0]))
        off, mine = np.array([r["off_cm"] for r in rows]), np.array([r["this_tool"]["off_cm"] for r in rows])
        said = np.array([r["this_tool"]["status"] == "answer" for r in rows])
        print(f"{len(rows)} videos, {time.time() - start:.0f} s. Camera off, typical and worst tenth: Antares {np.median(off):.1f} and {np.percentile(off, 90):.1f} cm; "
              f"this tool {np.median(mine):.1f} and {np.percentile(mine, 90):.1f} cm on all of them, {np.median(mine[said]):.1f} cm on the {said.sum()} it answers "
              f"(Antares there: {np.median(off[said]):.1f} cm)")
    (ROOT / "runs" / f"antares-{what}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
