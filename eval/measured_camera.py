"""One real recording whose camera somebody measured. Does this tool find it?

The recording: trial N04-012 of https://github.com/binary-core-llc/so101-sim2real-drift (Apache-2.0), an SO-101 filmed by a
Logitech C920. They measured the camera with a printed board pushed against the arm's base, so no joint reading is involved.

    python -I eval/measured_camera.py        # after fetching their files, see FILES
    python -I eval/measured_camera.py why    # added afterwards: do the network's points fit the measured camera?

Written and committed before the first run. Whatever comes out gets published, "cannot tell" included.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import av                                                       # noqa: E402
import numpy as np                                              # noqa: E402
from scipy.optimize import least_squares                        # noqa: E402

from armcam import solve as solver                              # noqa: E402
from armcam.arm import load_arm, points, sagged, turn           # noqa: E402
from armcam.camera import Lens, project                         # noqa: E402
from armcam.finder import find                                  # noqa: E402
from armcam.models import DATA, ROOT                            # noqa: E402
from armcam.outline import sharpen                              # noqa: E402

VERSION = "3f207be6531ae023ace29b2acffd9ad6dde7cc58"
HOME = DATA / "binary-core" / "files"
FILES = VIDEO, LOG, DUMP = ("docs/videos/r1_success_N04-012_a1.mp4", "results/real/steps/N04-012_a1.jsonl", "results/c1/frames_sim.json")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# Their readings go from -100 to 100 over each joint's calibrated range. The ranges: PREREGISTRATION_v2_addendum.md, "Our arm, calibrated".
RANGE_DEG = np.array([237.7, 206.5, 194.2, 199.9, 335.3])
# results/real/deviations.md, "S1 ... accepted at its measured pose": the lens in their frame E (m), where it looks and how it's tilted (degrees)
LENS_E, DOWN, HEADING, ROLL = np.array([.1526, .3437, .4757]), 55.00, -81.58, 1.94
FOCAL, MIDDLE = (630.6, 632.2), (314.6, 242.0)                  # config/c920_intrinsics.json, 640 by 480


def base_in_E():
    """Where our arm model's base stands in their frame. Their simulator wrote down where the shoulder is for a known pan angle."""
    robot, arm = json.loads((HOME / DUMP).read_text(encoding="utf-8"))["robot"], load_arm("so101")
    w, x, y, z = robot["bodies"]["shoulder"]["quat_wxyz"]
    shoulder = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    pan = robot["joint_pos_rad"][robot["joint_names"].index("Rotation")]
    R = shoulder @ (arm.rotation[0] @ turn(arm.axis[0], np.array([pan]))[0]).T
    return R, np.array(robot["bodies"]["shoulder"]["pos"]) - R @ arm.position[0]


def recording():
    """92 pictures, each shown twice in their clip, next to the wrist camera's. One joint reading for each."""
    rows = [json.loads(line) for line in (HOME / LOG).read_text(encoding="utf-8").splitlines()]
    log = np.array([[r["joints"][f"{j}.pos"] for j in JOINTS] for r in rows])
    log[:, :5] *= RANGE_DEG / 200
    with av.open(str(HOME / VIDEO)) as c:
        pictures = [f.to_ndarray(format="rgb24")[:, :640] for f in c.decode(video=0)][:2 * len(log):2]
    return SimpleNamespace(tag="N04-012", log=log, fps=1 / np.diff([r["t_query_s"] for r in rows]).mean(), size=(640, 480),
                           walk=lambda some: ((i, pictures[i]) for i in sorted({int(i) for i in some})))


def answers(clip):
    """The tool's answer, and the same answer with the camera and its range told relative to the physical base."""
    arm, rules = load_arm("so101"), solver.load_rules()
    found = find(clip, range(len(clip.log)))
    first = solver.solve(found, clip.log, clip.fps, clip.size, arm, rules, "lerobot-new")
    normal, places = sharpen(first, found, clip, arm, rules), solver._camera_places
    solver._camera_places = lambda *a: places(*a)[::-1]          # the answer's range is that of the second place
    try:
        return normal, sharpen(first, found, clip, arm, rules), found
    finally:
        solver._camera_places = places


def main():
    clip = recording()
    R, base = base_in_E()
    true = R.T @ (LENS_E - base)
    print(f"{len(clip.log)} pictures, one every {1 / clip.fps:.2f} s. Measured camera, from the arm's base: {(100 * true).round(1)} cm, {100 * np.linalg.norm(true):.0f} cm away")
    a, by_base, found = answers(clip)
    print(f"the tool: {a.status}. {a.reason}")
    if a.lens is None:
        return
    miss = by_base.camera_arm - true
    share = float(np.sqrt(miss @ np.linalg.solve(by_base.camera_cov, miss) / solver.INSIDE_95))
    look = R @ a.R[2]
    out = dict(status=a.status, reason=a.reason, width_cm=a.width_cm, typical_miss_px=a.typical_miss_px, focal_px=a.focal_px,
               focal_range=a.ranges["focal_px"], measured_focal_px=FOCAL, camera_cm=(100 * by_base.camera_arm).tolist(), measured_cm=(100 * true).tolist(),
               off_cm=100 * float(np.linalg.norm(miss)), base_width_cm=by_base.width_cm, share_of_the_range=share, inside=share <= 1,
               looks_down_deg=float(np.degrees(np.arcsin(-look[2]))), measured_down_deg=DOWN,
               heading_deg=float(np.degrees(np.arctan2(look[1], look[0]))), measured_heading_deg=HEADING, delay_ms=a.delay_ms,
               zeros_deg=a.zeros_deg.tolist(), ranges={k: list(map(float, v)) for k, v in a.ranges.items()}, give=a.give,
               seen=(found.seen > .5).mean(0).round(2).tolist())
    (ROOT / "runs" / "measured_camera.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))


def why():
    """Do the network's points fit the measured camera? Both cameras are held fixed, and only the joints' errors, the delay and the give are fitted."""
    clip = recording()
    (R, base), arm, rules = base_in_E(), load_arm("so101"), solver.load_rules()
    a, _, found = answers(clip)
    use = found.seen > rules["use"]["seen"]
    use[:, solver.MOVING_TIP] = False                            # the same points as in the solver
    use[use.sum(1) < rules["refuse"]["points"]] = False
    down, heading, roll = np.radians([DOWN, HEADING, ROLL])
    ahead = np.array([np.cos(down) * np.cos(heading), np.cos(down) * np.sin(heading), -np.sin(down)])
    right = np.cross(ahead, [0, 0, 1])
    right /= np.linalg.norm(right)
    below = np.cross(ahead, right)
    measured = np.stack([np.cos(roll) * right + np.sin(roll) * below, np.cos(roll) * below - np.sin(roll) * right, ahead]) @ R
    cameras = {"measured": (measured, -measured @ R.T @ (LENS_E - base), Lens(sum(FOCAL) / 2, 0, clip.size), np.subtract(MIDDLE, [320, 240])),
               "the tool's": (a.R, a.t, a.lens, 0)}
    for name, (turned, t, lens, off) in cameras.items():
        def drawn(v):
            log, _ = solver.log_at(sagged(arm, clip.log, v[6], "lerobot-new"), found.frames - v[5] / 10 * clip.fps)
            return project(points(arm, log, v[:5], "lerobot-new"), lens, turned, t) + off

        def miss(v):
            far = (drawn(v) - found.xy) / np.maximum(found.sigma, 1)[..., None]
            return np.concatenate([far[use].ravel(), v[:5] / 8, [v[5] - 1, v[6] / 3]])

        v = min((least_squares(miss, [*z, 1, 0], loss="soft_l1", f_scale=2) for z in (a.zeros_deg, np.zeros(5))), key=lambda s: s.cost).x
        print(f"{name:11} the network's points are typically {np.median(np.linalg.norm(drawn(v) - found.xy, axis=-1)[use]):.1f} px off")
    print(f"the network itself expects {np.median(found.sigma[use]):.1f} px")


if __name__ == "__main__":
    why() if sys.argv[1:] == ["why"] else main()
