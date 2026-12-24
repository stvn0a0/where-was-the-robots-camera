"""Shared by the tests: joint logs, and MuJoCo's own answer to compare with."""
import functools

import numpy as np

from armcam.models import model_xml

# body and offset of each point, typed here by hand so the tests don't read them from arms/*.json
POINTS = {
    "so100": [
        ("Upper_Arm", (0.0349, 0, 0)), ("Upper_Arm", (-0.0351, 0, 0)),
        ("Lower_Arm", (0.0249, 0, 0)), ("Lower_Arm", (-0.0351, 0, 0)),
        ("Wrist_Pitch_Roll", (0.0271, 0, 0)), ("Wrist_Pitch_Roll", (-0.0352, 0, 0)),
        ("Fixed_Jaw", (0, 0, 0)), ("Fixed_Jaw", (0.009, -0.105, 0)),
        ("Moving_Jaw", (0, 0, 0)), ("Moving_Jaw", (-0.0113, -0.081, 0)),
        ("Base", (0.0545, -0.0258, 0.015)), ("Base", (-0.0545, -0.0258, 0.015)),
    ],
    "so101": [
        ("upper_arm", (0, 0, 0.0499)), ("upper_arm", (0, 0, -0.0135)),
        ("lower_arm", (0, 0, 0.0444)), ("lower_arm", (0, 0, -0.012)),
        ("wrist", (0, 0, 0.0452)), ("wrist", (0, 0, -0.009)),
        ("gripper", (0, 0, 0)), ("gripper", (-0.009, -0.0002, -0.103)),
        ("moving_jaw_so101_v1", (0, 0, 0.0189)), ("moving_jaw_so101_v1", (-0.0113, -0.081, 0.0189)),
        ("base", (0.0192, 0.0545, 0.014)), ("base", (0.0192, -0.0545, 0.014)),
    ],
}


def random_logs(n, seed):
    """Logged angles in degrees, anywhere the SO-100 can go. The gripper is a percentage."""
    g = np.random.default_rng(seed)
    return g.uniform([-110, -10, -10, -95, -160, 0], [110, 190, 180, 95, 160, 100], (n, 6))


@functools.cache
def _mujoco(name):
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(model_xml(name)))
    return mujoco, model, mujoco.MjData(model)


def mujoco_points(name, log):
    """The points according to MuJoCo. The SO-100's log is in the older convention, the SO-101's in the newer."""
    mujoco, model, data = _mujoco(name)
    out = []
    for pan, lift, elbow, bend, roll, grip in log:
        if name == "so100":
            data.qpos[:] = [*np.radians([-pan, -lift, elbow, bend, -roll]), -0.174 + grip / 100 * 1.924]
        else:
            data.qpos[:] = [*np.radians([pan, lift, elbow, bend, roll]), -0.174533 + grip / 100 * 1.919862]
        mujoco.mj_kinematics(model, data)
        out.append([data.body(b).xpos + data.body(b).xmat.reshape(3, 3) @ p for b, p in POINTS[name]])
    return np.array(out)
