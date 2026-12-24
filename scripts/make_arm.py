"""Write arms/<name>.json from the arm's published MuJoCo model.  usage: python scripts/make_arm.py so100"""
import json
import sys

import mujoco
import numpy as np

from armcam.models import MODELS, ROOT, model_xml

NAMES = ["shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "wrist_l", "wrist_r",
         "roll", "jaw_tip", "jaw_pivot", "moving_tip", "base_l", "base_r"]

# For each arm: the bodies from the base outwards, the points (which link, where on it, in meters), and what
# a logged angle means: model angle = sign x (logged angle - zero_deg - zero error).
# The joints' points sit where the axis comes out of the model's round faces, the base's points on the widest
# edge of the foot. All were measured on the models' own meshes. The faces aren't symmetric.
ARMS = {
    "so100": {
        "bodies": ["Base", "Rotation_Pitch", "Upper_Arm", "Lower_Arm", "Wrist_Pitch_Roll", "Fixed_Jaw", "Moving_Jaw"],
        "points": [(2, (.0349, 0, 0)), (2, (-.0351, 0, 0)), (3, (.0249, 0, 0)), (3, (-.0351, 0, 0)),
                   (4, (.0271, 0, 0)), (4, (-.0352, 0, 0)), (5, (0, 0, 0)), (5, (.009, -.105, 0)),
                   (6, (0, 0, 0)), (6, (-.0113, -.081, 0)), (0, (.0545, -.0258, .015)), (0, (-.0545, -.0258, .015))],
        "conventions": {"lerobot-old": {"sign": [-1, -1, 1, 1, -1], "zero_deg": [0, 0, 0, 0, 0]}},
    },
    "so101": {
        "bodies": ["base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"],
        "points": [(2, (0, 0, .0499)), (2, (0, 0, -.0135)), (3, (0, 0, .0444)), (3, (0, 0, -.012)),
                   (4, (0, 0, .0452)), (4, (0, 0, -.009)), (5, (0, 0, 0)), (5, (-.009, -.0002, -.103)),
                   (6, (0, 0, .0189)), (6, (-.0113, -.081, .0189)), (0, (.0192, .0545, .014)), (0, (.0192, -.0545, .014))],
        "conventions": {"lerobot-new": {"sign": [1, 1, 1, 1, 1], "zero_deg": [0, 0, 0, 0, 0]},
                        "lerobot-old": {"sign": [1, -1, 1, 1, -1], "zero_deg": [0, 90, 90, 0, 0]}},
    },
}


def main(name):
    spec, (repo, commit, folder, xml) = ARMS[name], MODELS[name]
    m = mujoco.MjModel.from_xml_path(str(model_xml(name)))
    joints = []
    for parent, body in zip(spec["bodies"], spec["bodies"][1:]):
        b = m.body(body)
        j = m.jnt_bodyid.tolist().index(b.id)
        assert m.body(b.parentid[0]).name == parent and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
        assert np.allclose(m.jnt_pos[j], 0)
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, b.quat)
        joints.append({"name": m.joint(j).name, "position": b.pos.tolist(), "rotation": rot.reshape(3, 3).tolist(),
                       "axis": m.jnt_axis[j].tolist(), "range_deg": np.degrees(m.jnt_range[j]).tolist(),
                       "mass": float(b.mass[0]), "balance": b.ipos.tolist()})
    points = [{"name": n, "link": link, "offset": list(offset)} for n, (link, offset) in zip(NAMES, spec["points"])]
    arm = {"name": name, "source": {"repo": repo, "commit": commit, "file": f"{folder}/{xml}"},
           "joints": joints, "points": points, "conventions": spec["conventions"]}
    (ROOT / "arms" / f"{name}.json").write_text(json.dumps(arm, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1])
