"""From logged joint angles to 3D points on the arm, for all frames at once."""
import functools
import json
from dataclasses import dataclass

import numpy as np

from armcam.models import ROOT


class UnknownConvention(Exception):
    """The recording's zero convention isn't one we know, so its angles can't be interpreted."""


@dataclass(frozen=True, eq=False)
class Arm:
    name: str
    position: np.ndarray     # (6,3) where each link sits on the link before it, meters
    rotation: np.ndarray     # (6,3,3) how it is turned there when its joint is at zero
    axis: np.ndarray         # (6,3) the direction its joint turns around
    range: np.ndarray        # (6,2) how far the joint can go, radians
    mass: np.ndarray         # (6,) of the link after each joint, kilograms
    balance: np.ndarray      # (6,3) that link's center of mass, on the link
    point_names: tuple
    link: np.ndarray         # (12,) the link each point sits on, 0 being the base
    offset: np.ndarray       # (12,3) where on that link, meters
    conventions: dict


def description(name: str) -> dict:
    return json.loads((ROOT / "arms" / f"{name}.json").read_text(encoding="utf-8"))


@functools.cache
def load_arm(name: str) -> Arm:
    return arm_from(description(name))


def arm_from(a: dict) -> Arm:
    """An arm from its description, as in arms/*.json."""
    of = lambda items, key: np.array([i[key] for i in items], float)
    return Arm(a["name"], of(a["joints"], "position"), of(a["joints"], "rotation"), of(a["joints"], "axis"),
               np.radians(of(a["joints"], "range_deg")), of(a["joints"], "mass"), of(a["joints"], "balance"), tuple(p["name"] for p in a["points"]),
               np.array([p["link"] for p in a["points"]]), of(a["points"], "offset"), a["conventions"])


def model_angles(arm: Arm, log_deg, zeros_deg=0, convention="lerobot-old") -> np.ndarray:
    """(T,6) logged degrees to (T,6) angles of the published model, radians.

    For the first five joints: model angle = sign x (logged - the convention's zero - zero error).
    The gripper is logged as a percentage of its opening.
    """
    if convention not in arm.conventions:
        raise UnknownConvention(f"{arm.name} has no zero convention called {convention!r}")
    rule = arm.conventions[convention]
    log = np.asarray(log_deg, float)
    q = np.empty_like(log)
    q[:, :5] = np.radians(np.array(rule["sign"]) * (log[:, :5] - rule["zero_deg"] - np.asarray(zeros_deg, float)))
    lo, hi = arm.range[5]
    q[:, 5] = lo + log[:, 5] / 100 * (hi - lo)
    return q


def turn(axis, angle) -> np.ndarray:
    """(T,3,3) rotations by `angle` (T,) around the unit vector `axis` (Rodrigues' formula)."""
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * k + (1 - c) * k @ k


def link_poses(arm: Arm, q) -> tuple[np.ndarray, np.ndarray]:
    """Rotation (T,7,3,3) and position (T,7,3) of the base and the six links, from model angles (T,6)."""
    R, p = np.zeros((len(q), 7, 3, 3)), np.zeros((len(q), 7, 3))
    R[:, 0] = np.eye(3)
    for j in range(6):
        p[:, j + 1] = p[:, j] + R[:, j] @ arm.position[j]
        R[:, j + 1] = R[:, j] @ arm.rotation[j] @ turn(arm.axis[j], q[:, j])
    return R, p


def points(arm: Arm, log_deg, zeros_deg=0, convention="lerobot-old") -> np.ndarray:
    """(T,12,3) places of the 12 named points, in meters from the arm's base."""
    R, p = link_poses(arm, model_angles(arm, log_deg, zeros_deg, convention))
    return p[:, arm.link] + np.einsum("tnij,nj->tni", R[:, arm.link], arm.offset)


def facing(arm: Arm, log_deg, camera_xyz, zeros_deg=0) -> np.ndarray:
    """(T,3): which face of the shoulder, elbow and wrist looks at the camera, 0 for `_l`, 1 for `_r`."""
    X = points(arm, log_deg, zeros_deg)
    left, right = X[:, 0:6:2], X[:, 1:6:2]
    toward = ((np.asarray(camera_xyz) - (left + right) / 2) * (left - right)).sum(-1)
    return (toward < 0).astype(int)



def load(arm: Arm, log_deg, convention="lerobot-old") -> np.ndarray:
    """(T,5): how hard the arm's own weight turns each joint, in newton meters, toward larger model angles."""
    R, p = link_poses(arm, model_angles(arm, log_deg, convention=convention))
    middle = p[:, 1:] + np.einsum("tnij,nj->tni", R[:, 1:], arm.balance)          # center of mass of each moving link
    pull = np.array([0, 0, -9.81]) * arm.mass[:, None]
    out = np.zeros((len(p), 5))
    for j in range(5):
        turning = np.cross(middle[:, j:] - p[:, j + 1, None], pull[j:]).sum(1)
        out[:, j] = (turning * (R[:, j + 1] @ arm.axis[j])).sum(1)
    return out


def sagged(arm: Arm, log_deg, give, convention="lerobot-old") -> np.ndarray:
    """The log as the arm really stood, if every joint gives way by `give` degrees per newton meter of the arm's weight."""
    log = np.array(log_deg, float)
    log[:, :5] += give * load(arm, log, convention) * arm.conventions[convention]["sign"]
    return log
