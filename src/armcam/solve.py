"""Work out the camera, the joints' zero errors and the video's delay from points found in the video.

Least squares: look for the 15 numbers that make the arm's known points land where the finder saw them.
0 log focal length, 1 k1, 2-4 small turn of the camera, 5-7 its shift, 8-12 zero errors (degrees), 13 delay (seconds),
14 how much the joints give way under the arm's weight (degrees per newton meter).
"""
import tomllib
from dataclasses import dataclass, replace

import numpy as np

from armcam.arm import Arm, link_poses, model_angles, points, sagged, turn
from armcam.camera import Lens, project, project_with_slopes
from armcam.models import ROOT

JOINTS = ("pan", "lift", "elbow", "wrist_bend", "wrist_roll")
MOVING_TIP = 9                                  # the gripper's log isn't an angle that can be trusted
PAIRS = np.array([[0, 1], [2, 3], [4, 5], [10, 11]])      # two sides of the same thing, which the finder may mix up
DELAY = (-.05, .25)                             # seconds the video may lag behind the log
# What is believed before looking at any video: value and how far off it could be. None means nothing.
BELIEF = np.array([[np.log(550), .7], [0, .1], *[[0, 100]] * 3, *[[0, 100]] * 3, [0, 5], *[[0, 10]] * 4, [.1, .09], [0, 5]], float)
FAR_OFF = 2.                                    # beyond this many typical errors a point counts less and less
INSIDE_95 = 7.815                               # chi-square, three directions
AT_ONCE = 64                                    # frames compared with all others at a time, as in C++: the whole table of a long recording wouldn't fit in memory


def load_rules() -> dict:
    return tomllib.loads((ROOT / "eval" / "rules.toml").read_text(encoding="utf-8"))


@dataclass
class Answer:
    status: str                       # "answer" or "cannot tell"
    reason: str
    lens: Lens | None = None
    focal_px: float | None = None
    R: np.ndarray | None = None       # the camera sees a point X (from the arm's physical base) at R X + t
    t: np.ndarray | None = None
    camera_arm: np.ndarray | None = None     # relative to where the log says the base points: what training on the log needs
    camera_base: np.ndarray | None = None    # relative to the physical base; None when the video doesn't show it well enough
    zeros_deg: np.ndarray | None = None
    delay_ms: float | None = None
    ranges: dict | None = None        # 95% ranges
    camera_cov: np.ndarray | None = None     # of camera_arm
    width_cm: float = np.inf          # how far the camera's 95% region reaches from its middle
    typical_miss_px: float = np.inf   # at 640 by 480
    convention: str = "lerobot-old"
    give: float = 0.                  # degrees that a joint gives way per newton meter of the arm's own weight


# ---- the model and its slopes ----------------------------------------------------------------------------------------

@dataclass
class _Data:
    arm: Arm
    convention: str
    log: np.ndarray
    fps: float
    size: tuple
    frames: np.ndarray       # (n,)
    xy: np.ndarray           # (n,12,2) found places, in 640-wide pixels
    sigma: np.ndarray        # (n,12)
    use: np.ndarray          # (n,12) bool
    share: np.ndarray        # (n,) weight of each frame: ten frames of the same pose count as one
    pull: np.ndarray         # (T,6) the arm's weight on each joint, in the log's directions
    edges: object = None     # what outline.py adds

    def pick(self, rows):
        return _Data(self.arm, self.convention, self.log, self.fps, self.size, self.frames[rows], self.xy[rows],
                     self.sigma[rows], self.use[rows], self.share[rows], self.pull)


@dataclass
class Edges:
    """Points on the arm's drawn outline, and how far across the outline the video's edge lies."""
    frames: np.ndarray       # (m,)
    link: np.ndarray         # (m,)
    offset: np.ndarray       # (m,3) place on the link
    away: np.ndarray         # (m,2) direction across the outline
    at: np.ndarray           # (m,) where the video's edge is, along that direction
    weight: np.ndarray       # (m,)
    sigma: float


def log_at(log, u):
    """Joint log at fractional rows, and how fast it changes per row."""
    within = np.clip(u, 0, len(log) - 1)
    i = np.minimum(within.astype(int), len(log) - 2)
    step = log[i + 1] - log[i]
    return log[i] + step * (within - i)[:, None], step * (within == u)[:, None]


def _predict(d: _Data, v, R0):
    """Pixels (n,12,2) of the arm's points and their slopes (n,12,2,15)."""
    n = len(d.frames)
    uv, J = _predict_places(d, v, R0, np.repeat(d.frames, 12), np.tile(d.arm.link, n), np.tile(d.arm.offset, (n, 1)))
    return uv.reshape(n, 12, 2), J.reshape(n, 12, 2, 15)


def _predict_places(d, v, R0, frames, link, offset):
    """The same for any places (m,3) on any links (m,) in any frames (m,)."""
    some, row = np.unique(frames, return_inverse=True)
    m, sign = len(frames), np.radians(d.arm.conventions[d.convention]["sign"])
    when = some - v[13] * d.fps
    log, step = log_at(d.log + v[14] * d.pull, when)
    pull, _ = log_at(d.pull, when)
    links, places = link_poses(d.arm, model_angles(d.arm, log, v[8:13], d.convention))
    X = places[row, link] + np.einsum("mij,mj->mi", links[row, link], offset)
    turned = np.zeros((m, 3, 5))                                       # how each place moves when a joint turns
    for j in range(5):
        beyond = link > j
        r = row[beyond]
        turned[beyond, :, j] = np.cross((links[:, j + 1] @ d.arm.axis[j])[r], X[beyond] - places[r, j + 1])
    turned = turned * sign
    R = _small_turn(v[2:5]) @ R0
    RX = X @ R.T
    lens = Lens(np.exp(v[0]), v[1], (640, 640 * d.size[1] / d.size[0]))
    uv, by_focal, by_k1, by_Y = project_with_slopes(RX + v[5:8], lens)
    J = np.empty((m, 2, 15))
    J[..., 0], J[..., 1], J[..., 5:8] = by_focal, by_k1, by_Y
    spin = _left_slopes(v[2:5])
    J[..., 2:5] = by_Y @ np.stack([np.cross(spin[:, k], RX) for k in range(3)], -1)
    by_X = by_Y @ R
    J[..., 8:13] = -by_X @ turned
    J[..., 13] = -d.fps * np.einsum("mij,mjk,mk->mi", by_X, turned, step[row, :5])
    J[..., 14] = np.einsum("mij,mjk,mk->mi", by_X, turned, pull[row, :5])
    return uv, J


def _small_turn(w):
    a = np.linalg.norm(w)
    return turn(w / a, np.array([a]))[0] if a > 1e-12 else np.eye(3)


def _left_slopes(w):
    """Column k is the axis around which the camera turns when w[k] grows (the left Jacobian of a rotation)."""
    a = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if a < 1e-6:
        return np.eye(3) + K / 2
    return np.eye(3) + (1 - np.cos(a)) / a ** 2 * K + (a - np.sin(a)) / a ** 3 * K @ K


# ---- least squares ---------------------------------------------------------------------------------------------------

def _cost(d, v, R0, soften, free, slopes=True):
    """Total cost; with slopes also the normal equations' matrix and right side."""
    uv, J = _predict(d, v, R0)
    off = uv - d.xy
    sigma = np.maximum(d.sigma, soften)
    e2 = (off ** 2).sum(-1) / sigma ** 2
    w = d.share[:, None] * d.use
    gap = (v - BELIEF[:, 0]) / BELIEF[:, 1]
    cost = (w * FAR_OFF ** 2 * np.log1p(e2 / FAR_OFF ** 2)).sum() + (gap[free] ** 2).sum()
    if d.edges:
        e = d.edges
        at, K = _predict_places(d, v, R0, e.frames, e.link, e.offset)
        across = (at * e.away).sum(1) - e.at
        far = (across / e.sigma) ** 2
        cost += (e.weight * FAR_OFF ** 2 * np.log1p(far / FAR_OFF ** 2)).sum()
    if not slopes:
        return cost
    w = w / sigma ** 2 / (1 + e2 / FAR_OFF ** 2)
    J = J[..., free]
    WJ = (J * w[..., None, None]).reshape(-1, J.shape[-1])
    A = WJ.T @ J.reshape(-1, J.shape[-1]) + np.diag(1 / BELIEF[free, 1] ** 2)
    g = WJ.T @ off.reshape(-1) + gap[free] / BELIEF[free, 1]
    if d.edges:
        K = np.einsum("mi,mik->mk", e.away, K[..., free])
        WK = K * (e.weight / e.sigma ** 2 / (1 + far / FAR_OFF ** 2))[:, None]
        A, g = A + WK.T @ K, g + WK.T @ across
    return cost, A, g


def _fit(d, v, R0, soften, free, rounds):
    """Levenberg-Marquardt: jump to where a straight-line model of the misses would be smallest; if that made
    things worse, take a shorter, more careful step."""
    free, v, careful = np.asarray(free), v.copy(), 1e-3
    cost, A, g = _cost(d, v, R0, soften, free)
    for _ in range(rounds):
        step = np.linalg.solve(A + careful * np.diag(np.diag(A)), -g)
        new = v.copy()
        new[free] += step
        new[1], new[13] = np.clip(new[1], -.5, .5), np.clip(new[13], *DELAY)
        trial = _cost(d, new, R0, soften, free, slopes=False)
        if trial < cost:
            small = cost - trial < 1e-7 * cost
            v, careful = new, max(careful / 5, 1e-9)
            if small:
                break
            cost, A, g = _cost(d, v, R0, soften, free)
        else:
            careful *= 6
            if careful > 1e6:
                break
    return v, cost


def _untangle(d, v, R0, soften):
    """Let every joint in every frame take whichever order of near and far face fits better. Returns how many changed."""
    uv, _ = _predict(d, v, R0)
    a, b = PAIRS.T
    def cost(xy, sigma, use):
        e2 = ((uv - xy) ** 2).sum(-1) / np.maximum(sigma, soften) ** 2
        return use * np.log1p(e2 / FAR_OFF ** 2)
    other = np.arange(12)
    other[a], other[b] = b, a
    now = cost(d.xy, d.sigma, d.use)
    swapped = cost(d.xy[:, other], d.sigma[:, other], d.use[:, other])
    flip = swapped[:, a] + swapped[:, b] < now[:, a] + now[:, b] - 1e-9
    for k, (i, j) in enumerate(PAIRS):
        r = flip[:, k]
        for x in (d.xy, d.sigma, d.use):
            x[r, i], x[r, j] = x[r, j].copy(), x[r, i].copy()
    return int(flip.sum())


def _starts(d, count=24):
    """Cameras all around the arm, aimed at it, each as far away as makes the arm the size it has in the picture."""
    X = points(d.arm, log_at(d.log, d.frames.astype(float))[0], convention=d.convention)[:, :MOVING_TIP]
    use = d.use[:, :MOVING_TIP]
    middle, spread = X[use].mean(0), np.sqrt(((X[use] - X[use].mean(0)) ** 2).sum(-1).mean())
    seen = d.xy[:, :MOVING_TIP][use]
    center = np.median(seen, 0)
    wide = np.sqrt(((seen - center) ** 2).sum(-1).clip(0, 250 ** 2).mean())
    far = np.clip(550 * spread * .82 / max(wide, 10), .15, 3)
    for up in np.radians([8, 32, 62]):
        for around in np.arange(count // 3) * 2 * np.pi / (count // 3):
            z = -np.array([np.cos(up) * np.cos(around), np.cos(up) * np.sin(around), np.sin(up)])
            x = np.cross(z, [0, 0, 1.])
            x /= np.linalg.norm(x)
            R = np.stack([x, np.cross(z, x), z])
            aim = np.append((center - [320, 320 * d.size[1] / d.size[0]]) / 550, 1) * far
            v = BELIEF[:, 0].copy()
            v[5:8] = aim - R @ middle
            yield v, R


def alike(log, degrees, some=slice(None)) -> np.ndarray:
    """How much of the finder's mistake two frames share, from 1 (same pose) down to 0 (nothing in common). `some` rows against all."""
    far = ((log[some, None, :5] - log[None, :, :5]) ** 2).sum(-1)
    return np.exp(-far / (2 * degrees ** 2))


def _parts(n):
    return [slice(first, first + AT_ONCE) for first in range(0, n, AT_ONCE)]


# ---- the answer ------------------------------------------------------------------------------------------------------

def _prepare(found, clip_log, fps, size, arm, rules, convention):
    """The usable frames in 640-wide pixels, or None when there are too few, and how many there are."""
    unit, limits = 640 / size[0], rules["refuse"]
    use = found.seen > rules["use"]["seen"]
    use[:, MOVING_TIP] = False
    good = use.sum(1) >= limits["points"]
    if good.sum() < limits["frames"]:
        return None, good.sum()
    clip_log, frames = np.asarray(clip_log, float), np.asarray(found.frames)[good]
    poses = clip_log[frames]
    shared = np.concatenate([alike(poses, rules["ranges"]["alike_deg"], some).sum(1) for some in _parts(len(poses))])
    return _Data(arm, convention, clip_log, fps, tuple(size), frames, found.xy[good] * unit,
                 np.maximum(found.sigma[good] * unit, 1), use[good], 1 / shared,
                 sagged(arm, clip_log, 1, convention) - clip_log), good.sum()


def solve(found, clip_log, fps, size, arm: Arm, rules: dict, convention="lerobot-old") -> Answer:
    limits = rules["refuse"]
    d, usable = _prepare(found, clip_log, fps, size, arm, rules, convention)
    if d is None:
        return Answer("cannot tell", f"too little of the arm is visible: {usable} frames show {limits['points']} or more "
                                     f"points, and {limits['frames']} are needed", convention=convention)
    frames = d.frames
    camera_only, everything = [0, 2, 3, 4, 5, 6, 7], list(range(15))
    few = d.pick(np.unique(np.linspace(0, len(frames) - 1, 40).astype(int)))
    few.share = np.ones(len(few.frames))
    tries = []
    for v, R0 in _starts(few):
        v, _ = _fit(few, v, R0, 40, camera_only, 12)
        v, cost = _fit(few, v, R0, 12, camera_only, 8)
        tries.append((cost, v, R0))
    best = None
    for _, v, R0 in sorted(tries, key=lambda t: t[0])[:3]:
        mine = d.pick(np.arange(len(frames)))                 # its own copy, as faces get untangled in place
        for soften in (10, 4, 1, 1, 1, 1):
            v, cost = _fit(mine, v, R0, soften, everything, 15)
            if not _untangle(mine, v, R0, soften) and soften == 1:
                break
        v, cost = _fit(mine, v, R0, 1, everything, 30)
        if best is None or cost < best[0]:
            best = cost, v, R0, mine
    _, v, R0, d = best
    return _answer(d, v, R0, rules)


def _camera_places(d, v, R0):
    """Camera relative to the physical base, and relative to the base direction the log claims."""
    base = -(_small_turn(v[2:5]) @ R0).T @ v[5:8]
    a, j = d.arm, 0
    angle = np.radians(d.arm.conventions[d.convention]["sign"][0] * v[8])
    axis = a.rotation[j] @ a.axis[j]                          # the base's turning axis, which goes through position[0]
    return base, a.position[j] + turn(axis, np.array([angle]))[0] @ (base - a.position[j])


def _answer(d, v, R0, rules):
    limits = rules["refuse"]
    uv, J = _predict(d, v, R0)
    miss = np.linalg.norm(uv - d.xy, axis=-1)
    typical = float(np.median(miss[d.use]))
    _, A, _ = _cost(d, v, R0, 1, np.arange(15))
    # How far could the finder's mistakes have pushed the answer, if frames of similar poses share them?
    sigma = np.maximum(d.sigma, 1)
    e2 = (miss / sigma) ** 2
    calm = d.share[:, None] * d.use / (1 + e2 / FAR_OFF ** 2)
    pull = (J * (calm / sigma)[..., None, None]).reshape(len(J), -1)
    poses, pushed = d.log[d.frames], np.zeros((15, 15))
    for some in _parts(len(J)):
        shared = alike(poses, rules["ranges"]["alike_deg"], some) @ pull
        pushed += np.einsum("nkj,nkl->jl", pull[some].reshape(-1, 24, 15), shared.reshape(-1, 24, 15))
    # If the points miss by more than the finder promised, widen everything by that much.
    worse = max(1, (calm * e2).sum() / max(2 * calm.sum() - 15, calm.sum() / 2))
    inverse = np.linalg.inv(A)
    cov = inverse @ (pushed + np.diag(1 / BELIEF[:, 1] ** 2)) @ inverse * worse * rules["ranges"]["widen"] ** 2
    h = np.array([1e-4, 1e-4, *[1e-5] * 6, *[1e-3] * 5, 1e-4, 1e-3])
    slope = np.array([np.subtract(_camera_places(d, v + s, R0), _camera_places(d, v - s, R0)) / (2 * s.sum()) for s in np.diag(h)])
    base, by_log = _camera_places(d, v, R0)
    base_cov, arm_cov = (slope[:, k].T @ cov @ slope[:, k] for k in (0, 1))
    reach = lambda c: float(np.sqrt(INSIDE_95 * np.linalg.eigvalsh(c)[-1])) * 100
    allowed = max(limits["camera_cm"], limits["camera_share"] * np.linalg.norm(by_log) * 100)
    sd, unit = 1.96 * np.sqrt(np.diag(cov)), d.size[0] / 640
    ranges = {"focal_px": tuple(np.exp(v[0] + sd[0] * np.array([-1, 1])) * unit), "k1": (v[1] - sd[1], v[1] + sd[1]),
              "delay_ms": tuple(1000 * (v[13] + sd[13] * np.array([-1, 1])))}
    ranges["give"] = (v[14] - sd[14], v[14] + sd[14])
    ranges |= {f"{name}_deg": (v[8 + j] - sd[8 + j], v[8 + j] + sd[8 + j]) for j, name in enumerate(JOINTS)}
    focal = float(np.exp(v[0]) * unit)
    a = Answer("answer", "", Lens(focal, float(v[1]), d.size), focal, _small_turn(v[2:5]) @ R0, v[5:8].copy(), by_log,
               base if reach(base_cov) <= allowed else None, v[8:13].copy(), float(1000 * v[13]), ranges, arm_cov,
               reach(arm_cov), typical, d.convention, float(v[14]))
    if typical > limits["miss_px"]:
        a.status, a.reason = "cannot tell", (f"the points don't match this arm: even the best camera typically misses them by "
                                             f"{typical:.0f} px. It may be another arm, a moved camera, or angles in other units")
    elif a.width_cm > allowed:
        why = ("the arm barely moves" if d.share.sum() < 2 else
               "a near, wide lens and a far, narrow one fit this video about equally well")
        a.status, a.reason = "cannot tell", f"{why}, so the camera could be {a.width_cm:.0f} cm away from the best guess"
    return a


def other_camera(answer: Answer, found, clip_log, fps, size, arm: Arm, rules: dict, frames, focal_px) -> Answer:
    """The best camera for these few frames alone if the lens had this focal length. Joint errors and delay stay as solved.
    This is how a wrong camera gets to look right: nothing says that it's any good on the other frames."""
    d, _ = _prepare(found, clip_log, fps, size, arm, rules, answer.convention)
    d = d.pick(np.nonzero(np.isin(d.frames, frames))[0])
    d.share = np.ones(len(d.frames))
    unit, R0 = size[0] / 640, answer.R
    v = np.concatenate([[np.log(focal_px / unit), answer.lens.k1], np.zeros(3), answer.t, answer.zeros_deg, [answer.delay_ms / 1000, answer.give]])
    log, _ = log_at(sagged(arm, d.log, answer.give, d.convention), d.frames - v[13] * fps)
    middle = points(arm, log, answer.zeros_deg, d.convention)[:, :MOVING_TIP].reshape(-1, 3).mean(0)
    v[7] += (R0 @ middle + answer.t)[2] * (focal_px / answer.focal_px - 1)         # step back until the arm is as big as before
    _untangle(d, v, R0, 1)
    for soften in (10, 4, 1):
        v, _ = _fit(d, v, R0, soften, np.arange(2, 8), 40)
    return replace(answer, reason="fits only the frames it was made for", lens=Lens(focal_px, answer.lens.k1, size), focal_px=focal_px,
                   R=_small_turn(v[2:5]) @ R0, t=v[5:8].copy(), camera_arm=_camera_places(d, v, R0)[1], camera_base=None,
                   ranges=None, camera_cov=None, width_cm=np.inf, typical_miss_px=np.inf)


def inside(answer: Answer, true_xyz) -> bool:
    """Is this place inside the 95% region of the camera (relative to the arm's logged zero)?"""
    off = np.asarray(true_xyz) - answer.camera_arm
    return bool(off @ np.linalg.solve(answer.camera_cov, off) <= INSIDE_95)


def drawn_points(answer: Answer, arm: Arm, clip_log, fps, frames) -> np.ndarray:
    """(n,12,2): where the solved camera would see the arm's points in these frames, in the video's own pixels."""
    log, _ = log_at(sagged(arm, clip_log, answer.give, answer.convention), np.asarray(frames) - answer.delay_ms / 1000 * fps)
    return project(points(arm, log, answer.zeros_deg, answer.convention), answer.lens, answer.R, answer.t)
