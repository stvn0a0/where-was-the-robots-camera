"""Sharpen a solved camera: draw the arm from it, and pull the drawn outline onto the edges in the video."""
import functools

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from armcam.arm import Arm, link_poses, model_angles, sagged
from armcam.models import model_xml
from armcam.solve import Answer, Edges, _answer, _fit, _predict_places, _prepare, _small_turn, _untangle, alike, log_at

WIDER = 1.3               # the drawing shows more than the video, because a bent lens sees further into the corners
FRAMES = 40               # pictures used, as different in pose as possible
REACH = (12, 10, 8, 6, 5, 5)         # how far across the outline to look for an edge, in 640-wide pixels, round by round
FAINT = .06               # a change in color this small (of 1) is no edge
LOOKS = 40                # one picture's outline counts as at most this many independent looks
SPECK = 120               # a closed line around fewer square pixels than this is a sliver of a hidden part, not an outline
EDGE_PX = 1.5             # typical error of a found edge


class _Pencil:
    """Draws which link is seen at each pixel, and how far away it is. Always 640 wide, like the solver's units."""

    def __init__(self, name, height):
        spec = mujoco.MjSpec.from_file(str(model_xml(name)))
        self.w, self.h = round(640 * WIDER), round(height * WIDER)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = self.w, self.h
        spec.visual.quality.offsamples = 0
        spec.stat.extent, spec.visual.map.znear, spec.visual.map.zfar = 1, .02, 12
        spec.worldbody.add_camera(name="cam")
        self.model = m = spec.compile()
        self.data, self.renderer, self.options = mujoco.MjData(m), mujoco.Renderer(m, self.h, self.w), mujoco.MjvOption()
        self.options.geomgroup[:] = [0, 0, 1, 0, 0, 0]
        self.link = np.append(m.geom_bodyid - 1, -1)          # body 0 is the world; the arm's links follow in order

    def draw(self, qpos, focal, R, t):
        """(h,w) link number, -1 for nothing, and distance along the line of sight in meters."""
        cam = self.model.camera("cam")
        cam.pos[:], cam.fovy[:] = -R.T @ t, np.degrees(2 * np.arctan(self.h / 2 / focal))
        mujoco.mju_mat2Quat(cam.quat, (R.T * [1, -1, -1]).ravel())
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        r = self.renderer
        r.update_scene(self.data, "cam", self.options)
        r.enable_segmentation_rendering()
        link = self.link[r.render()[..., 0]]
        r.disable_segmentation_rendering()
        r.enable_depth_rendering()
        depth = r.render().copy()
        r.disable_depth_rendering()
        return link, depth


@functools.cache
def _pencil(name, height):
    return _Pencil(name, height)


def outline(arm: Arm, qpos, focal, R, t, height=480, every=5):
    """Points on the arm's outline as this camera sees it: link number (m,), place on that link (m,3), and the
    direction (m,2) in the picture that leads away from the arm. The jaw that opens is left out: its log isn't an angle."""
    p = _pencil(arm.name, height)
    link, depth = p.draw(qpos, focal, R, t)
    solid = link >= 0
    gone = np.zeros_like(solid)                               # has nothing right next to it
    gone[1:-1, 1:-1] = ~(solid[:-2, 1:-1] & solid[2:, 1:-1] & solid[1:-1, :-2] & solid[1:-1, 2:])
    moving = gaussian_filter((link == 6).astype(np.float32), 3) > .02
    v, u = np.nonzero(solid & gone & ~moving)
    _, one = np.unique(v // every * 10_000 + u // every, return_index=True)      # one point in every little square
    v, u = v[one], u[one]
    soft = gaussian_filter(solid.astype(np.float32), 2)
    away = -np.stack([np.gradient(soft, axis=1)[v, u], np.gradient(soft, axis=0)[v, u]], 1)
    size = np.linalg.norm(away, axis=1)
    keep = size > 1e-3
    u, v, away = u[keep], v[keep], away[keep] / size[keep, None]
    d = depth[v, u][:, None]
    xy = (np.stack([u, v], 1) + .5 + .5 * away - [p.w / 2, p.h / 2]) / focal
    X = (np.hstack([xy, np.ones_like(d)]) * d - t) @ R
    links, places = link_poses(arm, np.asarray(qpos)[None])
    k = link[v, u]
    return k, np.einsum("mji,mj->mi", links[0, k], X - places[0, k]), away


def drawn_lines(answer: Answer, arm: Arm, clip_log, fps, frames) -> list[list[np.ndarray]]:
    """For each frame the arm's outline as the solved camera sees it, link by link: closed lines (m,2) in the video's own
    pixels. The jaw that opens is left out: its log isn't an angle."""
    from contourpy import contour_generator
    (w, h), focal, k1 = answer.lens.size, answer.focal_px, answer.lens.k1
    unit = w / 640
    p = _pencil(arm.name, round(h / unit))
    log, _ = log_at(sagged(arm, clip_log, answer.give, answer.convention), np.asarray(frames) - answer.delay_ms / 1000 * fps)
    out = []
    for qpos in model_angles(arm, log, answer.zeros_deg, answer.convention):
        link, _ = p.draw(qpos, focal / unit, answer.R, answer.t)
        lines = []
        for part in ([0, 1], [2], [3], [4], [5]):                  # the base and what turns on it look like one piece
            seen = gaussian_filter(np.isin(link, part).astype(np.float32), .7)
            for line in contour_generator(z=seen).lines(.5):
                x, y = line.T
                if abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2 >= SPECK:
                    x = (line + .5 - [p.w / 2, p.h / 2]) / (focal / unit)
                    lines.append(focal * (1 + k1 * (x ** 2).sum(1, keepdims=True)) * x + [w / 2, h / 2])
        out.append(lines)
    return out


def _find_edges(picture, uv, away, reach):
    """Look across the outline, up to `reach` steps either way, for the strongest edge that isn't too far off.
    Returns how far it is (m,) and how clear it is (m,) from 0 to 1."""
    s = np.arange(-reach - 1, reach + 1.01, .5)
    along = np.stack([-away[:, 1], away[:, 0]], 1)
    at = uv[:, None, None] + s[:, None, None] * away[:, None, None] + np.array([-1, 0, 1])[:, None] * along[:, None, None] - .5
    line = np.stack([map_coordinates(c, [at[..., 1], at[..., 0]], order=1, mode="constant", cval=np.nan) for c in np.moveaxis(picture, -1, 0)], -1)
    line = line.mean(2)
    jump = np.nan_to_num(np.linalg.norm(line[:, 4:] - line[:, :-4], axis=-1))
    s = s[2:-2]
    best = (jump * np.exp(-(s / reach) ** 2)).argmax(1)
    rows = np.arange(len(uv))
    clear = jump[rows, best]
    return s[best], np.where(clear > FAINT, clear / (clear + 4 * FAINT), 0)


def _spread_out(log, count):
    """Rows whose poses are as different from each other as possible."""
    rows = [0]
    far = np.full(len(log), np.inf)
    while len(rows) < min(count, len(log)):
        far = np.minimum(far, ((log[:, :5] - log[rows[-1], :5]) ** 2).sum(1) + 1e-3 * np.abs(np.arange(len(log)) - rows[-1]))
        rows.append(int(far.argmax()))
    return np.sort(rows)


def sharpen(answer: Answer, found, clip, arm: Arm, rules: dict) -> Answer:
    """The same answer with the camera, joint errors and delay fitted to the outline as well as to the points."""
    if answer.lens is None:
        return answer
    d, same = _prepare(found, clip.log, clip.fps, clip.size, arm, rules, answer.convention)
    unit, height = 640 / clip.size[0], round(640 * clip.size[1] / clip.size[0])
    v = np.concatenate([[np.log(answer.focal_px * unit), answer.lens.k1], np.zeros(3), answer.t, answer.zeros_deg, [answer.delay_ms / 1000, answer.give]])
    R0 = answer.R
    _untangle(d, v, R0, 1)
    frames = d.frames[_spread_out(d.log[d.frames], FRAMES)]
    share = 1 / alike(d.log[frames], rules["ranges"]["alike_deg"]).sum(1)
    pictures = {i: gaussian_filter(p.astype(np.float32) / 255, (1 / unit, 1 / unit, 0)) for i, p in clip.walk(frames)}
    for reach in REACH:
        R, focal = _small_turn(v[2:5]) @ R0, float(np.exp(v[0]))
        logs, _ = log_at(d.log + v[14] * d.pull, frames - v[13] * d.fps)
        qpos, parts = model_angles(arm, logs, v[8:13], answer.convention), []
        for i, q, w in zip(frames, qpos, share):
            link, offset, away = outline(arm, q, focal, R, v[5:8], height)
            uv, _ = _predict_places(d, v, R0, np.full(len(link), i), link, offset)
            shift, clear = _find_edges(pictures[i], uv / unit, away, reach / unit)
            parts.append((np.full(len(link), i), link, offset, away, (uv * away).sum(1) + shift * unit,
                          clear * w * min(1, LOOKS / max(len(link), 1))))
        d.edges = Edges(*(np.concatenate(x) for x in zip(*parts)), EDGE_PX)
        v, _ = _fit(d, v, R0, 1, np.arange(15), 15)
        _untangle(d, v, R0, 1)
    d.edges = None                       # the ranges come from the points alone, so they never get narrower by this
    return _answer(d, v, R0, rules, same)
