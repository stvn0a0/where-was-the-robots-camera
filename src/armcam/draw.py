"""Drawn pictures of the arm, with the 12 points labeled, to train the point finder on.

MuJoCo renders the arm in a random pose, color, light and camera. Around it go a photo, a table, clutter, wires,
stickers and the faults of cheap cameras. No real picture of a robot is ever used.

usage: python -m armcam.draw --split train --count 60000 --workers 8
"""
import argparse
import functools
import io
import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import binary_dilation, binary_erosion, uniform_filter

from armcam.arm import link_poses, load_arm, model_angles, points
from armcam.clips import download, fetch_dataset, practice
from armcam.models import DATA, model_xml

W, H = 512, 384
DRAWN = DATA / "drawn"
CONVENTION = "lerobot-old"        # poses are written as older-LeRobot joint logs, which either arm can strike
LOG_LOW, LOG_HIGH = np.array([-110, -10, -10, -95, -160, 0.]), np.array([110, 190, 180, 95, 160, 100.])
# How far in front of a point the arm's surface may be before the point counts as hidden, in meters.
# The roll and jaw pivot points sit inside the arm, so they get more.
SURFACE = np.array([.006] * 6 + [.045, .012, .03, .012, .01, .01])
EXTRA = 9000                      # object number given to everything that isn't arm or table


# ---- what the drawings are made from ---------------------------------------------------------------------------------

@functools.cache
def _coco():
    return zipfile.ZipFile(download("http://images.cocodataset.org/zips/val2017.zip", DATA / "coco" / "val2017.zip"))


NEW_PHOTOS = DATA / "coco" / "new.zip"          # scripts/new_photos.py fetches them


@functools.cache
def _new_photos():
    return zipfile.ZipFile(NEW_PHOTOS)


@functools.cache
def photos(split: str) -> list[str]:
    if split == "new":
        return sorted(_new_photos().namelist())
    names = sorted(n for n in _coco().namelist() if n.endswith(".jpg"))
    order = np.random.default_rng(1).permutation(len(names))
    return [names[i] for i in (order[500:] if split == "train" else order[:500])]


@functools.cache
def real_poses() -> np.ndarray:
    """Poses from the practice accounts' joint logs. Logs only: none of their videos is touched here."""
    saved = DATA / "real_poses.npy"
    if not saved.exists():
        import pyarrow.parquet as pq
        out = []
        for r in practice():
            home = fetch_dataset(r.dataset, ["meta/info.json"])
            count = min(12, json.loads((home / "meta/info.json").read_text(encoding="utf-8"))["total_episodes"])
            files = [f"data/chunk-000/episode_{e:06d}.parquet" for e in range(count)]
            fetch_dataset(r.dataset, files)
            log = [pq.read_table(home / f, columns=["observation.state"])["observation.state"].to_pylist() for f in files]
            log = np.concatenate([np.array(x, float)[::5] for x in log])
            out.append(log[np.linspace(0, len(log) - 1, 600).astype(int)])     # every account counts the same
        np.save(saved, np.concatenate(out))
    return np.load(saved)


# ---- the arm in MuJoCo -----------------------------------------------------------------------------------------------

class Stage:
    """One arm with a table, a camera and three lights."""

    def __init__(self, name):
        self.arm = load_arm(name)
        spec = mujoco.MjSpec.from_file(str(model_xml(name)))
        spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
        spec.visual.quality.shadowsize, spec.visual.quality.offsamples = 2048, 4
        spec.stat.extent, spec.visual.map.znear, spec.visual.map.zfar = 1, .02, 12
        spec.worldbody.add_camera(name="cam")
        for i in range(3):
            spec.worldbody.add_light(name=f"light{i}", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        floor = -.0024 if name == "so101" else 0
        spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, .1], pos=[0, 0, floor], group=1)
        self.model = m = spec.compile()
        self.data = mujoco.MjData(m)
        self.pretty = mujoco.Renderer(m, H, W)
        m.vis.quality.offsamples = 0            # smoothing would blend object numbers and distances at edges
        self.exact = mujoco.Renderer(m, H, W)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        self.table = m.geom("table").id
        self.light = [m.light(f"light{i}").id for i in range(3)]
        self.visual = [i for i in range(m.ngeom) if m.geom_group[i] == 2]
        mesh = {i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[i]) for i in self.visual}
        self.motors = [i for i in self.visual if mesh[i].endswith("_Motor") or mesh[i].startswith("sts3215")]
        self.printed = [i for i in self.visual if i not in self.motors]
        bodies = {"so100": ["Fixed_Jaw", "Moving_Jaw"], "so101": ["gripper", "moving_jaw_so101_v1"]}[name]
        self.gripper = [i for i in self.printed if m.body(m.geom_bodyid[i]).name in bodies]
        m.geom_matid[:] = -1

    def pose(self, log):
        """Strike the pose of one row of an older-LeRobot joint log."""
        self.log = np.asarray(log, float)[None]
        self.data.qpos[:] = model_angles(self.arm, self.log, convention=CONVENTION)[0]
        self.points = points(self.arm, self.log, convention=CONVENTION)[0]

    def look(self, camera, at, fovy, roll=0.0):
        """Put the camera at `camera`, aimed at `at`, turned by `roll` radians around its own line of sight."""
        camera, at = np.asarray(camera, float), np.asarray(at, float)
        z = (camera - at) / np.linalg.norm(camera - at)
        x = np.cross([0, 0, 1.], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        c, s = np.cos(roll), np.sin(roll)
        self.camera, self.axes = camera, np.stack([c * x + s * y, c * y - s * x, z], 1)
        self.focal = H / 2 / np.tan(np.radians(fovy / 2))
        cam = self.model.camera("cam")
        cam.pos[:], cam.fovy[:] = camera, fovy
        mujoco.mju_mat2Quat(cam.quat, self.axes.ravel())
        mujoco.mj_forward(self.model, self.data)

    def project(self, X):
        """Picture places (n,2) and distances along the line of sight (n,)."""
        c = (X - self.camera) @ self.axes
        away = -c[:, 2]
        safe = np.where(away > 1e-3, away, 1e-3)
        return np.stack([W / 2 + self.focal * c[:, 0] / safe, H / 2 - self.focal * c[:, 1] / safe], 1), away

    def render(self, extras=(), gloss=(.5, .5)):
        """Color (0 to 1), the number of the object behind each pixel (-1 for nothing), and distance in meters."""
        for r in (self.pretty, self.exact):
            r.update_scene(self.data, "cam", self.options)
            for g in r.scene.geoms[:r.scene.ngeom]:
                if g.objid in self.printed:
                    g.specular, g.shininess = gloss
            for put in extras:
                g = r.scene.geoms[r.scene.ngeom]
                put(g)
                g.category, g.segid, g.objid, g.objtype = mujoco.mjtCatBit.mjCAT_DYNAMIC, r.scene.ngeom, EXTRA, 5
                r.scene.ngeom += 1
        color, r = self.pretty.render().astype(np.float32) / 255, self.exact
        r.enable_segmentation_rendering()
        number = r.render()[..., 0].copy()
        r.disable_segmentation_rendering()
        r.enable_depth_rendering()
        depth = r.render().copy()
        r.disable_depth_rendering()
        return color, number, depth

    def labels(self, depth=None):
        """(12,4): x, y, inside the picture, visible."""
        if depth is None:
            depth = self.render()[2]
        xy, away = self.project(self.points)
        inside = (away > .02) & (xy > 0).all(1) & (xy < [W, H]).all(1)
        u, v = np.clip(xy.astype(int), 0, [W - 1, H - 1]).T
        visible = inside & (depth[v, u] > away - SURFACE)
        return np.column_stack([xy, inside, visible]).astype(np.float32)


@functools.cache
def stage(name: str) -> Stage:
    return Stage(name)


# ---- random choices --------------------------------------------------------------------------------------------------

class Dice:
    """Random choices for one picture. The check split has its own photos, hues and light."""

    def __init__(self, seed, split):
        self.g, self.split, self.photos = np.random.default_rng([split == "check", seed]), split, photos(split)

    def chance(self, p):
        return self.g.random() < p

    def photo(self, w, h):
        g = self.g
        name = self.photos[g.integers(len(self.photos))]
        im = Image.open(io.BytesIO((_coco() if name.startswith("val2017/") else _new_photos()).read(name))).convert("RGB")
        scale, shape = g.uniform(.45, 1), w / h
        cw, ch = im.width * scale, im.height * scale
        cw, ch = (ch * shape, ch) if cw / ch > shape else (cw, cw / shape)
        x, y = g.uniform(0, im.width - cw), g.uniform(0, im.height - ch)
        return np.asarray(im.resize((w, h), Image.BILINEAR, box=(x, y, x + cw, y + ch)), np.float32) / 255

    def color(self, saturation=(.45, 1), value=(.3, 1)):
        while True:
            h = self.g.random()
            if (h * 5 % 1 < .2) == (self.split == "check"):      # five narrow bands of hue are kept for checking
                break
        s, v = self.g.uniform(*saturation), self.g.uniform(*value)
        k = (np.array([5, 3, 1]) + h * 6) % 6
        return v - v * s * np.clip(np.minimum(k, 4 - k), 0, 1)

    def plastic(self):
        r = self.g.random()
        if r < .33:
            return np.clip(self.g.uniform(.01, .11) + self.g.uniform(-.01, .01, 3), .005, 1)     # black
        if r < .55:
            return np.full(3, self.g.uniform(.75, 1))                                            # white
        if r < .62:
            return np.full(3, self.g.uniform(.3, .6))                                            # gray
        return self.color()

    def log(self):
        """A joint log row, and whether it comes from a real recording."""
        g = self.g
        if self.chance(.55):
            poses = real_poses()
            log, real = poses[g.integers(len(poses))] + g.normal(0, [15, 6, 6, 6, 8, 5]), True
        else:
            log, real = g.uniform(LOG_LOW, LOG_HIGH), False
            if self.chance(.6):
                log[:4] = [0, 109, 109, 52] + g.normal(0, [34, 43, 43, 34])
            if self.chance(.6):
                log[4] = g.choice([0, 90, -90]) + g.normal(0, 17)
        return np.clip(log, LOG_LOW, LOG_HIGH), real

    def camera(self, X):
        """Camera place, aim, field of view and roll, for an arm with these points."""
        g = self.g
        off_center = self.chance(.45)                            # then part of the arm is often cut off
        at = X.mean(0) + g.normal(0, [.17, .17, .12] if off_center else [.06, .06, .05])
        up = np.radians(g.uniform(-4, 88) if self.chance(.6) else g.uniform(5, 40))
        around, fovy = g.uniform(0, 2 * np.pi), g.uniform(28, 82)
        far = g.uniform(.14, .62) / np.tan(np.radians(fovy / 2)) * .62
        place = at + far * np.array([np.cos(up) * np.cos(around), np.cos(up) * np.sin(around), np.sin(up)])
        return place, at, fovy, g.normal(0, .08)


# ---- things in the scene besides the arm -----------------------------------------------------------------------------

def _solid(kind, size, place, turn, color):
    return lambda g: mujoco.mjv_initGeom(g, kind, np.asarray(size, float), np.asarray(place, float),
                                         np.asarray(turn, float).ravel(), np.append(color, 1).astype(np.float32))


def _wire(path, thick, color):
    def put(g, a, b):
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                            np.append(color, 1).astype(np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, thick, a, b)
    return [functools.partial(put, a=a, b=b) for a, b in zip(path, path[1:])]


def _smooth(P, n=6):
    """A smooth curve through the points P (Catmull-Rom)."""
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    a, b, c, d = P[:-3, None], P[1:-2, None], P[2:-1, None], P[3:, None]
    curve = .5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
    return np.vstack([curve.reshape(-1, 3), P[-2]])


def _things(dice, s):
    g, X, G = dice.g, s.points, mujoco.mjtGeom
    R, _ = link_poses(s.arm, s.data.qpos[None])
    out = []
    for _ in range(g.integers(0, 12)):                                              # clutter on the table
        size, r, around, turn = g.uniform(.008, .06, 3), g.uniform(.1, .45), *g.uniform(0, 2 * np.pi, 2)
        kind = g.choice([int(G.mjGEOM_BOX), int(G.mjGEOM_CYLINDER), int(G.mjGEOM_SPHERE)], p=[.55, .3, .15])
        if kind == G.mjGEOM_CYLINDER:
            size[2] = size[1]
        elif kind == G.mjGEOM_SPHERE:
            size[:] = size[0] / 2
        c, q = np.cos(turn), np.sin(turn)
        out.append(_solid(kind, size, (r * np.cos(around), r * np.sin(around), size[2]),
                          [[c, -q, 0], [q, c, 0], [0, 0, 1]], dice.color((0, 1), (.05, 1))))
    if dice.chance(.75):                                                            # wires along the arm
        joints = np.array([X[10:].mean(0) + [0, 0, .06], X[:2].mean(0), X[2:4].mean(0), X[4:6].mean(0), X[6], X[8]])
        side = (X[2] - X[3]) / np.linalg.norm(X[2] - X[3])
        for _ in range(g.integers(1, 3)):
            across, anchors = g.choice([-1, 1]) * g.uniform(0, .034) * side, []
            for a, b in zip(joints, joints[1:]):
                anchors += [a + across + g.normal(0, .012, 3), (a + b) / 2 + across + g.normal(0, .024, 3)]
            path = _smooth(np.array(anchors[g.integers(0, 4):]))
            colors = [(.75, .08, .08), (.85, .85, .85), (.05, .05, .05)] if dice.chance(.7) else [dice.color()] * 3
            for k, color in enumerate(colors[:g.integers(1, 4)]):
                out += _wire(path + [0, 0, .0016 * k], g.uniform(.0007, .0013), color)
    if dice.chance(.55):                                                            # screws in the round faces
        steel = np.full(3, g.uniform(.35, .85)) if dice.chance(.7) else np.full(3, .04)
        for j in range(6):
            link, away = s.arm.link[j], (X[j] - X[j ^ 1]) / np.linalg.norm(X[j] - X[j ^ 1])
            u = R[0, link] @ [0, 1, 0.] if abs(away @ (R[0, link] @ [0, 1, 0.])) < .9 else R[0, link] @ [0, 0, 1.]
            v = np.cross(away, u)
            for a, b in ((0, 0), (5, 5), (5, -5), (-5, 5), (-5, -5)):
                out.append(_solid(G.mjGEOM_SPHERE, np.full(3, .0021), X[j] + (a * u + b * v) / 1000 - .0012 * away, np.eye(3), steel))
    if dice.chance(.15):                                                            # a small camera on the gripper
        place = X[6] + R[0, 5] @ g.uniform(-.05, .05, 3)
        out.append(_solid(G.mjGEOM_BOX, g.uniform(.008, .02, 3), place, R[0, 5], np.full(3, g.uniform(.02, .9))))
    return out


def _paint_arm(dice, s):
    """Colors and light. Returns how glossy the plastic is, and how much too strong the light."""
    g, m = dice.g, s.model
    too_bright = g.uniform(1.7, 3.2) if dice.chance(.2) else 1
    main = np.full(3, g.uniform(.75, 1)) if too_bright > 1 and dice.chance(.75) else dice.plastic()
    other = dice.plastic() if dice.chance(.35) else main
    mixed, motors = dice.chance(.4), np.full(3, g.uniform(.02, .12))
    for i in s.printed:
        second = i in s.gripper or (mixed and dice.chance(.3))
        m.geom_rgba[i, :3] = np.clip((other if second else main) * g.uniform(.93, 1.05), 0, 1)
    for i in s.motors:
        m.geom_rgba[i, :3] = motors
    m.geom_rgba[s.table, :3] = 1
    tint = .06 if dice.split == "train" else .16
    for k, i in enumerate(s.light):
        up, around = g.uniform(.35, 1.5), g.uniform(0, 2 * np.pi)
        m.light_dir[i] = -np.array([np.cos(up) * np.cos(around), np.cos(up) * np.sin(around), np.sin(up)])
        m.light_pos[i] = -2 * m.light_dir[i]
        strength = g.uniform(.15, .8) if k == 0 else g.uniform(0, .35)
        m.light_diffuse[i] = strength * np.clip(1 + g.normal(0, tint, 3), .3, 1.7)
        m.light_specular[i] = g.uniform(0, .5)
        m.light_castshadow[i] = k == 0 and dice.chance(.75)
    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = g.uniform(.12, .45), g.uniform(0, .35)
    gloss = (g.uniform(.4, 1), g.uniform(.3, .9)) if dice.chance(.4) else (g.uniform(0, .3), g.uniform(.1, .5))
    return gloss, too_bright


# ---- from render to picture ------------------------------------------------------------------------------------------

def _clean_edges(color, solid):
    """The render blends solid things with the white table behind them, which would leave a bright rim around a dark
    arm once the table gets its color. Give the rim the color just inside it. Returns the rim, both sides, to soften later."""
    inner = binary_erosion(solid, border_value=1)
    share = uniform_filter(inner.astype(np.float32), 5)
    rim = solid & ~inner & (share > .01)
    color = color.copy()
    color[rim] = uniform_filter(color * inner[..., None], (5, 5, 0))[rim] / share[rim][:, None]
    return color, binary_dilation(solid) & ~inner


def _table(dice, s, color, on_table):
    """Give the white table a color and a pattern, and an edge beyond which the background shows."""
    g = dice.g
    u, v = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
    ray = np.stack([(u - W / 2) / s.focal, -(v - H / 2) / s.focal, -np.ones_like(u)], -1) @ s.axes.T
    t = np.where(ray[..., 2] < -1e-6, -s.camera[2] / np.minimum(ray[..., 2], -1e-6), 1e3)
    x, y, a = s.camera[0] + t * ray[..., 0], s.camera[1] + t * ray[..., 1], g.uniform(0, 2 * np.pi)
    x, y = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
    there = on_table
    if dice.chance(.7):
        (a, b), (p, q) = g.uniform(-.2, .2, 2), g.uniform(.35, 1.3, 2)
        there = on_table & (np.abs(x - a) < p) & (np.abs(y - b) < q)
    cloth = np.broadcast_to(dice.plastic() if dice.chance(.6) else dice.color((.2, .6), (.3, .9)), (H, W, 3))
    if dice.chance(.6):
        photo, scale, mix = dice.photo(384, 384), g.uniform(150, 900), g.uniform(.15, 1)
        cloth = cloth * (1 - mix) + mix * photo[(y * scale).astype(int) % 384, (x * scale).astype(int) % 384]
    return np.where(there[..., None], color * cloth * 1.15, color), there


def _stickers(dice, s, color, number, depth):
    """Stickers and tape on the arm's surface, following it in 3D. Returns the picture and how many there are."""
    g, m = dice.g, s.model
    if not dice.chance(.3):
        return color, 0
    u, v = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
    P = np.stack([(u - W / 2) / s.focal, -(v - H / 2) / s.focal, -np.ones_like(u)], -1) * depth[..., None]
    P = P @ s.axes.T + s.camera
    body, made = np.where(np.isin(number, s.printed), m.geom_bodyid[np.clip(number, 0, m.ngeom - 1)], -1), 0
    spots = np.argwhere(body[2:-2, 2:-2] >= 0) + 2
    for _ in range(g.integers(1, 6)):
        if not len(spots):
            break
        i, j = spots[g.integers(len(spots))]
        across, down = P[i, j + 1] - P[i, j - 1], P[i + 1, j] - P[i - 1, j]
        n = np.cross(across, down)
        if np.linalg.norm(n) < 1e-9 or max(np.linalg.norm(across), np.linalg.norm(down)) > .01:
            continue                                        # on an edge, where the surface's direction is unclear
        n /= np.linalg.norm(n)
        a = np.cross(n, g.normal(size=3))
        a /= np.linalg.norm(a)
        b, off, same = np.cross(n, a), P - P[i, j], body == body[i, j]
        da, db = off @ a, off @ b
        if dice.chance(.4):                                 # tape all the way around
            here, look = same & (np.abs(da) < g.uniform(.004, .012)), dice.plastic()
        else:
            wa, wb = g.uniform(.008, .03), g.uniform(.006, .016)
            here = same & (np.abs(da) < wa) & (np.abs(db) < wb) & (np.abs(off @ n) < .004)
            look = dice.photo(64, 64)[np.clip((db / wb + 1) * 32, 0, 63).astype(int), np.clip((da / wa + 1) * 32, 0, 63).astype(int)]
        if here.sum() < 12:
            continue
        shade = color.mean(-1) / max(np.median(color[here].mean(-1)), .02)
        color = np.where(here[..., None], look * np.clip(shade, .3, 1.6)[..., None] * g.uniform(.5, 1), color)
        made += 1
    return color, made


def _cover(dice, im, labels):
    """Something in front of the camera, like a hand or a box. The points behind it become hidden."""
    g = dice.g
    if not dice.chance(.12):
        return im, labels
    x, y = labels[g.integers(12), :2] + g.normal(0, 30, 2)
    angle, r = np.sort(g.uniform(0, 2 * np.pi, 9)), g.uniform(15, 65)
    mask = Image.new("L", (W, H))
    ImageDraw.Draw(mask).polygon([(x + r * k * np.cos(a), y + r * k * np.sin(a)) for a, k in zip(angle, g.uniform(.6, 1.3, 9))], fill=255)
    over = np.asarray(mask.filter(ImageFilter.GaussianBlur(1)), np.float32) / 255
    look = dice.photo(W, H) if dice.chance(.5) else np.array([.85, .62, .5]) * g.uniform(.4, 1.1)
    u, v = np.clip(labels[:, :2].astype(int), 0, [W - 1, H - 1]).T
    labels[:, 3] *= over[v, u] < .5
    return im * (1 - over[..., None]) + look * over[..., None], labels


def _camera_faults(dice, im, too_bright, noise=None):
    """`noise` is what makes the grain. A video needs its own for every picture, while the other faults stay."""
    g = dice.g
    if dice.chance(.08):                                                                    # motion blur
        dx, dy = g.normal(0, 5, 2)
        im = np.mean([np.roll(im, (round(dy * t), round(dx * t)), (0, 1)) for t in np.linspace(-.5, .5, 7)], 0)
    picture = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8))
    if dice.chance(.4):
        picture = picture.filter(ImageFilter.GaussianBlur(g.uniform(.3, 1.6)))
    if dice.chance(.2):
        k = g.uniform(.35, .7)
        picture = picture.resize((int(W * k), int(H * k)), Image.BILINEAR).resize((W, H), Image.BILINEAR)
    im = np.asarray(picture, np.float32) / 255
    if too_bright > 1:
        im = np.clip(im * g.uniform(1, 1.25), 0, 1) * [1, g.uniform(.88, 1), g.uniform(.9, 1)]
    else:
        im = im ** g.uniform(.65, 1.5) * g.uniform(.65, 1.35) * (1 + g.normal(0, .07, 3))
    im = im * max(1, .12 / max(im.mean(), .01))                                             # never a black picture
    im = im + (noise or g).normal(0, g.uniform(0, .03), im.shape)
    return (np.clip(im, 0, 1) * 255).astype(np.uint8)


@dataclass
class Picture:
    image: np.ndarray        # (H,W,3) uint8
    labels: np.ndarray       # (12,4) x, y, inside, visible
    arm: str
    arm_mask: np.ndarray     # which pixels show the arm
    real_pose: bool
    stickers: int


def compose(seed: int, split: str) -> Picture:
    dice = Dice(seed, split)
    while True:
        s = stage("so101" if dice.chance(.42) else "so100")
        log, real = dice.log()
        s.pose(log)
        place, at, fovy, roll = dice.camera(s.points)
        if s.points[:10, 2].min() < 0 or place[2] < .03 or np.linalg.norm(place - s.points, axis=1).min() < .09:
            continue
        gloss, too_bright = _paint_arm(dice, s)
        s.look(place, at, fovy, roll)
        xy, away = s.project(s.points)
        if ((away > .02) & (xy > 0).all(1) & (xy < [W, H]).all(1)).sum() < 5:
            continue
        color, number, depth = s.render(_things(dice, s), gloss)
        arm = np.isin(number, s.visual)
        if arm.mean() < .012:
            continue
        labels = s.labels(depth)
        if labels[:, 3].sum() < 3:
            continue
        break
    solid = arm | (number == EXTRA)
    color, edge = _clean_edges(color, solid)
    color, stickers = _stickers(dice, s, color, number, depth)
    color, there = _table(dice, s, color, number == s.table)
    if too_bright > 1:                     # the light sits on the arm; a table as bright would swallow it
        color = color * np.where(solid, too_bright, dice.g.uniform(.4, 1))[..., None]
    behind = (number < 0) | ((number == s.table) & ~there)
    im = np.where(behind[..., None], dice.photo(W, H) * dice.g.uniform(.4, 1.1), np.clip(color, 0, 1))
    im[edge] = uniform_filter(im, (3, 3, 0))[edge]
    im, labels = _cover(dice, im, labels)
    return Picture(_camera_faults(dice, im, too_bright), labels, s.arm.name, arm, real, stickers)


def draw(seed: int, split: str) -> tuple[np.ndarray, np.ndarray]:
    p = compose(seed, split)
    return p.image, p.labels


def _work(split, worker, count):
    home = DRAWN / split / str(worker)
    home.mkdir(parents=True, exist_ok=True)
    labels = np.zeros((count, 12, 4), np.float32)
    for i in range(count):
        seed = worker * 10_000_000 + i
        im, labels[i] = draw(seed, split)
        Image.fromarray(im).save(home / f"{i:05d}.jpg", quality=int(np.random.default_rng(seed).integers(45, 95)))
    np.save(home / "labels.npy", labels)
    return count


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=["train", "check"], required=True)
    a.add_argument("--count", type=int, required=True)
    a.add_argument("--workers", type=int, default=8)
    a = a.parse_args()
    real_poses(), photos(a.split)
    start = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        done = sum(pool.map(_work, [a.split] * a.workers, range(a.workers), [a.count // a.workers] * a.workers))
    print(f"{done} pictures in {time.time() - start:.0f} s")
