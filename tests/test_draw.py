from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import mujoco
import numpy as np

from armcam import draw as d
from armcam.arm import load_arm
from helpers import POINTS

NAMES = load_arm("so100").point_names


def ball_centers(stage):
    """Where MuJoCo itself draws a small ball put on each of the 12 points: one picture per ball."""
    hidden = mujoco.MjvOption()
    hidden.geomgroup[:] = 0
    out = []
    stage.exact.enable_segmentation_rendering()
    for body, offset in POINTS[stage.arm.name]:
        b = stage.data.body(body)
        stage.exact.update_scene(stage.data, "cam", hidden)
        g = stage.exact.scene.geoms[0]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .003), b.xpos + b.xmat.reshape(3, 3) @ offset,
                            np.eye(3).ravel(), np.ones(4, np.float32))
        g.segid = g.objid = g.objtype = 0
        stage.exact.scene.ngeom = 1
        y, x = np.nonzero(stage.exact.render()[..., 0] == 0)
        touches_edge = len(x) and (min(x.min(), y.min()) == 0 or x.max() == d.W - 1 or y.max() == d.H - 1)
        out.append((x.mean() + .5, y.mean() + .5) if len(x) and not touches_edge else (np.nan, np.nan))
    stage.exact.disable_segmentation_rendering()
    return np.array(out)


def test_labels_sit_on_the_drawn_points():
    misses, seen = [], 0
    for seed in range(20):
        p = d.compose(seed, "train")
        c = ball_centers(d.stage(p.arm))
        inside = ~np.isnan(c[:, 0])
        assert p.labels[inside, 2].all()
        misses.append(np.abs(p.labels[inside, :2] - c[inside]).max())
        seen += inside.sum()
    assert max(misses) < 0.5 and seen > 120


def test_same_seed_same_picture():
    a, la = d.draw(3, "train")
    d.draw(4, "train")
    b, lb = d.draw(3, "train")
    assert (a == b).all() and (la == lb).all()
    assert a.shape == (384, 512, 3) and a.dtype == np.uint8 and la.shape == (12, 4) and la.dtype == np.float32


def test_hidden_points_are_marked_hidden():
    for name, left in (("so100", [1, 0, .15]), ("so101", [0, 1, .15])):     # straight from the arm's left
        s = d.stage(name)
        s.pose([0, 110, 100, 20, 90, 20])
        s.look(left, [0, 0, .15] if name == "so100" else [.1, 0, .15], fovy=35)
        seen = dict(zip(NAMES, s.labels()[:, 3]))
        assert seen["shoulder_l"] and seen["elbow_l"] and seen["wrist_l"], name
        assert not (seen["shoulder_r"] or seen["elbow_r"] or seen["wrist_r"]), name


def test_splits_share_no_photo():
    train, check = set(d.photos("train")), set(d.photos("check"))
    assert len(train) > 4000 and len(check) > 400 and not train & check


def facts(seed):
    p = d.compose(seed, "train")
    arm = p.image[p.arm_mask].astype(float) / 255
    return dict(so101=p.arm == "so101", real_log_pose=p.real_pose, stickers=p.stickers > 0,
                cut_by_edge=p.labels[:, 2].min() == 0,
                very_dark_arm=np.median(arm.mean(-1)) < .12, blown_out=(arm.min(-1) > .9).mean() > .25,
                black=p.image.mean() < 12)


def test_variety(photos):                             # over 400 pictures, measured on the pictures where possible
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(facts, range(1000, 1400), chunksize=20))
    s = SimpleNamespace(**{k: np.mean([r[k] for r in rows]) for k in rows[0]})
    print(s)
    assert s.so101 > .3 and s.very_dark_arm > .15 and s.blown_out > .1
    assert s.stickers > .15 and s.cut_by_edge > .25 and s.real_log_pose > .4
    assert s.black == 0
