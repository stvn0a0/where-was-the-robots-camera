import functools

import numpy as np

from armcam import draw
from armcam.arm import link_poses, load_arm, model_angles, points
from armcam.camera import Lens, project
from armcam.finder import Found
from armcam.outline import drawn_lines, outline, sharpen
from armcam.solve import Answer, load_rules, log_at, solve
from drawn_clip import DELAY_MS, FPS, TRUE_ZEROS, drawn_clip

ARM = load_arm("so100")
clip_of = functools.cache(drawn_clip)


def found_with_a_mistake(clip, px=9):
    """Good points, except that the elbow is always found too far left and the base too far right: what a network does
    when it repeats a mistake."""
    s = draw.stage("so100")
    s.look(clip.camera, clip.aim, clip.fovy)
    n, g = len(clip.log), np.random.default_rng(0)
    there, _ = log_at(clip.log, np.arange(n) - DELAY_MS / 1000 * FPS)
    X = points(ARM, there, TRUE_ZEROS)
    xy = np.array([s.project(x)[0] for x in X]) + g.normal(0, .8, (n, 12, 2))
    xy[:, 2:4, 0] -= px
    xy[:, 10:, 0] += px
    return Found(np.arange(n), xy, np.full((n, 12), 1.2), np.full((n, 12), .9))


def test_the_outline_is_where_the_arm_ends():
    s = draw.stage("so100")
    log = np.array([10, 60, 70, 40, 30, 20.])
    s.pose(log)
    s.look([.5, -.55, .35], [0, -.12, .12], 50)
    _, number, _ = s.render()
    mask = np.isin(number, s.visual)
    R = s.axes.T * [[1], [-1], [-1]]
    q = model_angles(ARM, log[None])[0]
    link, offset, away = outline(ARM, q, s.focal * 640 / draw.W, R, -R @ s.camera)
    L, P = link_poses(ARM, q[None])
    uv = s.project(P[0, link] + np.einsum("mij,mj->mi", L[0, link], offset))[0]
    look = lambda at: mask[tuple(np.clip(at.astype(int), 0, [draw.W - 1, draw.H - 1]).T[::-1])]
    assert len(uv) > 60 and link.max() < 6
    assert look(uv - 2 * away).mean() > .9 and look(uv + 2 * away).mean() < .1


def test_the_drawn_lines_run_along_the_outline():
    from test_solve import TRUE_CAMERA, look_at, real_log
    R, log = look_at(TRUE_CAMERA, np.array([0, -.15, .12])), real_log()
    a = Answer("answer", "", Lens(1040, -.15, (1280, 960)), 1040, R, -R @ TRUE_CAMERA, zeros_deg=np.array([0, 6, -8, 5, 3.]), delay_ms=0.)
    lines, = drawn_lines(a, ARM, log, 30, [100])
    q = model_angles(ARM, log[100:101], a.zeros_deg)[0]
    link, offset, _ = outline(ARM, q, 520, R, a.t)
    L, P = link_poses(ARM, q[None])
    uv = project(P[0, link] + np.einsum("mij,mj->mi", L[0, link], offset), a.lens, a.R, a.t)       # in the video's own pixels
    size = lambda x: abs(np.sum(x[:, 0] * np.roll(x[:, 1], 1) - x[:, 1] * np.roll(x[:, 0], 1))) / 2
    slivers = [line for f in drawn_lines(a, ARM, log, 30, range(0, len(log), 7)) for line in f if size(line) < 4 * 120]
    assert not slivers                                            # pieces of a part that's nearly hidden behind another
    off = np.linalg.norm(uv[:, None] - np.concatenate(lines)[None], axis=-1).min(1)
    assert np.median(off) < 2 and np.quantile(off, .9) < 4


def test_a_wrong_camera_gets_pulled_back():
    for seed in (2, 4, 5):
        clip = clip_of(seed)
        found = found_with_a_mistake(clip)
        before = solve(found, clip.log, clip.fps, clip.size, ARM, load_rules())
        after = sharpen(before, found, clip, ARM, load_rules())
        off = [np.linalg.norm(a.camera_arm - clip.camera) * 100 for a in (before, after)]
        print(f"video {seed}: camera off by {off[0]:.1f} cm, then {off[1]:.1f} cm")
        assert off[1] < .6 * off[0]


def test_nothing_to_line_up_with_changes_nothing():
    clip = clip_of(2)
    found = found_with_a_mistake(clip, 0)
    before = solve(found, clip.log, clip.fps, clip.size, ARM, load_rules())
    blank = type(clip)(**vars(clip))
    blank.walk = lambda i: ((int(k), np.full((clip.size[1], clip.size[0], 3), 128, np.uint8)) for k in i)
    after = sharpen(before, found, blank, ARM, load_rules())
    assert np.linalg.norm(after.camera_arm - before.camera_arm) < .001 and after.status == before.status


def test_no_camera_stays_no_camera():
    none = Answer("cannot tell", "too little of the arm is visible")
    assert sharpen(none, None, None, ARM, load_rules()) is none
