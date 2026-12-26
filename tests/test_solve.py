import json
import tomllib
import tracemalloc
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from armcam.arm import load_arm, points, sagged
from armcam.camera import Lens, project
from armcam.finder import Found
from armcam.models import ROOT
from armcam.solve import BELIEF, _answer, _prepare, drawn_points, inside, load_rules, other_camera, solve

ARM = load_arm("so100")
TRUE_CAMERA = np.array([0.40, -0.52, 0.31])
TRUE_ZEROS = [0, 6, -8, 5, 3]
FPS = 30


def look_at(camera, at):
    """World-to-camera rotation (x right, y down, z forward) for a camera aimed at a point."""
    z = (at - camera) / np.linalg.norm(at - camera)
    x = np.cross(z, [0, 0, 1.])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def real_log():
    """The green arm's, from the page."""
    return np.array(json.loads((ROOT / "site" / "solve" / "dice2.json").read_text(encoding="utf-8"))["problem"]["log"], float)


def fake(extra_delay_ms=0, swap_share=0, hidden_share=0, random_share=0, swap_base=0, give=0, same_mistake_px=0, still=False, seed=0,
         only=None, hide=(), break_point=None, size=(640, 480), focal=520):
    """What the finder would report for a known camera, on a real joint log."""
    g, log = np.random.default_rng(seed), real_log()
    if still:
        log = log.mean(0) + .1 * (log - log.mean(0))
    frames = np.arange(0, len(log), 2)
    at = np.clip(frames - (45 + extra_delay_ms) / 1000 * FPS, 0, len(log) - 1)
    there = np.column_stack([np.interp(at, np.arange(len(log)), c) for c in log.T])
    R = look_at(TRUE_CAMERA, np.array([0, -.15, .12]))
    lens = Lens(focal * size[0] / 640, 0, size)
    xy = project(points(ARM, sagged(ARM, there, give), TRUE_ZEROS), lens, R, -R @ TRUE_CAMERA)
    unit, n = size[0] / 640, len(frames)
    sigma = same_mistake_px or 1.5
    if same_mistake_px:                       # a mistake that changes smoothly with the pose, so it repeats
        far = ((there[:, None, :5] - there[None, :, :5]) ** 2).sum(-1)
        root = np.linalg.cholesky(np.exp(-far / (2 * 20 ** 2)) + 1e-6 * np.eye(n))
        xy = xy + unit * same_mistake_px * np.einsum("nm,mpc->npc", root, g.normal(size=(n, 12, 2)))
        xy = xy + unit * g.normal(0, .5, xy.shape)
    else:
        xy = xy + unit * g.normal(0, sigma, xy.shape)
    seen = np.full((n, 12), .9)
    for j in range(3):
        flip = g.random(n) < swap_share
        xy[flip, 2 * j], xy[flip, 2 * j + 1] = xy[flip, 2 * j + 1].copy(), xy[flip, 2 * j].copy()
    first = slice(0, int(n * swap_base))              # seen on a real recording: swapped in nearly every frame
    xy[first, 10], xy[first, 11] = xy[first, 11].copy(), xy[first, 10].copy()
    wrong = g.random((n, 12)) < random_share
    xy[wrong] = g.uniform(0, size, (wrong.sum(), 2))
    seen[:int(n * hidden_share)] = .02
    xy[:int(n * hidden_share)] = g.uniform(0, size, (int(n * hidden_share), 12, 2))
    names = np.array(ARM.point_names)
    seen[:, np.isin(names, hide)] = .02
    if only:
        seen[:, ~np.isin(names, only)] = .02
    if break_point:
        xy[:, names == break_point] += 200
    # The made-up mistakes follow the solver's own idea of them, so its ranges must fit without any widening.
    # What the real network needs is measured by eval/tune_ranges.py.
    rules = load_rules() | {"ranges": {"alike_deg": 20, "widen": 1.}}
    return dict(found=Found(frames, xy, np.full((n, 12), sigma * unit), seen), clip_log=log, fps=FPS, size=size, arm=ARM, rules=rules)


def miss_cm(a):
    return np.linalg.norm(a.camera_arm - TRUE_CAMERA) * 100


def test_a_point_straight_ahead_lands_in_the_middle():
    lens = Lens(500, 0, (640, 480))
    assert np.allclose(project(np.array([0, 0, 2.]), lens, np.eye(3), np.zeros(3)), [320, 240])
    assert np.allclose(project(np.array([.2, -.1, 1.]), lens, np.eye(3), np.zeros(3)), [420, 190])


def test_distortion_pulls_the_corners_in():
    at = lambda k1: project(np.array([.5, 0, 1.]), Lens(500, k1, (640, 480)), np.eye(3), np.zeros(3))[0]
    assert at(-.2) == pytest.approx(320 + 500 * .5 * (1 - .2 * .25)) and at(-.2) < at(0)


def test_finds_a_known_camera():
    a = solve(**fake())
    assert a.status == "answer", a.reason
    assert abs(a.focal_px / 520 - 1) < .03 and miss_cm(a) < 1.5
    assert np.abs(a.zeros_deg[1:3] - [6, -8]).max() < 1 and abs(a.delay_ms - 45) < 8
    assert a.typical_miss_px == pytest.approx(1.5 * 1.18, rel=.15)       # median length of a 1.5 px error in two directions
    lo, hi = a.ranges["focal_px"]
    assert lo < 520 < hi and hi - lo < 60


def test_an_added_delay_moves_only_the_delay():
    a, b = solve(**fake()), solve(**fake(extra_delay_ms=100))
    assert abs(b.delay_ms - a.delay_ms - 100) < 8 and np.linalg.norm(a.camera_arm - b.camera_arm) < .01


def test_swapped_faces_are_untangled():
    assert miss_cm(solve(**fake(swap_share=.3))) < 2


def test_arm_out_of_view_for_a_third_of_the_video():
    assert miss_cm(solve(**fake(hidden_share=.33))) < 2


def test_swapped_base_corners_do_not_turn_the_base():
    for share in (.6, 1):
        a = solve(**fake(swap_base=share))
        assert miss_cm(a) < 1.5 and abs(a.zeros_deg[0]) < 2


def test_an_arm_that_gives_under_its_own_weight():     # one real arm's shoulder shifts by 5 degrees when it folds back
    f = fake(give=7)
    a = solve(**f)
    drawn = drawn_points(a, ARM, f["clip_log"], FPS, f["found"].frames)
    miss = np.linalg.norm(drawn - f["found"].xy, axis=-1)[:, :9]
    resting = f["clip_log"][f["found"].frames, 1] > 150
    assert miss_cm(a) < 1.5 and abs(a.give - 7) < 1.5
    assert np.median(miss[resting]) < 2.2 and np.median(miss[~resting]) < 2.2


def test_a_wide_video_gives_the_same_camera():
    a = solve(**fake(size=(1920, 1080)))
    assert miss_cm(a) < 1.5 and abs(a.focal_px / 1560 - 1) < .03 and a.typical_miss_px < 2.2


def test_points_from_something_else_are_refused():
    a = solve(**fake(random_share=.6))
    assert a.status == "cannot tell" and "match" in a.reason


def _honest(job):
    still, seed = job
    a = solve(**fake(same_mistake_px=2, still=still, seed=seed))
    return still, a.status, bool(a.status == "cannot tell" or inside(a, TRUE_CAMERA)), a.width_cm, miss_cm(a)


def test_ranges_are_honest_when_mistakes_repeat():   # the finder makes the same 2 px mistake in similar poses
    with ProcessPoolExecutor(8) as pool:
        runs = list(pool.map(_honest, [(s, n) for s in (False, True) for n in range(40)]))
    for still in (False, True):
        mine = [r for r in runs if r[0] == still]
        print(f"still {still}: right or refused {np.mean([r[2] for r in mine]):.0%}, answered {np.mean([r[1] == 'answer' for r in mine]):.0%}, "
              f"typical width {np.median([r[3] for r in mine]):.1f} cm, typical miss {np.median([r[4] for r in mine]):.1f} cm")
        assert np.mean([r[2] for r in mine]) >= .85
    assert np.mean([r[1] == "answer" for r in runs if not r[0]]) >= .5     # refusing everything would be cheating


@pytest.mark.parametrize("video", [{}, dict(still=True, only=("shoulder_r", "elbow_r", "wrist_r"))], ids=["an answer", "a refusal"])
def test_comparing_the_poses_in_parts_changes_no_number(video, monkeypatch):
    f, answers = fake(**video), []
    for rows in (10_000, 64, 7):                               # the first is the whole table in one piece
        monkeypatch.setattr("armcam.solve.AT_ONCE", rows)
        answers.append(solve(**f))
    whole = answers[0]
    for a in answers[1:]:
        assert (a.status, a.reason) == (whole.status, whole.reason)
        assert a.width_cm == pytest.approx(whole.width_cm, rel=1e-6) and np.allclose(a.camera_arm, whole.camera_arm, rtol=0, atol=1e-8)
        assert np.allclose(np.array(list(a.ranges.values())), np.array(list(whole.ranges.values())), rtol=1e-6)


def test_a_long_recording_fits_in_memory():
    f, frames = fake(), np.arange(3000)
    row = np.abs((frames + 278) % 556 - 278)                    # the same movement, back and forth
    found = Found(frames, *(getattr(f["found"], k)[row // 2] for k in ("xy", "sigma", "seen")))
    R, v = look_at(TRUE_CAMERA, np.array([0, -.15, .12])), BELIEF[:, 0].copy()
    v[0], v[5:8], v[8:13], v[13] = np.log(520), -R @ TRUE_CAMERA, TRUE_ZEROS, .045
    tracemalloc.start()
    d, _ = _prepare(found, f["clip_log"][row], FPS, f["size"], ARM, f["rules"], "lerobot-old")
    a = _answer(d, v, R, f["rules"])
    most = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    print(f"{most:.0f} MB")
    assert len(d.frames) == 3000 and a.status == "answer" and most < 150          # every pose against every other at once took 720 MB


def test_still_arm_with_three_points_is_refused():
    a = solve(**fake(still=True, only=("shoulder_r", "elbow_r", "wrist_r")))
    assert a.status == "cannot tell" and "moves" in a.reason


def test_too_few_frames_are_refused():
    f = fake()
    f["found"].seen[30:] = 0
    a = solve(**f)
    assert a.status == "cannot tell" and "visible" in a.reason


def test_nothing_found_at_all_is_refused():
    f = fake()
    f["found"].seen[:] = 0
    assert solve(**f).status == "cannot tell"


def test_hidden_base_means_no_base_answer():
    a = solve(**fake(hide=("base_l", "base_r")))
    assert a.camera_base is None and a.camera_arm is not None
    b = solve(**fake())
    assert np.linalg.norm(b.camera_base - TRUE_CAMERA) < .03


def test_a_base_zero_error_turns_one_camera_answer_and_not_the_other():
    # the arm was logged with its base 20 degrees off: relative to the logged zero the camera has turned by that much
    f = fake()
    f["clip_log"] = f["clip_log"] + [4, 0, 0, 0, 0, 0]
    a, b = solve(**f), solve(**fake())
    assert abs(a.zeros_deg[0] - b.zeros_deg[0] - 4) < .7
    assert np.linalg.norm(a.camera_base - b.camera_base) < .01
    turned = np.linalg.norm(a.camera_arm - b.camera_arm)
    assert abs(turned - np.radians(4) * np.linalg.norm(TRUE_CAMERA[:2] - [0, -.0452])) < .01


def test_moving_jaw_tip_is_never_used():        # its log isn't an angle that can be trusted
    assert np.allclose(solve(**fake()).t, solve(**fake(break_point="moving_tip")).t)


def test_drawn_points_land_on_the_found_ones():
    f = fake()
    a = solve(**f)
    drawn = drawn_points(a, ARM, f["clip_log"], FPS, f["found"].frames)
    off = np.linalg.norm(drawn - f["found"].xy, axis=-1)[:, :9]
    assert drawn.shape == (len(f["found"].frames), 12, 2) and np.median(off) < 2


def test_rules_come_from_the_file():
    rules = tomllib.loads((ROOT / "eval" / "rules.toml").read_text(encoding="utf-8"))
    assert load_rules() == rules
    f = fake()
    f["rules"] = {**rules, "refuse": {**rules["refuse"], "camera_cm": .01, "camera_share": 0}}
    assert solve(**f).status == "cannot tell"


def test_the_rules_can_widen_every_range():
    x = fake()
    a = solve(**{**x, "rules": {**x["rules"], "ranges": {**x["rules"]["ranges"], "widen": 1.}}})
    b = solve(**{**x, "rules": {**x["rules"], "ranges": {**x["rules"]["ranges"], "widen": 1.5}}})
    assert np.array_equal(a.camera_arm, b.camera_arm) and b.width_cm == pytest.approx(1.5 * a.width_cm)
    for name in a.ranges:
        if name != "focal_px":                            # a factor, not a plus and minus
            assert np.ptp(b.ranges[name]) == pytest.approx(1.5 * np.ptp(a.ranges[name])), name


def test_a_camera_with_the_wrong_lens_fits_one_moment():
    x = fake()
    a = solve(**x)
    b = other_camera(a, **x, frames=[100], focal_px=a.focal_px * 1.4)
    assert b.focal_px == pytest.approx(a.focal_px * 1.4) and np.allclose(b.zeros_deg, a.zeros_deg)
    assert np.linalg.norm(b.camera_arm - a.camera_arm) > .1
    f = x["found"]
    miss = [np.median(np.linalg.norm(drawn_points(c, ARM, x["clip_log"], FPS, f.frames) - f.xy, axis=-1)[:, :9], axis=1) for c in (a, b)]
    assert miss[1][50] < 5                                        # row 50 is frame 100
    assert np.median(miss[1]) > 1.5 * np.median(miss[0])
