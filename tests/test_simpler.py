"""The leave-one-out comparison is only worth something if the part left out really stays fixed, and the solver is whole again afterwards."""
from types import SimpleNamespace

import numpy as np

from armcam import solve as solver
from armcam.camera import Lens
from armcam.solve import Answer
from eval.simpler import LENS, VERSIONS, on_marks, solve_without
from test_gate import marks
from test_solve import FPS, TRUE_CAMERA, TRUE_ZEROS, fake, look_at, miss_cm, real_log


def test_a_guessed_lens_stays_as_guessed_and_the_solver_is_whole_again():
    before, problem = solver.BELIEF.copy(), fake()
    a = solve_without(LENS, **problem)
    assert abs(a.focal_px - 554.3) < .5 and abs(a.lens.k1) < 1e-3
    np.testing.assert_array_equal(solver.BELIEF, before)
    assert miss_cm(a) > 2 > miss_cm(solve_without({}, **problem))       # the true lens has 520 px


def test_no_delay_and_no_joint_errors_mean_none():
    a = solve_without(VERSIONS["all three left out"], **fake())
    assert abs(a.delay_ms) < 1 and np.abs(a.zeros_deg).max() < .05 and abs(a.give) < .05
    assert np.abs(TRUE_ZEROS).max() == 8


def test_on_marks_every_version_is_scored_the_same_way_and_the_whole_solver_wins():
    R = look_at(TRUE_CAMERA, np.array([0, -.15, .12]))
    truth = Answer("answer", "", Lens(520, 0, (640, 480)), 520, R, -R @ TRUE_CAMERA, zeros_deg=TRUE_ZEROS, delay_ms=45.)
    clip = SimpleNamespace(tag="made-up", log=real_log(), fps=FPS, size=(640, 480))
    scores = on_marks(fake()["found"], clip, marks(truth))
    assert list(scores) == list(VERSIONS) and {s["clear"] for s in scores.values()} == {42}
    px = {name: s["typical_px"] for name, s in scores.items()}
    assert px["the whole solver"] < 1 and px["all three left out"] > px["the log's angles as they are"] / 2 > 1
    assert px["the whole solver"] == min(px.values())
