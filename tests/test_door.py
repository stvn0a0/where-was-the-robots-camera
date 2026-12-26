import json
from dataclasses import fields

import numpy as np
import pytest

from armcam import door
from armcam.solve import Answer, solve
from test_solve import fake


def assert_same(a: Answer, b: Answer):
    """The same in every field, to the last digit."""
    for f in fields(Answer):
        x, y = getattr(a, f.name), getattr(b, f.name)
        assert type(x) is type(y), f.name
        assert np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y, f.name


def through_text(problem):
    return door.answer(json.loads(json.dumps(door.python(json.loads(json.dumps(problem, allow_nan=False))), allow_nan=False)))


@pytest.mark.parametrize("video", [dict(hidden_share=.3), dict(still=True, only=("shoulder_r", "elbow_r", "wrist_r")), dict(size=(1920, 1080), give=3)])
def test_the_door_changes_nothing(video):
    x = fake(**video)
    assert_same(through_text(door.problem(**x)), solve(**x))


def test_too_little_to_answer_comes_through_too():
    x = fake()
    x["found"].seen[30:] = 0
    a = through_text(door.problem(**x))
    assert a.status == "cannot tell" and a.lens is None and a.width_cm == np.inf


def test_an_unseen_point_may_hold_anything():
    p = door.problem(**fake(hidden_share=.3))
    clean = door.python(p)
    p["xy"][0][0], p["xy"][1][2], p["xy"][2][5], p["sigma"][3][4] = None, [None, 7.], [1e300, -1e300], None
    p["xy"][100][9] = None                         # the moving jaw's tip is never used, seen or not
    assert door.python(p) == clean


def test_a_missing_number_in_the_finders_points_is_noticed():
    x = fake()
    x["found"].xy[4, 2, 1] = np.nan
    with pytest.raises(door.BrokenProblem, match="frame 8, point 2"):
        door.python(door.problem(**x))


# Every way to break a problem, and what the message has to say. The C++ solver is held to the same list.
BROKEN = {
    "no fps": (lambda p: p.pop("fps"), "fps is missing"),
    "fps zero": (lambda p: p.update(fps=0), "fps has to be a number above 0"),
    "fps text": (lambda p: p.update(fps="30"), "fps has to be a number above 0"),
    "size": (lambda p: p.update(size=[640]), "size has to be two numbers above 0"),
    "place": (lambda p: p["xy"][0][0].__setitem__(0, None), "frame 0, point 0: it counts as seen, but its place or sigma isn't a number"),
    "no place": (lambda p: p["xy"][1].__setitem__(3, None), "frame 2, point 3: it counts as seen, but its place or sigma isn't a number"),
    "sigma": (lambda p: p["sigma"][5].__setitem__(1, None), "frame 10, point 1: it counts as seen, but its place or sigma isn't a number"),
    "far away": (lambda p: p["xy"][5].__setitem__(1, [1e200, 10]), "frame 10, point 1: its place is more than a million pixels away"),
    "seen": (lambda p: p["seen"][5].__setitem__(1, None), "frame 10, point 1: seen isn't a number"),
    "eleven points": (lambda p: p["seen"][5].pop(), "frame 10: seen needs 12 entries"),
    "rows": (lambda p: p["xy"].pop(), "xy needs as many rows as frames"),
    "empty log": (lambda p: p["log"].clear(), "the joint log is empty"),
    "log hole": (lambda p: p["log"][7].__setitem__(2, None), "the joint log, row 7: six numbers are needed"),
    "short log row": (lambda p: p["log"][7].pop(), "the joint log, row 7: six numbers are needed"),
    "past the log": (lambda p: p["frames"].__setitem__(3, 10 ** 6), "frame 1000000 is outside the joint log"),
    "half a frame": (lambda p: p["frames"].__setitem__(3, 1.5), "frames has to hold whole numbers"),
    "convention": (lambda p: p.update(convention="guess"), "so100 has no zero convention called 'guess'"),
    "rule": (lambda p: p["rules"]["refuse"].pop("camera_cm"), "rules.refuse.camera_cm is missing"),
    "widening": (lambda p: p["rules"]["ranges"].pop("widen"), "rules.ranges.widen is missing"),
    "no widening left": (lambda p: p["rules"]["ranges"].update(widen=0), "rules.ranges.widen has to be a number above 0"),
    "widening below zero": (lambda p: p["rules"]["ranges"].update(widen=-1.4), "rules.ranges.widen has to be a number above 0"),
    "nothing alike": (lambda p: p["rules"]["ranges"].update(alike_deg=0), "rules.ranges.alike_deg has to be a number above 0"),
    "less than nothing alike": (lambda p: p["rules"]["ranges"].update(alike_deg=-25), "rules.ranges.alike_deg has to be a number above 0"),
    "rules": (lambda p: p.update(rules=None), "rules.refuse.camera_cm is missing"),
    "arm": (lambda p: p["arm"]["joints"].pop(), "the arm's description is incomplete"),
    "arm point": (lambda p: p["arm"]["points"][3].pop("link"), "the arm's description is incomplete"),
}


@pytest.mark.parametrize("name", BROKEN)
def test_a_broken_problem_says_what_is_broken(name):
    break_it, says = BROKEN[name]
    p = door.problem(**fake())
    break_it(p)
    with pytest.raises(door.BrokenProblem, match=says.replace(".", r"\.")):
        door.python(p)


def test_a_problem_that_is_no_problem():
    for nothing in ([], None, 3):
        with pytest.raises(door.BrokenProblem, match="a problem has to be"):
            door.python(nothing)


def test_no_frames_at_all_is_refused_not_a_crash():
    p = door.problem(**fake())
    for key in ("frames", "xy", "sigma", "seen"):
        p[key].clear()
    a = door.python(p)
    assert a["status"] == "cannot tell" and "0 frames show" in a["reason"]
