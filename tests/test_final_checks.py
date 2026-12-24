"""The three checks of the final test that need no marks, on a made-up recording with a known camera."""
from types import SimpleNamespace

import numpy as np

from armcam import gate
from armcam.solve import load_rules, solve
from eval.final_checks import added, joints_agree, later, places_agree, some_of
from test_solve import ARM, fake


def points_only(monkeypatch):
    """The made-up recording has no pictures, so nothing can be lined up with an outline."""
    monkeypatch.setattr(gate, "sharpen", lambda a, *_: a)


def recording():
    p = fake()
    return p["found"], SimpleNamespace(tag="made-up", log=p["clip_log"], fps=p["fps"], size=p["size"], walk=lambda some: ((int(i), int(i)) for i in some))


def test_two_halves_find_the_same_camera_and_a_moved_one_is_noticed(monkeypatch):
    points_only(monkeypatch)
    found, clip = recording()
    n = len(found.frames) // 2
    a, b = (gate.answered(some_of(found, s), clip) for s in (slice(0, n), slice(n, None)))
    assert places_agree(a, b)["agree"]
    b.camera_arm = b.camera_arm + [.2, 0, 0]
    assert not places_agree(a, b)["agree"] and places_agree(a, b)["apart_cm"] > 15


def test_an_added_delay_shows_up_as_delay_only(monkeypatch):
    points_only(monkeypatch)
    found, clip = recording()
    a, b = gate.answered(found, clip), gate.answered(*later(found, clip, 3))
    assert abs(b.delay_ms - a.delay_ms - 100) < 5
    assert np.linalg.norm(a.camera_arm - b.camera_arm) < .002


def test_later_shows_the_old_picture_at_the_new_time():
    found, clip = recording()
    moved, slow = later(found, clip, 3)
    assert moved.frames[0] == found.frames[0] + 3 and moved.frames[-1] < len(clip.log) == len(slow.log)
    assert list(slow.walk([5, 9])) == [(5, 2), (9, 6)]


def test_joint_errors_agree_when_their_ranges_say_so():
    p = fake()
    a, b = solve(**p), solve(**fake(seed=1))
    assert all(x["agree"] for x in joints_agree(a, b).values())
    b.zeros_deg = b.zeros_deg + [0, 9, 0, 0, 0]
    assert [name for name, x in joints_agree(a, b).items() if not x["agree"]] == ["lift"]


def test_two_refusals_dont_agree_on_anything(monkeypatch):
    points_only(monkeypatch)
    found, clip = recording()
    a = gate.answered(found, clip)
    a.status, a.reason = "cannot tell", "the arm barely moves"
    assert places_agree(a, a)["agree"] is None and places_agree(a, a)["apart_cm"] == 0


def test_the_added_delay_is_told_in_whole_frames():
    assert added(30) == (3, 100) and added(25) == (2, 80) and added(15) == (2, 133)
