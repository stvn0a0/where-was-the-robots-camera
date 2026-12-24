from types import SimpleNamespace

import json

import numpy as np
import pytest

from armcam.arm import facing
from armcam.camera import Lens
from armcam import gate
from armcam.gate import ClipScore, own_difference, score, sort_marks, taken, verdict
from armcam.solve import Answer, drawn_points
from test_solve import ARM, TRUE_CAMERA, look_at, real_log

LOG = real_log()
FRAMES = np.linspace(5, len(LOG) - 5, 14).astype(int)


def clip(size=(640, 480)):
    return SimpleNamespace(tag="made-up", log=LOG, fps=30, size=size)


def known(size=(640, 480), status="answer"):
    R = look_at(TRUE_CAMERA, np.array([0, -.15, .12]))
    lens = Lens(520 * size[0] / 640, -.02, size)
    return Answer(status, "", lens, lens.focal_px, R, -R @ TRUE_CAMERA, zeros_deg=np.array([1, 6, -8, 5, 3.]), delay_ms=100.)


def marks(answer, size=(640, 480), off=0., far_face=False, kind="clear"):
    """What a perfect marker would click, moved by some pixels."""
    late = LOG[np.clip(FRAMES - 3, 0, None)]              # 100 ms at 30 frames a second
    side = facing(ARM, late, TRUE_CAMERA, answer.zeros_deg)
    assert 0 < side.mean() < 1                            # both kinds of face have to turn up, or the test proves nothing
    uv = drawn_points(answer, ARM, LOG, 30, FRAMES)
    return [dict(frame=int(f), joint=joint, x=uv[n, 2 * j + (side[n, j] ^ far_face), 0] + off, kind=kind,
                 y=uv[n, 2 * j + (side[n, j] ^ far_face), 1])
            for n, f in enumerate(FRAMES) for j, joint in enumerate(["shoulder", "elbow", "wrist"])]


def scored(px, clear=42, status="answer"):
    return ClipScore(px, clear, status)


def test_mark_is_compared_with_the_face_toward_the_solved_camera():
    assert score(known(), marks(known()), clip()).typical_px < .1
    assert score(known(), marks(known(), far_face=True), clip()).typical_px > 5


def test_only_clear_marks_count():
    good, bad = marks(known()), marks(known(), off=50)
    mixed = [g if n % 3 else dict(b, kind="estimate") for n, (g, b) in enumerate(zip(good, bad))]
    mixed += [dict(frame=5, joint="elbow", x=None, y=None, kind="cant_see")]
    s = score(known(), mixed, clip())
    assert s.typical_px < .1 and s.clear == 28


def test_misses_are_told_at_640_wide():
    big = (1920, 1080)
    assert abs(score(known(big), marks(known(big), big, off=6), clip(big)).typical_px - 2) < .01


def test_refused_counts_as_a_miss():
    assert verdict([scored(2)] * 4 + [scored(1, status="cannot tell")] * 5) == "fail"
    assert score(Answer("cannot tell", "too little of the arm is visible"), marks(known()), clip()).typical_px == np.inf


def test_five_good_ones_are_needed_even_if_fewer_can_be_scored():
    assert verdict([scored(2)] * 4 + [scored(1, clear=19)] * 5) == "fail"
    assert verdict([scored(2.9)] * 5 + [scored(9)] * 4) == "pass"


def test_repeats_measure_the_marker_and_never_count_twice():
    key = {"a": dict(clip="x", frame=3), "b": dict(clip="y", frame=3), "c": dict(clip="x", frame=3)}
    raw = [dict(id=i, joint="elbow", x=x, y=10., kind="clear") for i, x in (("a", 10.), ("b", 50.), ("c", 12.))]
    by_clip, pairs = sort_marks(raw, key)
    assert [m["x"] for m in by_clip["x"]] == [10.] and len(by_clip["y"]) == 1
    assert own_difference(pairs) == 2


def test_the_final_ten_are_the_first_with_enough_clear_marks():
    order = [f"r{n:02}" for n in range(1, 14)]
    few, enough = [dict(kind="clear")] * 19 + [dict(kind="estimate")] * 9, [dict(kind="clear")] * 20
    by_clip = {t: few if t in ("r02", "r07") else enough for t in order}
    assert taken(order, by_clip) == [t for t in order if t not in ("r02", "r07")][:10]
    with pytest.raises(SystemExit, match="only 9 .* pick more"):
        taken(order, {t: enough for t in order[:9]})


def test_the_final_score_is_written_once(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "changed_since_the_freeze", lambda: "")
    gate.allowed("final", tmp_path)                                        # nothing there yet: go ahead
    (tmp_path / "final.json").write_text(json.dumps({"verdict": "fail"}))
    with pytest.raises(SystemExit, match="already scored: fail"):
        gate.allowed("final", tmp_path)
    gate.allowed("practice", tmp_path)


def test_the_final_score_needs_the_frozen_tool(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "changed_since_the_freeze", lambda: "src/armcam/solve.py")
    with pytest.raises(SystemExit, match="solve.py"):
        gate.allowed("final", tmp_path)


def test_a_crash_of_the_solver_counts_as_a_miss_and_not_against_the_other_nine(monkeypatch):
    def breaks(*_):
        raise np.linalg.LinAlgError("Singular matrix")
    monkeypatch.setattr(gate, "solve", breaks)
    a = gate.answered(None, clip())
    assert a.status == "cannot tell" and "crashed" in a.reason and "Singular matrix" in a.reason
    s = score(a, marks(known()), clip())
    assert s.typical_px == np.inf and verdict([s] * 6 + [scored(1)] * 4) == "fail"
