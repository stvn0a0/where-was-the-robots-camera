"""The step before the only scoring run: are the marks complete, and is it clear which file holds them?"""
import json

import pytest

from eval import final

JOINTS = ("shoulder", "elbow", "wrist")


def page(count=13):
    """A key like the page's: 14 pictures each, and one of the first ten's shown twice."""
    key = {f"{t}-{f}": {"clip": f"r{t:02}", "frame": f} for t in range(1, count + 1) for f in range(14)}
    return key | {f"{t}-again": {"clip": f"r{t:02}", "frame": 0} for t in range(1, 11)}, [f"r{t:02}" for t in range(1, count + 1)]


def marks(key, unclear=(), leave_out=()):
    return [dict(id=i, joint=j, x=1., y=1., kind="cant_see" if at["clip"] in unclear else "clear")
            for i, at in key.items() for j in JOINTS if at["clip"] not in leave_out]


def test_ten_finished_recordings_are_ready_and_the_spares_may_stay_unmarked():
    key, order = page()
    assert final.ready(marks(key, leave_out=("r11", "r12", "r13")), key, order) == order[:10]


def test_an_export_from_halfway_is_refused():
    key, order = page()
    half = [m for m in marks(key) if not (key[m["id"]]["clip"] == "r04" and key[m["id"]]["frame"] == 7 and m["joint"] == "wrist")]
    with pytest.raises(SystemExit, match="r04.*1 "):
        final.ready(half, key, order)


def test_a_spare_has_to_be_finished_once_its_needed():
    key, order = page()
    with pytest.raises(SystemExit, match="r11"):
        final.ready(marks(key, unclear=("r02",), leave_out=("r11", "r12", "r13")), key, order)
    assert final.ready(marks(key, unclear=("r02",), leave_out=("r12", "r13")), key, order) == ["r01", *order[2:11]]


def test_too_few_clear_recordings_are_told_before_the_run():
    key, order = page()
    with pytest.raises(SystemExit, match="only 9"):
        final.ready(marks(key, unclear=order[:4]), key, order)


def test_marks_from_another_page_are_refused():
    key, order = page()
    with pytest.raises(SystemExit, match="another"):
        final.ready([*marks(key), dict(id="zzz", joint="wrist", x=1., y=1., kind="clear")], key, order)


def test_two_different_exports_are_never_guessed_between(tmp_path):
    with pytest.raises(SystemExit, match="no finished"):
        final.the_file(tmp_path)
    (tmp_path / "marks-final-unfinished.json").write_text("[1]")
    with pytest.raises(SystemExit, match="no finished"):
        final.the_file(tmp_path)
    (tmp_path / "marks-final.json").write_text(json.dumps([1, 2]))
    assert final.the_file(tmp_path).name == "marks-final.json"
    (tmp_path / "marks-final (1).json").write_text(json.dumps([1, 2]))         # the same export saved twice
    assert final.the_file(tmp_path).name == "marks-final.json"
    (tmp_path / "marks-final (1).json").write_text(json.dumps([1, 2, 3]))
    with pytest.raises(SystemExit, match="which"):
        final.the_file(tmp_path)
