"""Somebody's own recording: a LeRobot folder on the disk, one command."""
import importlib.util
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from armcam.arm import load_arm, points
from armcam.camera import Lens, across, project
from armcam.clips import COLLECTION
from armcam.models import ROOT

HOME = COLLECTION / "Bartm3" / "dice2"


def _script():
    spec = importlib.util.spec_from_file_location("my_recording", ROOT / "scripts" / "my_recording.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "my_recording.py"), *map(str, args)], capture_output=True, text=True, encoding="utf-8", timeout=100)


@pytest.mark.skipif(not (HOME / "data").exists() or not (ROOT / "runs" / "finder" / "finder.pt").exists(), reason="needs the recording and the trained network")
def test_a_folder_gives_an_answer_a_picture_and_a_file(tmp_path):
    done = run(HOME, "image2", "--out", tmp_path / "mine")
    assert done.returncode == 0, done.stderr
    assert "The camera stood 60 cm from the arm's base, give or take 4 cm." in done.stdout
    assert "best guess: 50 cm in front of the base, 29 cm to its right, 15 cm above it" in done.stdout
    assert all("95% range" in line for line in done.stdout.splitlines() if "log" in line or "lens" in line) and done.stdout.count("95% range") == 7
    saved = json.loads((tmp_path / "mine.json").read_text(encoding="utf-8"))
    assert saved["status"] == "answer" and (tmp_path / "mine.jpg").stat().st_size > 20_000


def test_what_is_missing_is_said_in_words(tmp_path):
    (tmp_path / "videos" / "chunk-000" / "observation.images.front").mkdir(parents=True)
    (tmp_path / "videos" / "chunk-000" / "observation.images.front" / "episode_000000.mp4").touch()
    done = run(tmp_path, "side")
    assert done.returncode and "no camera called side" in done.stderr and "front" in done.stderr and "Traceback" not in done.stderr


def test_the_newer_folder_layout_is_refused_by_name(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text('{"codebase_version": "v3.0"}', encoding="utf-8")
    done = run(tmp_path, "side")
    assert done.returncode and "v3.0" in done.stderr and "v2" in done.stderr and "Traceback" not in done.stderr


def test_front_is_where_the_arm_reaches():
    script = _script()
    for arm, convention in (("so100", "lerobot-old"), ("so101", "lerobot-new"), ("so101", "lerobot-old")):
        model = load_arm(arm)
        wrist = points(model, np.array([[0, 30, 30, 0, 0, 0.]]), convention=convention)[0][4:6].mean(0)
        told = script.place(wrist, arm)
        assert "in front of the base" in told and int(told.split(" cm")[0]) > 15, told
        turned = wrist[[1, 0, 2]] * [-1, 1, 1]                        # a quarter turn to the left, seen from above
        assert "to its left" in script.place(turned, arm)


# The page has to say the same: tests/solve.test.mjs has the same list.
LENSES = [(448.72284, 0, 640, 70.99), (448.72284, .07970251, 640, 69.00), (500, -.2, 640, 70.92), (1500, .3, 1920, 60.33), (300, -.5, 640, 115.99)]


@pytest.mark.parametrize("focal, k1, width, degrees", LENSES)
def test_how_much_a_lens_sees_counts_its_bend(focal, k1, width, degrees):
    assert across(focal, k1, width) == pytest.approx(degrees, abs=.01)
    if k1 != -.5:                                                 # that one folds the picture back before its edge
        side = np.array([np.tan(np.radians(across(focal, k1, width) / 2)), 0, 1.])
        assert project(side, Lens(focal, k1, (width, 480)), np.eye(3), np.zeros(3)) == pytest.approx([width, 240])


def test_the_lens_is_told_with_its_bend_and_the_range_covers_both():
    none = dict.fromkeys(("pan_deg", "lift_deg", "elbow_deg", "wrist_bend_deg", "wrist_roll_deg"), (-1, 1))
    a = SimpleNamespace(status="answer", reason="", lens=Lens(450, .1, (640, 480)), focal_px=450, camera_arm=np.array([.3, .4, 0]), width_cm=3., delay_ms=40.,
                        zeros_deg=np.zeros(5), ranges={"focal_px": (430, 470), "k1": (.05, .15), "delay_ms": (30, 50), **none})
    assert "lens: sees 68 degrees across (95% range 65 to 72)" in _script().told(a, (640, 480), "so100")
    a.lens, a.ranges["k1"] = Lens(450, 0, (640, 480)), (0, 0)
    assert "lens: sees 71 degrees across (95% range 68 to 73)" in _script().told(a, (640, 480), "so100")


def test_a_refusal_gives_no_numbers_to_use():
    script = _script()
    refused = script.told(SimpleNamespace(status="cannot tell", reason="the arm barely moves", lens=object()), (640, 480), "so100")
    assert refused.startswith("Cannot tell: the arm barely moves.") and "degrees" not in refused


def test_a_video_that_is_not_one_is_said_in_words(tmp_path):
    from armcam.clips import Recording
    r = Recording("yours", "your/recording", 0, "front")
    for name in (r.video, r.log, r.stats):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("version https://git-lfs.github.com/spec/v1", encoding="utf-8")
    done = run(tmp_path, "front")
    assert done.returncode and "can't be read" in done.stderr and "git lfs pull" in done.stderr and "Traceback" not in done.stderr
