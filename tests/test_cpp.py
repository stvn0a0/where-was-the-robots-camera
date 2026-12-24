"""The C++ solver against the Python one. Builds it first; skipped where CMake or a compiler is missing."""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from armcam import door
from armcam.arm import load_arm, points, sagged
from armcam.clips import load_clip, practice
from armcam.finder import Found
from armcam.models import ROOT
from armcam.solve import drawn_points, load_rules, solve
from helpers import random_logs
from test_door import BROKEN
from test_solve import fake

CMAKE = shutil.which("cmake", path=str(Path(sys.executable).parent)) or shutil.which("cmake")
BUILD = ROOT / "cpp" / "build"
ZEROS = [4, -3, 6, 2, -5]


@pytest.fixture(scope="module", autouse=True)
def built():
    if not CMAKE:
        pytest.skip("CMake isn't installed")
    ready = subprocess.run([CMAKE, "-S", ROOT / "cpp", "-B", BUILD], capture_output=True, text=True)
    if "No CMAKE_CXX_COMPILER" in ready.stderr or "could not find any instance of Visual Studio" in ready.stderr:
        pytest.skip("no C++ compiler here")
    assert ready.returncode == 0, ready.stderr[-3000:]
    made = subprocess.run([CMAKE, "--build", BUILD, "--config", "Release"], capture_output=True, text=True)
    assert made.returncode == 0, made.stdout[-3000:]
    assert "warning" not in made.stdout, made.stdout[-3000:]


@pytest.mark.parametrize("name, convention", [("so100", "lerobot-old"), ("so101", "lerobot-old"), ("so101", "lerobot-new")])
def test_cpp_puts_the_points_where_python_does(name, convention):
    arm, log = load_arm(name), random_logs(300, seed=3)
    p = {**door.problem(**{**fake(), "arm": arm, "clip_log": log, "convention": convention}), "zeros_deg": ZEROS, "give": 3.}
    p |= {"frames": [], "xy": [], "sigma": [], "seen": []}
    theirs = np.array(door.run_cpp(p, "--points")["points"])
    ours = points(arm, sagged(arm, log, 3., convention), ZEROS, convention)
    assert theirs.shape == ours.shape == (300, 12, 3) and np.abs(theirs - ours).max() < 1e-9       # meters


def test_the_small_checks_in_cpp():
    done = subprocess.run([BUILD / "armcam-check"], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout


@pytest.mark.parametrize("name", BROKEN)
def test_cpp_says_the_same_about_a_broken_problem(name):
    p = door.problem(**fake())
    BROKEN[name][0](p)
    with pytest.raises(door.BrokenProblem) as python:
        door.python(p)
    with pytest.raises(door.BrokenProblem) as cpp:
        door.cpp(p)
    assert str(cpp.value) == str(python.value)


def apart(a, b, problem):
    """How far two answers are apart: the drawn arm (px, at 640 wide), the camera (meters), the ranges (share of their width)."""
    arm, frames = load_arm(problem["arm"]["name"]), np.array(problem["frames"])
    drawn = [drawn_points(x, arm, np.array(problem["log"]), problem["fps"], frames) * 640 / problem["size"][0] for x in (a, b)]
    ends = np.array([[x.ranges[k] for k in a.ranges] for x in (a, b)])
    ranges = np.abs(ends[0] - ends[1]).max(1) / np.ptp(ends[0], axis=1)
    return np.linalg.norm(drawn[0] - drawn[1], axis=-1).max(), np.linalg.norm(a.camera_arm - b.camera_arm), max(*ranges, abs(b.width_cm / a.width_cm - 1))


def assert_agree(problem):
    a, b = door.answer(door.python(problem)), door.answer(door.cpp(problem))
    assert a.status == b.status and a.reason == b.reason
    px, meters, ranges = apart(a, b, problem)
    print(f"{a.status}: drawn arm {px:.1e} px apart, camera {meters * 1000:.1e} mm, ranges {ranges:.1e}")
    assert px < .1 and meters < .001 and ranges < .02
    assert (a.camera_base is None) == (b.camera_base is None) and abs(a.typical_miss_px - b.typical_miss_px) < .01
    assert a.convention == b.convention and a.lens.size == b.lens.size


def practice_problem(tag):
    saved = ROOT / "runs" / "look" / "full" / f"{tag}.npz"
    if not saved.exists():
        pytest.skip("the network's points for the practice videos aren't here")
    clip = load_clip(tag)
    with np.load(saved) as z:
        return door.problem(Found(z["frames"], z["xy"], z["sigma"], z["seen"]), clip.log, clip.fps, clip.size, load_arm("so100"), load_rules())


@pytest.mark.parametrize("tag", [r.tag for r in practice()])
def test_same_answers_on_the_practice_videos(tag):
    assert_agree(practice_problem(tag))


@pytest.mark.parametrize("video", [
    {}, dict(extra_delay_ms=100), dict(swap_share=.3), dict(hidden_share=.33), dict(swap_base=.6), dict(swap_base=1), dict(give=7),
    dict(size=(1920, 1080)), dict(random_share=.1), dict(random_share=.6), dict(same_mistake_px=2, seed=1), dict(hide=("base_l", "base_r"))], ids=str)
def test_same_answers_on_made_up_clips(video):
    assert_agree(door.problem(**fake(**video)))


def test_both_widen_the_ranges_alike():
    p = door.problem(**fake())
    p["rules"]["ranges"]["widen"] = 1.7
    assert_agree(p)


def test_a_still_arm_is_refused_for_the_same_reason():
    p = door.problem(**fake(still=True, only=("shoulder_r", "elbow_r", "wrist_r")))
    a, b = door.python(p), door.cpp(p)
    assert a["status"] == b["status"] == "cannot tell" and a["reason"] == b["reason"] and "moves" in b["reason"]


def test_too_little_to_see_is_refused_the_same_way():
    p = door.problem(**fake())
    for k in range(30, len(p["seen"])):
        p["seen"][k] = [0] * 12
    assert door.cpp(p) == door.python(p)
    for key in ("frames", "xy", "sigma", "seen"):
        p[key].clear()
    assert door.cpp(p) == door.python(p)


def test_a_log_with_a_single_row():
    p = door.problem(**fake())
    p["log"], p["frames"] = p["log"][:1], [0] * len(p["frames"])
    a, b = door.python(p), door.cpp(p)
    assert a["status"] == b["status"] == "cannot tell"


def test_five_thousand_frames_in_thirty_seconds():
    x = fake()
    f, turn_back = x["found"], 2 * (len(x["clip_log"]) - 1)
    k = np.arange(5000) % turn_back
    row = np.minimum(k, turn_back - k)                      # the same movement, back and forth
    source = np.minimum(row // 2, len(f.frames) - 1)
    p = door.problem(Found(np.arange(5000), f.xy[source], f.sigma[source], f.seen[source]), x["clip_log"][row], 30, (640, 480), x["arm"], x["rules"])
    began = time.perf_counter()
    a = door.cpp(p)
    print(f"{time.perf_counter() - began:.1f} seconds")
    assert time.perf_counter() - began < 30 and a["lens"]
