"""The one way in and out of both solvers: a problem as plain JSON, an answer as plain JSON.

The C++ solver (cpp/src/door.cpp) checks a problem by the same rules, in the same order, with the same messages.
"""
import json
import math
import subprocess
import sys
from dataclasses import asdict

import numpy as np

from armcam.arm import Arm, arm_from, description
from armcam.camera import Lens
from armcam.finder import Found
from armcam.models import ROOT
from armcam.solve import MOVING_TIP, Answer, solve

KEYS = ("arm", "convention", "fps", "size", "log", "frames", "xy", "sigma", "seen", "rules")
RULES = (("refuse", ("camera_cm", "camera_share", "frames", "points", "miss_px")), ("use", ("seen",)), ("ranges", ("alike_deg", "widen")))
PROGRAM = ROOT / "cpp" / "build" / ("armcam-solve.exe" if sys.platform == "win32" else "armcam-solve")
ARRAYS = ("R", "t", "camera_arm", "camera_base", "zeros_deg", "camera_cov")

FARTHEST = 1e6               # pixels; squares of much larger numbers don't fit into a number any more


class BrokenProblem(ValueError):
    """The problem can't be solved as it was written down. The message says where to look."""


def problem(found, clip_log, fps, size, arm: Arm, rules: dict, convention="lerobot-old") -> dict:
    """Everything a solver gets to see. A number that isn't one becomes null, as JSON has no other word for it."""
    return {"arm": description(arm.name), "convention": convention, "fps": fps, "size": list(size), "log": _plain(clip_log),
            "frames": np.asarray(found.frames).tolist(), "xy": _plain(found.xy), "sigma": _plain(found.sigma), "seen": _plain(found.seen), "rules": rules}


def python(problem: dict) -> dict:
    """The Python solver's answer."""
    check(problem)
    p = problem
    try:
        arm = arm_from(p["arm"])
        parts = {(6, 3): (arm.position, arm.axis, arm.balance), (6, 3, 3): (arm.rotation,), (6, 2): (arm.range,), (6,): (arm.mass,), (12, 3): (arm.offset,)}
        whole = all(a.shape == shape and np.isfinite(a).all() for shape, some in parts.items() for a in some)
        whole = whole and len(arm.link) == 12 and all(type(k) is int and 0 <= k <= 6 for k in arm.link.tolist())
        whole = whole and all(_numbers(c[key], 5) for c in arm.conventions.values() for key in ("sign", "zero_deg"))
    except (KeyError, TypeError, ValueError, AttributeError):
        whole = False
    if not whole:
        raise BrokenProblem("the arm's description is incomplete")
    if p["convention"] not in arm.conventions:
        raise BrokenProblem(f"{arm.name} has no zero convention called '{p['convention']}'")
    seen = np.array(p["seen"], float).reshape(-1, 12)
    counts = _counts(seen, p["rules"])
    xy = np.array([[at if c else (0, 0) for at, c in zip(*row)] for row in zip(p["xy"], counts)], float).reshape(-1, 12, 2)       # an unseen point may hold anything
    sigma = np.array([[s if c else 1 for s, c in zip(*row)] for row in zip(p["sigma"], counts)], float).reshape(-1, 12)
    return as_dict(solve(Found(np.array(p["frames"]), xy, sigma, seen), np.array(p["log"], float), p["fps"], tuple(p["size"]), arm, p["rules"], p["convention"]))


def as_dict(a: Answer) -> dict:
    """An answer as plain numbers and lists, ready for JSON. answer() goes the other way."""
    out = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in asdict(a).items()}
    out |= {k: None for k in ("width_cm", "typical_miss_px") if not np.isfinite(out[k])}
    if a.ranges:
        out["ranges"] = {k: [float(lo), float(hi)] for k, (lo, hi) in a.ranges.items()}
    return out


def cpp(problem: dict) -> dict:
    """The C++ solver's answer."""
    return run_cpp(problem)


def run_cpp(problem: dict, *flags) -> dict:
    if not PROGRAM.exists():
        raise FileNotFoundError(f"{PROGRAM} isn't built yet: cmake -S cpp -B cpp/build, then cmake --build cpp/build --config Release")
    done = subprocess.run([PROGRAM, *flags, "-"], input=json.dumps(problem, allow_nan=False), capture_output=True, text=True, encoding="utf-8")
    if done.returncode not in (0, 1):
        raise RuntimeError(f"the C++ solver crashed ({done.returncode}): {done.stderr}")
    out = json.loads(done.stdout)
    if "error" in out:
        raise BrokenProblem(out["error"])
    return out


def answer(d: dict) -> Answer:
    """Either solver's answer, back as the object the rest of the code works with."""
    d = dict(d)
    d |= {k: np.array(d[k]) for k in ARRAYS if d[k] is not None}
    d |= {k: np.inf for k in ("width_cm", "typical_miss_px") if d[k] is None}
    if d["lens"]:
        d["lens"] = Lens(d["lens"]["focal_px"], d["lens"]["k1"], tuple(d["lens"]["size"]))
    if d["ranges"]:
        d["ranges"] = {k: tuple(v) for k, v in d["ranges"].items()}
    return Answer(**d)


def check(p) -> None:
    """Says what is wrong with a problem, at the first thing that is."""
    if not isinstance(p, dict):
        raise BrokenProblem("a problem has to be a JSON object")
    for key in KEYS:
        _need(key in p, f"{key} is missing")
    for part, names in RULES:
        for name in names:
            there = isinstance(p["rules"], dict) and isinstance(p["rules"].get(part), dict)
            _need(there and _number(p["rules"][part].get(name)), f"rules.{part}.{name} is missing")
    for name in ("alike_deg", "widen"):                 # with 0 the ranges would come out as nothing at all, or not as numbers
        _need(p["rules"]["ranges"][name] > 0, f"rules.ranges.{name} has to be a number above 0")
    _need(_number(p["fps"]) and p["fps"] > 0, "fps has to be a number above 0")
    _need(_numbers(p["size"], 2) and min(p["size"]) > 0, "size has to be two numbers above 0")
    _need(isinstance(p["log"], list) and p["log"], "the joint log is empty")
    for i, row in enumerate(p["log"]):
        _need(_numbers(row, 6), f"the joint log, row {i}: six numbers are needed")
    frames = p["frames"]
    _need(isinstance(frames, list) and all(type(f) is int for f in frames), "frames has to hold whole numbers")
    for f in frames:
        _need(0 <= f < len(p["log"]), f"frame {f} is outside the joint log, which has {len(p['log'])} rows")
    for key in ("xy", "sigma", "seen"):
        _need(isinstance(p[key], list) and len(p[key]) == len(frames), f"{key} needs as many rows as frames")
        for f, row in zip(frames, p[key]):
            _need(isinstance(row, list) and len(row) == 12, f"frame {f}: {key} needs 12 entries")
    for f, xy, sigma, seen in zip(frames, p["xy"], p["sigma"], p["seen"]):
        for k in range(12):
            _need(_number(seen[k]), f"frame {f}, point {k}: seen isn't a number")
            if _counts(seen[k], p["rules"], k):
                _need(_numbers(xy[k], 2) and _number(sigma[k]), f"frame {f}, point {k}: it counts as seen, but its place or sigma isn't a number")
                _need(max(map(abs, xy[k])) <= FARTHEST, f"frame {f}, point {k}: its place is more than a million pixels away")


def _counts(seen, rules, k=None):
    return (seen > rules["use"]["seen"]) & ((np.arange(12) if k is None else k) != MOVING_TIP)


def _need(fine, otherwise):
    if not fine:
        raise BrokenProblem(otherwise)


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _numbers(x, count):
    return isinstance(x, list) and len(x) == count and all(map(_number, x))


def _plain(numbers):
    a = np.asarray(numbers, float)
    return np.where(np.isfinite(a), a, None).tolist()
