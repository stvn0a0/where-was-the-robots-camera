import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from armcam import door, draw
from armcam.arm import load_arm, points
from armcam.camera import Lens, project
from armcam.finder import Found
from armcam.models import ROOT
from armcam.solve import Answer, _camera_places, drawn_points, load_rules, log_at
from eval import drawn_videos as dv, tune_ranges


FIRST = {"tune": ("aractingi 14", 442.811074), "score": ("dorayaki 18", 424.100105)}          # movement and lens of video 0, before the third set was added


def test_the_same_seed_gives_the_same_video():
    a, b, other = dv.plan("tune", 3), dv.plan("tune", 3), dv.plan("tune", 4)
    assert np.array_equal(a.log, b.log) and a.truth == b.truth and a.truth != other.truth
    first = dv.picture(a, 7)
    dv.picture(other, 7)
    assert np.array_equal(first, dv.picture(b, 7)) and first.shape == (draw.H, draw.W, 3) and first.dtype == np.uint8


def test_only_the_arm_moves_during_a_video():
    v = next(v for v in (dv.plan("tune", k) for k in range(20)) if v.moves_cm > 15)
    first, later = (dv.paint(v, i)[0] for i in (0, 60))
    still = np.abs(first - later).max(-1) < .02
    assert .4 < still.mean() < .999                  # the background, the table and the light stay; the arm and its shadow don't


def found_perfectly(v):
    """What a finder without any mistakes would say, from the truth alone."""
    t, arm = v.truth, load_arm(v.arm)
    pose, _ = log_at(v.stood, v.frames - t["delay_ms"] / 1000 * dv.FPS)
    X = points(arm, pose)
    xy = project(X, Lens(t["focal_px"], t["k1"], (draw.W, draw.H)), np.array(t["R"]), -np.array(t["R"]) @ t["camera_base"])
    return Found(v.frames, xy + np.random.default_rng(0).normal(0, .05, xy.shape), np.full(xy.shape[:2], .5), np.ones(xy.shape[:2]))


@pytest.mark.parametrize("k", range(6))
def test_the_truth_is_written_in_the_solvers_own_terms(k):
    v = dv.plan("tune", k)
    t, arm = v.truth, load_arm(v.arm)
    R, place = np.array(t["R"]), np.array(t["camera_base"])
    true = Answer("answer", "", lens=v.lens, R=R, t=-R @ place, zeros_deg=np.array(t["zeros_deg"]), delay_ms=t["delay_ms"], give=0, convention="lerobot-old")
    stiff = dv.plan("tune", k, give=0)                   # without give the two ways to work out the weight can't differ
    drawn = drawn_points(true, arm, stiff.log, dv.FPS, stiff.frames)
    assert np.linalg.norm(drawn - found_perfectly(stiff).xy, axis=-1).max() < 1
    unknowns = np.concatenate([[np.log(t["focal_px"]), t["k1"], 0, 0, 0], -R @ place, t["zeros_deg"], [t["delay_ms"] / 1000, 0]])
    base, by_log = _camera_places(SimpleNamespace(arm=arm, convention="lerobot-old"), unknowns, R)
    assert np.allclose(base, place) and np.allclose(by_log, t["camera_arm"])
    soft = drawn_points(replace(true, give=t["give"]), arm, v.log, dv.FPS, v.frames)
    far = np.linalg.norm(soft - found_perfectly(v).xy, axis=-1)[:, :9]
    print(f"give {t['give']:.1f}: weight worked out from the logged pose is typically {np.median(far):.2f} px off, at most {far.max():.1f}")
    assert np.median(far) < 1.5


def test_a_thing_in_the_picture_is_where_the_truth_says():
    import mujoco
    for k in range(40):
        v = dv.plan("tune", k)
        if abs(v.truth["k1"]) < .06:
            continue
        t = v.truth
        R, place, lens = np.array(t["R"]), np.array(t["camera_base"]), Lens(t["focal_px"], t["k1"], (draw.W, draw.H))
        for x, y in ((-.7, -.6), (.75, -.6), (.7, .65), (-.7, .6), (.1, .1)):
            ahead = np.array([x * draw.W / 2 / lens.focal_px, y * draw.H / 2 / lens.focal_px, 1]) * .07        # nearer than the arm ever is
            X = place + R.T @ ahead
            ball = draw._solid(mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .0005), X, np.eye(3), (1, 0, 1))
            pink = [np.minimum(im[..., 0], im[..., 2]) - im[..., 1] for im in (dv.paint(v, 0, [ball])[0], dv.paint(v, 0)[0])]
            changed = pink[0] - pink[1]
            row, col = np.nonzero(changed > .25 * changed.max())
            center, wanted = np.array([col.mean() + .5, row.mean() + .5]), project(X, lens, R, -R @ place)
            assert np.linalg.norm(center - wanted) < .8, (k, x, y, center, wanted)
        return
    raise AssertionError("no video with a bent lens")


def test_the_truth_is_never_shown_to_the_solver():
    v = dv.plan("score", 0)
    assert set(dv.problem(v, found_perfectly(v))) == set(door.KEYS)


def test_tuning_and_scoring_videos_share_nothing():
    a, b = dv.SETS["tune"], dv.SETS["score"]
    assert a.seed != b.seed and not set(a.photos()) & set(b.photos()) and not set(a.episodes) & set(b.episodes)
    trained_on = range(12)
    assert not set(trained_on) & (set(a.episodes) | set(b.episodes)) and not set(draw.photos("train")) & (set(a.photos()) | set(b.photos()))
    assert (a.count, b.count) == (100, 300)


@pytest.mark.skipif(not draw.NEW_PHOTOS.exists(), reason="the new background photos aren't here: python scripts/new_photos.py")
def test_the_new_300_share_nothing_with_the_400():
    new, before = dv.SETS["score2"], (dv.SETS["tune"], dv.SETS["score"])
    assert new.count == 300 and len(new.photos()) == len(set(new.photos())) == 375
    for old in before:
        assert new.seed != old.seed and not set(new.episodes) & set(old.episodes) and not set(new.photos()) & set(old.photos())
    assert not set(new.photos()) & set(draw.photos("train")) and min(new.episodes) > 11
    assert {dv.plan("score2", k).source.split()[0] for k in range(60)} == set(dv.STOOD) - {"aractingi", "mohamedal"}       # those two have only 30 episodes
    assert dv.picture(dv.plan("score2", 0), 0).shape == (draw.H, draw.W, 3)


def test_the_first_400_are_still_the_same_videos():
    for which, k, source, focal in (("tune", 0, *FIRST["tune"]), ("score", 0, *FIRST["score"])):
        v = dv.plan(which, k)
        assert v.source == source and v.truth["focal_px"] == pytest.approx(focal)


def test_random_choices_stay_within_what_was_promised():
    for k in range(30):
        v, t = dv.plan("tune", k), dv.plan("tune", k).truth
        assert 400 <= t["focal_px"] * 640 / draw.W <= 900 and -.1 <= t["k1"] <= .05 and 0 <= t["delay_ms"] <= 200 and 0 <= t["give"] <= 6
        assert np.abs(t["zeros_deg"]).max() <= 12 and len(v.frames) == 80 and v.frames.max() < len(v.log)


def outside(d, factor):
    """A made-up answer whose camera is `factor` times as far off as its 95% region reaches."""
    a = {"status": "answer", "camera_arm": [factor * np.sqrt(7.815) * .01, 0, 0], "camera_cov": (np.eye(3) * 1e-4).tolist()}
    return {**a, **d}


def test_how_the_score_counts():
    truth = {"camera_arm": [0, 0, 0]}
    fine = dict(visible=True, moving=True, truth=truth)
    rows = [dict(fine, answer=outside({}, .9)), dict(fine, answer=outside({}, 1.1)), dict(fine, answer=outside({"status": "cannot tell"}, 5)),
            dict(fine, visible=False, answer=outside({"status": "cannot tell", "camera_arm": None}, 1))]
    s = dv.score(rows)
    assert s["answered"] == 2 and s["outside"] == 1 and s["share_outside"] == .5
    assert s["could_answer"] == 3 and s["share_answered"] == pytest.approx(2 / 3)


def test_the_score_is_only_worked_out_once(monkeypatch, tmp_path):
    monkeypatch.setattr(dv, "RESULTS", tmp_path)
    monkeypatch.setattr(dv, "frozen", lambda tag: True)
    for step, which, name in ((step, which, which + more) for which in ("score", "score2") for step, more in ((dv.solve_all, ""), (dv.outline_all, "-outline"))):
        (tmp_path / f"{name}.json").write_text("[]")
        with pytest.raises(SystemExit, match="already"):
            step(which)
        assert (tmp_path / f"{name}.json").read_text() == "[]"


def test_frozen_means_these_very_rules(monkeypatch, tmp_path):
    then = subprocess.run(["git", "show", "ranges-frozen:eval/rules.toml"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout
    if not then:
        pytest.skip("the tag is in the working repository")
    same, changed = tmp_path / "same.toml", tmp_path / "changed.toml"
    same.write_text(then, encoding="utf-8")
    changed.write_text(then.replace("widen = ", "widen = 1"), encoding="utf-8")
    assert dv.frozen("ranges-frozen", same) and not dv.frozen("ranges-frozen", changed) and not dv.frozen("no-such-tag", same)


tuning_is_here = pytest.mark.skipif(not (dv.RESULTS / "tune-outline.json").exists() or not door.PROGRAM.exists(), reason="the tuning videos aren't solved here")


@tuning_is_here
def test_the_tuning_videos_are_solved_without_widening(monkeypatch):
    monkeypatch.setitem(dv.SETS, "tune", replace(dv.SETS["tune"], count=3))          # or the widening couldn't be worked out from them
    for row in dv.solve_all("tune", save=False):
        widened = door.cpp(dv.problem_of("tune", row["k"]))
        assert widened["width_cm"] == pytest.approx(row["answer"]["width_cm"] * load_rules()["ranges"]["widen"])


@tuning_is_here
@pytest.mark.parametrize("step", ["outline", "widen", "constant"])
def test_the_commands_run_as_they_are_written(step):
    command = f"python -m eval.tune_ranges {step}"
    assert command in tune_ranges.__doc__
    done = subprocess.run([sys.executable, *command.split()[1:]], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    if step == "widen":
        assert f"widened {load_rules()['ranges']['widen']:.2f} times" in done.stdout.splitlines()[-1]


def test_the_score_waits_for_the_frozen_rules(monkeypatch, tmp_path):
    monkeypatch.setattr(dv, "RESULTS", tmp_path)
    monkeypatch.setattr(dv, "frozen", lambda tag: False)
    for which, tag in (("score", "ranges-frozen"), ("score2", "ranges-frozen-2")):          # the second score waits for its own tag
        for step in (dv.solve_all, dv.outline_all):
            with pytest.raises(SystemExit, match=f"{tag}$"):
                step(which)


@pytest.mark.skipif(not (dv.HOME / "tune" / "000" / "found.npz").exists() or not door.PROGRAM.exists(), reason="the tuning videos aren't drawn here")
def test_widening_an_answer_afterwards_is_the_same_as_solving_with_wider_ranges():
    rules, seen = load_rules(), set()
    for k in range(12):
        rules["ranges"]["widen"] = 1.
        row = {"answer": door.cpp(dv.problem_of("tune", k) | {"rules": rules})}
        rules["ranges"]["widen"] = 2.5
        solved, scaled = door.cpp(dv.problem_of("tune", k) | {"rules": rules}), tune_ranges.wider(row, 2.5, rules)["answer"]
        assert scaled["status"] == solved["status"]
        np.testing.assert_allclose(scaled["camera_cov"], solved["camera_cov"], rtol=1e-6)
        seen.add((row["answer"]["status"], solved["status"]))
    assert len(seen) > 1                    # some of them must be answered at first and refused with wider ranges, or this shows little
