"""What the 100 tuning videos say about the error ranges. Only `widen` also uses the first 300 scored ones: their score is in,
and it said "too careful". The last 300 (set score2) are never looked at here.

First, once:  python eval/drawn_videos.py draw tune, then the same with find, solve and outline. Then, from the repository's folder:

    python -m eval.tune_ranges alike        # how far apart can two poses be and still share the network's mistake?
    python -m eval.tune_ranges outline      # does lining up the outline bring the camera closer to the truth?
    python -m eval.tune_ranges widen        # by how much do the ranges have to grow?
    python -m eval.tune_ranges made_up      # is the arithmetic right, if the mistakes were what the solver takes them for?
    python -m eval.tune_ranges constant     # how large is the part of the mistake that stays the same for a whole video?
"""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import curve_fit

from armcam import door, draw
from armcam.arm import load_arm, points
from armcam.camera import project
from armcam.finder import Found
from armcam.solve import MOVING_TIP, PAIRS, alike as like, load_rules
from eval import drawn_videos as dv

STEPS = np.arange(0, 125, 10.)            # degrees between two poses, all five joints together
FIRST_WIDEN = 1.75                        # the ranges the first 300 were solved with (tag ranges-frozen)
WILD = 4                                  # mistakes beyond this many typical errors are left out here; the solver tames them too


def mistakes(video: dv.Video, xy, sigma, seen):
    """(80,12,2): how far off the network is, in units of its own typical error (never below 1 px at 640 wide). NaN where unseen."""
    R, unit = np.array(video.truth["R"]), 640 / draw.W
    true = project(points(load_arm(video.arm), video.poses), video.lens, R, -R @ video.truth["camera_base"])
    use = seen > load_rules()["use"]["seen"]
    use[:, MOVING_TIP] = False
    off = np.where(use[..., None], xy - true, np.nan)
    for a, b in PAIRS:                    # the solver untangles swapped faces, so a swap isn't a mistake
        as_is, swapped = off[:, [a, b]], xy[:, [b, a]] - true[:, [a, b]]
        better = (swapped ** 2).sum((1, 2)) < (as_is ** 2).sum((1, 2))
        off[better, a], off[better, b] = swapped[better, 0], swapped[better, 1]
    off = off * unit / np.maximum(sigma * unit, 1)[..., None]
    off[np.linalg.norm(off, axis=-1) > WILD] = np.nan
    return off


def shared(off, log):
    """For pairs of pictures at each distance: how alike their mistakes are, summed up, and how many pairs there were."""
    far = np.linalg.norm(log[:, None, :5] - log[None, :, :5], axis=-1)
    there, off = ~np.isnan(off[..., 0]), np.nan_to_num(off)
    both, alike = np.einsum("ik,jk->ij", there.astype(float), there.astype(float)), np.einsum("ikc,jkc->ij", off, off)
    upper = np.triu(np.ones_like(far), 1) > 0
    out = []
    for low, high in zip(STEPS, STEPS[1:]):
        here = upper & (far >= low) & (far < high)
        out.append((alike[here].sum(), both[here].sum()))
    return np.array(out), (off ** 2).sum() / max(there.sum(), 1)


def _shared_in(k):
    v = dv.plan("tune", k)
    with np.load(dv.HOME / "tune" / f"{k:03d}" / "found.npz") as z:
        off = mistakes(v, z["xy"], z["sigma"], z["seen"])
    return shared(off, v.log[v.frames])


def alike():
    with ProcessPoolExecutor(6) as pool:
        done = [d for d in pool.map(_shared_in, range(dv.SETS["tune"].count)) if d[1] > 0]
    size = np.mean([s for _, s in done])
    curve = np.array([[a / b / s if b > 20 else np.nan for a, b in pairs] for pairs, s in done])      # every video counts the same
    typical, middle = np.nanmean(curve, 0), (STEPS[:-1] + STEPS[1:]) / 2
    print(f"mistakes are {np.sqrt(size / 2):.2f} times the network's own typical error, in each direction")
    for d, c, n in zip(middle, typical, (~np.isnan(curve)).sum(0)):
        print(f"{d:5.0f} degrees apart: {c:5.2f} shared   ({n} videos)")
    # The rule, written down before: exp(-d^2 / 2 a^2), every distance counting the same.
    (a,), _ = curve_fit(lambda d, a: np.exp(-d ** 2 / (2 * a ** 2)), middle, typical, 20)
    (peak, near, always), _ = curve_fit(lambda d, p, a, c: c + p * np.exp(-d ** 2 / (2 * a ** 2)), middle, typical, (.6, 20, .1))
    print(f"best fit: exp(-d^2 / 2 {a:.1f}^2). Closer to the numbers, but not what the solver uses: {always:.2f} + {peak:.2f} exp(-d^2 / 2 {near:.0f}^2)")


def _saved(name):
    return json.loads((dv.RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def outline():
    cm = np.array([[dv.off(r)[0] for r in pair] for pair in zip(_saved("tune"), _saved("tune-outline")) if pair[0]["answer"]["status"] == "answer"])
    print(f"{len(cm)} answered videos. Typical camera error: {np.median(cm[:, 0]):.2f} cm from the points alone, {np.median(cm[:, 1]):.2f} cm with the outline")
    print(f"closer with the outline in {np.mean(cm[:, 1] < cm[:, 0]):.0%}; worst tenth: {np.percentile(cm[:, 0], 90):.1f} and {np.percentile(cm[:, 1], 90):.1f} cm")


def wider(row, factor, rules):
    """The row its video would have had with ranges `factor` times as wide."""
    a, limits = dict(row["answer"]), rules["refuse"]
    if a["lens"] is None:
        return row
    a["camera_cov"], a["width_cm"] = (np.array(a["camera_cov"]) * factor ** 2).tolist(), a["width_cm"] * factor
    allowed = max(limits["camera_cm"], limits["camera_share"] * np.linalg.norm(a["camera_arm"]) * 100)
    a["status"] = "answer" if a["typical_miss_px"] <= limits["miss_px"] and a["width_cm"] <= allowed else "cannot tell"
    return row | {"answer": a}


def widen():
    rules = load_rules()
    both = {name: _saved("tune" + more) + [wider(r, 1 / FIRST_WIDEN, rules) for r in _saved("score" + more)] for name, more in (("points", ""), ("outline", "-outline"))}
    for factor in np.arange(1, 4.01, .05):
        s = {name: dv.score([wider(r, factor, rules) for r in rows]) for name, rows in both.items()}
        print(f"widened {factor:.2f} times: " + "; ".join(f"{name}: {x['outside']} of {x['answered']} outside ({x['share_outside']:.1%}), "
              f"{x['share_answered']:.0%} of {x['could_answer']} answered, typically {x['typical_cm']:.2f} cm off" for name, x in s.items()))
        if all(x["share_outside"] <= .05 for x in s.values()):
            break


def _made_up_in(k):
    v, rules = dv.plan("tune", k), load_rules()
    rules["ranges"]["widen"] = 1.
    with np.load(dv.HOME / "tune" / f"{k:03d}" / "found.npz") as z:
        sigma, seen = z["sigma"], z["seen"]
    R = np.array(v.truth["R"])
    true = project(points(load_arm(v.arm), v.poses), v.lens, R, -R @ v.truth["camera_base"])
    likeness = like(v.log[v.frames], rules["ranges"]["alike_deg"]) + 1e-6 * np.eye(len(v.frames))
    off = np.einsum("nm,mpc->npc", np.linalg.cholesky(likeness), np.random.default_rng([k, 5]).normal(size=(*sigma.shape, 2)))
    unit = 640 / draw.W
    found = Found(v.frames, true + off * np.maximum(sigma * unit, 1)[..., None] / unit, sigma, seen)
    return {"truth": v.truth, "visible": True, "moving": True, "answer": door.cpp(dv.problem(v, found) | {"rules": rules})}


def made_up():
    with ProcessPoolExecutor(6) as pool:
        s = dv.score(list(pool.map(_made_up_in, range(dv.SETS["tune"].count))))
    print(f"with mistakes that behave the way the solver assumes, and no widening: {s['outside']} of {s['answered']} outside ({s['share_outside']:.0%})")


def _constant_in(k):
    v = dv.plan("tune", k)
    with np.load(dv.HOME / "tune" / f"{k:03d}" / "found.npz") as z:
        off = mistakes(v, z["xy"], z["sigma"], z["seen"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # a point that's never seen has no average
        return float(np.sqrt(np.nanmean(np.nanmean(off, 0) ** 2)))


def constant():
    rows = sorted((r for r in _saved("tune") if r["answer"]["status"] == "answer"), key=lambda r: -dv.off(r)[1])
    with ProcessPoolExecutor(6) as pool:
        part = np.array(list(pool.map(_constant_in, [r["k"] for r in rows])))
    for name, some in (("ten worst", part[:10]), ("the others", part[10:])):
        print(f"{name}: the constant part is {some.min():.2f} to {some.max():.2f} typical mistakes, middle {np.median(some):.2f}, 0.6 or more in {np.sum(some >= .6)} of {len(some)}")


if __name__ == "__main__":
    {f.__name__: f for f in (alike, outline, widen, made_up, constant)}[sys.argv[1]]()
