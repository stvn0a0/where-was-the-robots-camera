"""Train the point finder on drawn pictures. Can be stopped after any round and resumed.

usage: python -m armcam.train --rounds 30 --hours 1.8 --resume
       python -m armcam.train --finish          set the error estimates' factor and write finder.pt
"""
import argparse
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from armcam.draw import DRAWN
from armcam.finder import CELL, H, POINTS, W, WEIGHTS, Net, normalize, readout

OUT = WEIGHTS.parent
PARTNER = [1, 0, 3, 2, 5, 4, 6, 7, 8, 9, 11, 10]      # the same joint's other face
TO_640 = 640 / W                                      # misses are always told at 640 by 480
FASTEST = 1e-3


def rate(step: int, steps: int) -> float:
    """Learning rate: a short climb over the first tenth, then a cosine down to almost nothing."""
    climb = max(1, steps // 10)
    if step < climb:
        return FASTEST * (.04 + .96 * step / climb)
    return FASTEST * (1e-4 + (1 - 1e-4) * .5 * (1 + math.cos(math.pi * (step - climb) / max(1, steps - climb))))


# ---- drawn pictures --------------------------------------------------------------------------------------------------

@dataclass
class Pictures:
    files: list
    labels: torch.Tensor      # (n,12,4) x, y, inside, visible

    def __len__(self):
        return len(self.files)

    def load(self, indices, pool, device="cuda"):
        """Decoded on the processor: decoding on the graphics card silently ruined a network's weights once."""
        one = lambda i: torch.from_numpy(np.array(Image.open(self.files[i])))
        return torch.stack(list(pool.map(one, indices))).to(device).permute(0, 3, 1, 2).float() / 255, self.labels[indices].to(device)


def pictures(split: str, limit: int | None = None) -> Pictures:
    files, labels = [], []
    for home in sorted((DRAWN / split).iterdir(), key=lambda p: int(p.name)):
        one = np.load(home / "labels.npy")
        files += [home / f"{i:05d}.jpg" for i in range(len(one))]
        labels.append(one)
    return Pictures(files[:limit], torch.from_numpy(np.concatenate(labels))[:limit])


def shake(x, k):
    """Shift, turn and zoom, change the light, blur and add noise: every round sees slightly different pictures."""
    n, d = len(x), x.device
    U = lambda a, b: torch.rand(n, device=d) * (b - a) + a
    each = lambda v: v.view(n, 1, 1, 1)
    k, half = k.clone(), torch.tensor([W / 2, H / 2], device=d)
    s, a, t = torch.exp(U(-.3, .35)), torch.randn(n, device=d) * .1, torch.stack([U(-.13, .13) * W, U(-.13, .13) * H], 1)
    c, q = torch.cos(a), torch.sin(a)
    R = torch.stack([torch.stack([c, -q], 1), torch.stack([q, c], 1)], 1)
    k[..., :2] = s[:, None, None] * (k[..., :2] - half) @ R.mT + half + t[:, None]
    back = R.mT / s[:, None, None]                                   # from the new picture to the old one
    A = torch.cat([back * half / half[:, None], -(back @ t[..., None]) / half[:, None]], 2)
    x = F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False, padding_mode="border").clamp(1e-4, 1)
    x = x ** each(torch.exp(U(-.35, .3)))
    x = ((x - .5) * each(torch.exp(U(-.3, .4))) + .5 + each(U(-.1, .12))) * (1 + (torch.rand(n, 3, 1, 1, device=d) - .5) * .2)
    gray = x.mean(1, True)
    x = gray + (x - gray) * each(U(.4, 1.3))
    if torch.rand(1) < .3:
        x = F.interpolate(F.interpolate(x, scale_factor=float(torch.rand(1) * .6 + .35), mode="area"), size=(H, W), mode="bilinear", align_corners=False)
    x = x + torch.randn_like(x) * each(U(0, .05))
    bars = torch.rand(n, device=d) < .1                              # wide video: black bars above and below
    if bars.any():
        y = torch.arange(H, device=d) + .5
        keep = (y > 48) & (y < H - 48)
        x[bars] = x[bars] * keep.view(1, 1, H, 1)
        k[bars, :, 2] *= (k[bars, :, 1] > 48) & (k[bars, :, 1] < H - 48)
    k[..., 2] *= (k[..., 0] > 0) & (k[..., 0] < W) & (k[..., 1] > 0) & (k[..., 1] < H)
    return x.clamp(0, 1), k


# ---- learning --------------------------------------------------------------------------------------------------------

def loss(raw, k):
    """Three parts: the heat maps' shape, the exact place, and an honest estimate of how far off the place is."""
    d, heat, inside = raw.device, raw[:, :POINTS].float(), k[..., 2] > .5
    gx = (torch.arange(W // CELL, device=d) + .5) * CELL
    gy = (torch.arange(H // CELL, device=d) + .5) * CELL
    want = torch.exp(-((gx - k[..., 0, None]) ** 2)[:, :, None] / (2 * 6.4 ** 2) - ((gy - k[..., 1, None]) ** 2)[..., None] / (2 * 6.4 ** 2))
    want = want * inside[..., None, None]
    shape = F.binary_cross_entropy_with_logits(heat, want, reduction="none") * (torch.sigmoid(heat) - want).abs() ** 2 * 4
    xy, _, sigma = readout(heat, raw[:, POINTS:])
    off = xy - k[..., :2]
    # a swap of near and far face is the solver's to untangle, so the estimate measures the way to the nearer of the two
    other = (xy - k[:, PARTNER, :2]).norm(dim=-1)
    miss = torch.minimum(off.norm(dim=-1), other).detach().clamp(max=40)
    honest = 2 * sigma.log() + miss ** 2 / (2 * sigma ** 2)
    close = inside & (off.detach().norm(dim=-1) < 12)
    exact = F.smooth_l1_loss(xy, k[..., :2], reduction="none").sum(-1)
    return shape.sum((2, 3)).mean() + .3 * (exact * close).sum() / close.sum().clamp(min=1) + .05 * honest[inside].mean()


@dataclass
class Progress:
    first_round: int
    last_round: int = 0
    rates: list = field(default_factory=list)


def train(rounds: int, out: Path = OUT, resume=False, hours=math.inf, limit=None, batch=48, augment=True, check=1000,
          net=None, need_gb=8, workers=10) -> Progress:
    free = torch.cuda.mem_get_info()[0] / 1e9
    if free < need_gb:
        raise MemoryError(f"only {free:.1f} GB of the graphics card is free and {need_gb} GB are needed")
    torch.cuda.set_per_process_memory_fraction(min(1, need_gb * 1e9 / torch.cuda.mem_get_info()[1]))
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    out, start, pics = Path(out), time.time(), pictures("train", limit)
    if len(pics) < batch:
        raise ValueError(f"a round needs at least one batch of {batch} pictures, and there are only {len(pics)}")
    seen_by = pictures("check", check) if check else None
    net = (net or Net()).to("cuda", memory_format=torch.channels_last)
    learn, per_round, done = torch.optim.AdamW(net.parameters(), FASTEST, weight_decay=1e-2, fused=True), len(pics) // batch, 0
    if resume and (out / "last.pt").exists():
        saved = torch.load(out / "last.pt", map_location="cuda", weights_only=True)
        net.load_state_dict(saved["net"])
        learn.load_state_dict(saved["learn"])
        done = saved["round"]
    told = Progress(done + 1, done)
    with ThreadPoolExecutor(workers) as pool:
        ahead = ThreadPoolExecutor(1)                               # get the next batch ready while this one is learned
        for r in range(done, rounds):
            torch.manual_seed(r)
            net.train()
            order, total = torch.randperm(len(pics)), torch.zeros((), device="cuda")
            batches = [order[b * batch:(b + 1) * batch] for b in range(per_round)]
            ready = ahead.submit(pics.load, batches[0], pool)
            for b in range(per_round):
                x, k = ready.result()
                if b + 1 < per_round:
                    ready = ahead.submit(pics.load, batches[b + 1], pool)
                if augment:
                    x, k = shake(x, k)
                told.rates.append(rate(r * per_round + b, rounds * per_round))
                for g in learn.param_groups:
                    g["lr"] = told.rates[-1]
                with torch.autocast("cuda", torch.bfloat16):
                    raw = net(normalize(x).to(memory_format=torch.channels_last))
                l = loss(raw, k)
                learn.zero_grad(set_to_none=True)
                l.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
                learn.step()
                total += l.detach()
            if not torch.isfinite(total):
                raise FloatingPointError(f"the loss stopped being a number in round {r + 1}; the last saved round is still good")
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"net": net.state_dict(), "learn": learn.state_dict(), "round": r + 1, "sigma_factor": 1.}, out / "new.pt")
            (out / "new.pt").replace(out / "last.pt")
            told.last_round = r + 1
            print(f"round {r + 1}/{rounds}  {time.time() - start:.0f} s  loss {float(total) / per_round:.3f}"
                  + (f"  {_measure(net, seen_by, pool, 1.)}" if check else ""), flush=True)
            if time.time() - start > hours * 3600:
                break
        ahead.shutdown()
    return told


# ---- checking on drawn pictures --------------------------------------------------------------------------------------

@dataclass
class Score:
    median_miss: float        # pixels at 640 by 480, visible points
    joints: float             # the same for shoulder, elbow and wrist only
    swapped: float            # share of joint faces found nearer to the joint's other face
    within_sigma: float       # share of misses, across and up separately, smaller than the estimate
    factor: float             # what the estimates should be multiplied by to make that 68%

    def __str__(self):
        return (f"typical miss {self.median_miss:.2f} px, joints {self.joints:.2f} px, faces swapped {self.swapped:.1%}, "
                f"within the estimate {self.within_sigma:.0%} (factor {self.factor:.2f})")


@torch.no_grad()
def _measure(net, pics, pool, factor) -> Score:
    net.eval()
    rows = []
    for b in range(0, len(pics), 48):
        x, k = pics.load(torch.arange(b, min(b + 48, len(pics))), pool)
        with torch.autocast("cuda", torch.bfloat16):
            raw = net(normalize(x).to(memory_format=torch.channels_last))
        xy, _, sigma = readout(raw[:, :POINTS], raw[:, POINTS:])
        rows.append([t.cpu() for t in (xy - k[..., :2], xy - k[:, PARTNER, :2], sigma * factor, k[..., 3] > .5)])
    off, other, sigma, visible = (torch.cat(x) for x in zip(*rows))
    miss, joint = off.norm(dim=-1), torch.arange(POINTS) < 6
    swapped = (other.norm(dim=-1) < miss) & joint
    nearer = torch.where(swapped[..., None], other, off)
    ratio = (nearer.abs() / sigma[..., None])[visible]
    return Score(float(miss[visible].median()) * TO_640, float(miss[visible & joint].median()) * TO_640,
                 float(swapped[visible & joint].float().mean()), float((ratio < 1).float().mean()), float(ratio.quantile(.68)))


def measure(weights: Path, pics: Pictures) -> Score:
    from armcam.finder import load_net
    net, factor = load_net(weights, "cuda")
    with ThreadPoolExecutor(8) as pool:
        return _measure(net, pics, pool, factor)


def finish(out: Path = OUT) -> Score:
    """Set the factor on one half of the check pictures, tell the score on the other half, write finder.pt."""
    every = pictures("check")
    halves = [Pictures(every.files[i::2], every.labels[i::2]) for i in (0, 1)]
    saved = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    factor = measure(out / "last.pt", halves[0]).factor
    torch.save({"net": saved["net"], "sigma_factor": factor, "round": saved["round"]}, out / "finder.pt")
    return measure(out / "finder.pt", halves[1])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--rounds", type=int, default=30)
    a.add_argument("--hours", type=float, default=1.8)
    a.add_argument("--resume", action="store_true")
    a.add_argument("--finish", action="store_true")
    a = a.parse_args()
    print(finish() if a.finish else train(a.rounds, resume=a.resume, hours=a.hours).last_round)
