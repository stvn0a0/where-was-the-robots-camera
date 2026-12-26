"""The point finder: a network that says where the arm's 12 points are in a picture, and how sure it is.

It sees 512 by 384 pictures. For each point it draws a heat map a quarter that size. The peak is the point.
A second set of maps says how far off that peak typically is.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from armcam.models import ROOT

W, H, CELL, POINTS = 512, 384, 4, 12
WEIGHTS = ROOT / "runs" / "finder" / "finder.pt"
MEAN, STD = (.485, .456, .406), (.229, .224, .225)      # what the ImageNet start weights expect


class Net(nn.Module):
    """ResNet-34 going down, three steps back up. Out: 12 heat maps (before the sigmoid), then 12 maps of log error."""

    def __init__(self, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        self.first = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.down = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.up = nn.ModuleList([_pair(512 + 256, 256), _pair(256 + 128, 128), _pair(128 + 64, 96)])
        self.heat, self.spread = nn.Conv2d(96, POINTS, 1), nn.Conv2d(96, POINTS, 1)
        nn.init.constant_(self.heat.bias, -4)            # start from "nothing here"
        nn.init.constant_(self.spread.bias, 1)

    def forward(self, x):
        x, kept = self.first(x), []
        for layer in self.down:
            x = layer(x)
            kept.append(x)
        for up, side in zip(self.up, kept[-2::-1]):
            x = up(torch.cat([F.interpolate(x, size=side.shape[-2:], mode="bilinear", align_corners=False), side], 1))
        return torch.cat([self.heat(x), self.spread(x)], 1)


def _pair(i, o):
    one = lambda i: [nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]
    return nn.Sequential(*one(i), *one(o))


def normalize(x):
    shape = (1, 3, 1, 1)
    return (x - torch.tensor(MEAN, device=x.device).view(shape)) / torch.tensor(STD, device=x.device).view(shape)


def readout(heat, spread=None, reach=4):
    """Peaks of the heat maps: place (B,12,2) in the 512 by 384 picture, height (B,12) from 0 to 1, typical error (B,12).

    The place is the average of the cells around the highest one, weighted by heat, so it's finer than a cell.
    """
    p = torch.sigmoid(heat.float())
    rows, cols = p.shape[-2:]
    height, at = p.flatten(2).max(2)
    y, x = at // cols, at % cols
    ys = torch.arange(rows, device=p.device).view(1, 1, rows, 1)
    xs = torch.arange(cols, device=p.device).view(1, 1, 1, cols)
    near = ((ys - y[..., None, None]).abs() <= reach) & ((xs - x[..., None, None]).abs() <= reach)
    w = p * near
    w = w / (w.sum((2, 3), keepdim=True) + 1e-9)
    xy = torch.stack([(w * (xs + .5)).sum((2, 3)), (w * (ys + .5)).sum((2, 3))], -1) * CELL
    sigma = None if spread is None else (w.detach() * spread.float()).sum((2, 3)).clamp(-2, 4).exp()
    return xy, height, sigma


def scale(size) -> float:
    """How much a video of this (width, height) is shrunk to fit into the network's picture."""
    return min(W / size[0], H / size[1])


def _margin(size):
    return (np.array([W, H]) - np.array(size) * scale(size)) / 2


def to_net(p, size):
    return np.asarray(p) * scale(size) + _margin(size)


def to_video(p, size):
    return (np.asarray(p) - _margin(size)) / scale(size)


def _fit(frames, size, device):
    """Shrink pictures to 512 by 384 without stretching them, with black bars where they don't fill it."""
    x = torch.from_numpy(np.stack(frames)).to(device).permute(0, 3, 1, 2).float() / 255
    w, h = (round(v * scale(size)) for v in size)
    x = F.interpolate(x, size=(h, w), mode="bilinear", antialias=True, align_corners=False)
    left, top = (W - w) // 2, (H - h) // 2
    return F.pad(x, (left, W - w - left, top, H - h - top))


def load_net(weights: Path, device):
    """The trained network, and the factor its error estimates have to be multiplied by."""
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    net = Net(pretrained=False)
    net.load_state_dict(saved["net"])
    return net.to(device).eval(), saved["sigma_factor"]


@dataclass
class Found:
    frames: np.ndarray       # (n,) which frames were looked at, from first to last, each once
    xy: np.ndarray           # (n,12,2) places in the video's own pixels
    sigma: np.ndarray        # (n,12) how far off a place typically is, same pixels
    seen: np.ndarray         # (n,12) 0 to 1, how clearly the network sees the point


@torch.no_grad()
def find(clip, indices, weights: Path = WEIGHTS, batch=32) -> Found:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, factor = load_net(weights, device)
    indices, out, held = sorted({int(i) for i in indices}), [], []          # each once, as walk() yields them

    def flush():
        x = normalize(_fit(held, clip.size, device))
        with torch.autocast(device, torch.bfloat16):
            raw = net(x)
        out.append([t.cpu().numpy() for t in readout(raw[:, :POINTS], raw[:, POINTS:])])
        held.clear()

    for _, frame in clip.walk(indices):
        held.append(frame)
        if len(held) == batch:
            flush()
    if held:
        flush()
    xy, seen, sigma = (np.concatenate(x) for x in zip(*out))
    return Found(np.array(indices), to_video(xy, clip.size), sigma * factor / scale(clip.size), seen)
