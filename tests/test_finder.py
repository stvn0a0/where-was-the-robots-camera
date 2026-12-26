from pathlib import Path

import numpy as np
import pytest
import torch

from armcam.arm import load_arm
from armcam.clips import Clip
from armcam.models import ROOT
from armcam.finder import Net, find, readout, scale, to_net, to_video
from armcam.train import measure, pictures, rate, train

needs_card = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the graphics card")
SMALL = dict(need_gb=3, workers=4, batch=16)

needs_drawings = pytest.mark.skipif(not (ROOT / "data" / "drawn" / "train").exists(), reason="needs the drawn training pictures (python -m armcam.draw)")


def peak_at(x, y):
    """Heat maps (as the network's raw output) with a round peak at this place of the 512 by 384 picture."""
    u, v = np.meshgrid((np.arange(128) + .5) * 4, (np.arange(96) + .5) * 4)
    p = .98 * np.exp(-((u - x) ** 2 + (v - y) ** 2) / (2 * 6.4 ** 2)) + .001
    return torch.tensor(np.log(p / (1 - p)), dtype=torch.float32).expand(1, 12, 96, 128)


def test_readout_finds_a_drawn_peak():
    xy, height = readout(peak_at(100.3, 50.7))[:2]
    assert np.abs(xy[0, 0].numpy() - [100.3, 50.7]).max() < 0.3 and height[0, 0] > .9


def test_readout_at_the_very_corner_stays_in_the_picture():
    x, y = readout(peak_at(1, 383))[0][0, 0].numpy()
    assert 0 < x < 8 and 376 < y < 384


def test_wide_video_is_padded_not_stretched():
    for size in ((1920, 1080), (640, 360), (640, 480), (480, 640)):
        middle = np.array(size) / 2
        assert np.allclose(to_net(middle, size), (256, 192))
        corners = np.array([[0, 0], size])
        a = to_net(corners, size)
        assert np.isclose(*((a[1] - a[0]) / size))                        # same scale both ways
        assert (a >= 0).all() and (a <= [512, 384]).all()
        assert np.allclose(to_video(a, size), corners)
    assert np.isclose(scale((1920, 1080)), 512 / 1920)


def test_fewer_than_25_million_weights():
    assert sum(p.numel() for p in Net(pretrained=False).parameters()) < 25e6


class DotNet(torch.nn.Module):
    """Stands in for the trained network: every heat map peaks where the picture is brightest."""

    def forward(self, x):
        cells = torch.nn.functional.avg_pool2d(x.mean(1, keepdim=True), 4)
        return torch.cat([(cells - cells.amax((2, 3), keepdim=True)).expand(-1, 12, -1, -1) * 40 + 4,
                          torch.zeros(len(x), 12, 96, 128, device=x.device)], 1)


def test_points_come_back_in_the_videos_own_pixels(monkeypatch):
    # a wide video with one white square, which moves 8 pixels per frame
    class Fake(Clip):
        def walk(self, indices):
            for i in indices:
                f = np.zeros((1080, 1920, 3), np.uint8)
                f[592:608, 992 + 8 * i:1008 + 8 * i] = 255
                yield i, f
    clip = Fake("made-up", "", 0, "", 30., (1920, 1080), np.zeros((20, 6)), "", None)
    monkeypatch.setattr("armcam.finder.load_net", lambda weights, device: (DotNet(), 2.0))
    got = find(clip, [0, 10], weights=None)
    assert np.allclose(got.xy[:, 0], [[1000, 600], [1080, 600]], atol=4)
    assert got.xy.shape == (2, 12, 2) and got.sigma.shape == got.seen.shape == (2, 12)
    assert np.allclose(got.sigma, 2.0 * 1920 / 512)                       # one network pixel, corrected, in video pixels
    assert list(got.frames) == [0, 10]


def test_a_frame_asked_for_twice_is_looked_at_once(monkeypatch):
    clip = Clip("dice2", "", 0, "", 30., (640, 360), np.zeros((239, 6)), "", Path(__file__).parents[1] / "site" / "clip" / "dice2.mp4")
    monkeypatch.setattr("armcam.finder.load_net", lambda weights, device: (DotNet(), 2.0))
    got, plain = find(clip, [5, 0, 1, 0, 5], weights=None, batch=2), find(clip, [0, 1, 5], weights=None, batch=2)
    assert list(got.frames) == [0, 1, 5] and len(got.xy) == len(got.sigma) == len(got.seen) == 3
    assert np.array_equal(got.xy, plain.xy)


def test_learning_rate_rises_then_falls():
    r = [rate(i, 1000) for i in range(1000)]
    assert r[0] < r[100] and max(r) == pytest.approx(1e-3, rel=.01) and r[-1] < 1e-5 and np.argmax(r) < 200


class Begun(Exception):
    """Learning would start now."""


class NoNet:
    def to(self, *a, **k):
        raise Begun


@pytest.mark.parametrize("count, fine", [(0, False), (32, False), (47, False), (48, True), (100, True)])
def test_a_round_needs_at_least_one_whole_batch(count, fine, monkeypatch, tmp_path):
    monkeypatch.setattr("armcam.train.pictures", lambda *a: range(count))       # neither the drawings nor the graphics card is needed
    monkeypatch.setattr("torch.cuda.mem_get_info", lambda: (24e9, 24e9))
    monkeypatch.setattr("torch.cuda.set_per_process_memory_fraction", lambda share: None)
    with pytest.raises(Begun) if fine else pytest.raises(ValueError, match=f"batch of 48 pictures, and there are only {count}$"):
        train(rounds=1, out=tmp_path, batch=48, check=0, net=NoNet())
    assert not list(tmp_path.iterdir())


@needs_drawings
@needs_card
def test_it_can_learn_32_pictures(tmp_path):
    train(rounds=120, out=tmp_path, limit=32, augment=False, check=0, **SMALL)
    assert measure(tmp_path / "last.pt", pictures("train", 32)).median_miss < 2.0


@needs_drawings
@needs_card
def test_stopping_and_resuming_continues(tmp_path):
    whole = train(rounds=2, out=tmp_path / "a", limit=96, check=0, **SMALL)
    first = train(rounds=2, out=tmp_path / "b", limit=96, check=0, hours=0, **SMALL)      # time's up after one round
    second = train(rounds=2, out=tmp_path / "b", limit=96, check=0, resume=True, **SMALL)
    assert (first.first_round, first.last_round, second.first_round, second.last_round) == (1, 1, 2, 2)
    assert first.rates + second.rates == whole.rates


@needs_drawings
@needs_card
def test_bad_numbers_stop_training(tmp_path):
    net = Net(pretrained=False)
    with torch.no_grad():
        next(net.parameters())[0] = float("nan")
    with pytest.raises(FloatingPointError):
        train(rounds=1, out=tmp_path, limit=48, check=0, net=net, **SMALL)
    assert not (tmp_path / "last.pt").exists()


@needs_card
def test_a_full_card_is_left_alone(tmp_path):
    with pytest.raises(MemoryError, match="GB"):
        train(rounds=1, out=tmp_path, limit=48, need_gb=1000)
