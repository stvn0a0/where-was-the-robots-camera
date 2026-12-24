"""The camera: from a 3D point to a pixel, and how the pixel moves when the camera changes a little."""
from dataclasses import dataclass

import numpy as np

NEAR = .02          # meters; anything closer to the camera (or behind it) is treated as being this far away


@dataclass(frozen=True)
class Lens:
    focal_px: float
    k1: float            # bends straight lines: below 0 the corners are pulled in, as in most webcams
    size: tuple          # (width, height); the lens is taken to sit over the picture's middle


def project(X, lens: Lens, R, t) -> np.ndarray:
    """Pixels (...,2) of the points X (...,3), for a camera that sees a point X at R X + t (x right, y down, z ahead)."""
    return project_with_slopes(X @ R.T + t, lens)[0]


def project_with_slopes(Y, lens: Lens):
    """Pixels of points Y already in the camera's own axes, and their slopes against log focal length, k1 and Y."""
    z = np.maximum(Y[..., 2:], NEAR)
    x = Y[..., :2] / z
    r2 = (x ** 2).sum(-1, keepdims=True)
    bend, f = 1 + lens.k1 * r2, lens.focal_px
    uv = f * bend * x + np.array(lens.size) / 2
    d_x = f * (bend[..., None] * np.eye(2) + 2 * lens.k1 * x[..., :, None] * x[..., None, :])
    x_Y = np.zeros(Y.shape[:-1] + (2, 3))
    x_Y[..., 0, 0] = x_Y[..., 1, 1] = 1 / z[..., 0]
    x_Y[..., 2] = -x / z
    return uv, f * bend * x, f * r2 * x, d_x @ x_Y
