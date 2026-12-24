"""A drawn video of a moving arm whose camera, joint errors and delay are known."""
from types import SimpleNamespace

import numpy as np

from armcam import draw

from armcam.solve import log_at
from test_solve import real_log

TRUE_ZEROS, DELAY_MS, FPS = np.array([0, -7, -10, 6, 3.]), 60, 30


class _Fixed(draw.Dice):
    """The usual dice, but always the SO-100, one camera, and the pose we ask for."""
    row, view, picked, tries = None, None, False, 0

    def chance(self, p):
        r = super().chance(p)
        if not self.picked:
            self.picked, r = True, False
        return r

    def log(self):
        super().log()
        self.tries += 1
        if self.tries > 20:
            raise ValueError("this pose can't be drawn: it goes through the table or out of the picture")
        return self.row, True

    def camera(self, X):
        super().camera(X)
        return self.view


def drawn_clip(seed, frames=40):
    """Like a Clip, with `.camera`, the place the pictures were really taken from. Colors, light and photos are 'check' ones."""
    g = np.random.default_rng([7, seed])
    around, up, far, fovy = g.uniform(-np.pi, 0), np.radians(g.uniform(8, 45)), g.uniform(.5, .75), g.uniform(42, 62)
    at = np.array([0, -.13, .12]) + g.normal(0, .03, 3)
    place = at + far * np.array([np.cos(up) * np.cos(around), np.cos(up) * np.sin(around), np.sin(up)])
    log = real_log()[np.linspace(0, len(real_log()) - 1, frames).astype(int)]        # every 7th row: a fast little video
    there, _ = log_at(log, np.arange(frames) - DELAY_MS / 1000 * FPS)
    keep, pictures = draw.Dice, []
    for row in there:
        class D(_Fixed):
            view = (place, at, fovy, 0.)
        D.row = row - np.append(TRUE_ZEROS, 0)
        draw.Dice = D
        try:
            pictures.append(draw.compose(seed, "check").image)
        finally:
            draw.Dice = keep
    pictures = np.array(pictures)
    clip = SimpleNamespace(tag=f"drawn {seed}", log=log, fps=FPS, size=(draw.W, draw.H), camera=place, aim=at, fovy=fovy)
    clip.frames = lambda i: pictures[np.asarray(i)]
    clip.walk = lambda i: ((int(k), pictures[int(k)]) for k in sorted(set(np.asarray(i).tolist())))
    return clip


