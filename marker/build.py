"""Build the marking page: one HTML file with the pictures inside, and a key that stays on this PC.

usage: python -m marker.build practice|final
"""
import base64
import hashlib
import io
import json
import sys
import zlib
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from armcam.arm import load_arm, points
from armcam.clips import final, load_clip, practice
from armcam.models import model_xml

HERE = Path(__file__).parent
OUT = HERE / "out"
FRAMES, LATER = 14, 20          # pictures per recording; a repeat comes at least this many pictures later
SEEDS = {"practice": 20261223, "final": 20270102}
FIRST = 10                      # the final test's spares come after its first ten recordings, one recording at a time, without a repeat


def _moments(clip) -> list[int]:
    return ((np.arange(FRAMES) + .5) / FRAMES * len(clip)).astype(int).tolist()


def _mixed(spots, g) -> list:
    """In random order, with a repeat at least LATER pictures after the first time."""
    while True:
        order = [spots[i] for i in g.permutation(len(spots))]
        if all(s[:2] not in [x[:2] for x in order[max(0, n - LATER + 1):n]] for n, s in enumerate(order)):
            return order


def _practice_items() -> list[dict]:
    g, spots = np.random.default_rng(SEEDS["practice"]), []
    for r in practice():
        clip = load_clip(r.tag)
        frames = _moments(clip)
        frames.append(frames[g.integers(FRAMES)])      # the hidden repeat
        spots += [(r.tag, f, *clip.size) for f in frames]
    order = _mixed(spots, g)
    ids = g.choice(16 ** 8, len(order), replace=False)
    return [{"id": f"{i:08x}", "clip": c, "frame": f, "w": w, "h": h} for i, (c, f, w, h) in zip(ids, order)]


def _final_items() -> list[dict]:
    """A picture's id comes from the picture itself. So when the list changes, no mark can end up on another picture."""
    def dice(name):
        return np.random.default_rng([SEEDS["final"], zlib.crc32(name.encode())])

    first, spares = [], []
    for n, r in enumerate(final()):
        clip, name = load_clip(r.tag), f"{r.dataset}/{r.episode}/{r.camera}"
        spots = [(name, f, 0, r.tag, n, *clip.size) for f in _moments(clip)]
        if n < FIRST:
            again = spots[dice(name).integers(FRAMES)]
            first += [*spots, (*again[:2], 1, *again[3:])]             # the hidden repeat
        else:
            spares += [spots[i] for i in dice(name).permutation(FRAMES)]
    return [{"id": hashlib.sha256(f"{name}/{f}/{copy}".encode()).hexdigest()[:8], "clip": tag, "frame": f, "w": w, "h": h, "group": n}
            for name, f, copy, tag, n, w, h in _mixed(first, dice("order")) + spares]


def build_items(batch: str) -> list[dict]:
    """The pictures in the order they're shown. Always the same for the same recordings, so old marks keep fitting."""
    return _practice_items() if batch == "practice" else _final_items()


def save_key(path, key) -> None:
    """Which picture each id is. A key that marks may have been made with is only ever added to."""
    if path.exists() and (lost := set(json.loads(path.read_text(encoding="utf-8"))) - set(key)):
        raise SystemExit(f"{len(lost)} pictures of the last page aren't in this one, and there may be marks on them. "
                         f"If nobody has marked anything yet, delete {path} and build again")
    path.write_text(json.dumps(key, indent=1), encoding="utf-8")


def _jpg(picture: np.ndarray, quality=95) -> str:
    b = io.BytesIO()
    Image.fromarray(picture).save(b, "JPEG", quality=quality, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def _examples() -> dict[str, str]:
    """Each joint from both sides, with a red dot where it has to be marked."""
    model = mujoco.MjModel.from_xml_path(str(model_xml("so100")))
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = .45, .6
    model.geom_matid[:] = -1
    for i in range(model.ngeom):
        mesh = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, model.geom_dataid[i]) or ""
        model.geom_rgba[i, :3] = (.13, .13, .14) if "Motor" in mesh else (.95, .78, .45)
    data, log = mujoco.MjData(model), [[0, 125, 105, 40, 90, 20]]
    data.qpos[:] = np.radians([0, -125, 105, 40, -90, 10])
    mujoco.mj_forward(model, data)
    X, out = points(load_arm("so100"), log)[0], {}
    options = mujoco.MjvOption()
    options.geomgroup[:] = [0, 0, 1, 0, 0, 0]
    with mujoco.Renderer(model, 380, 300) as r:
        for j, joint in enumerate(["shoulder", "elbow", "wrist"]):
            views = []
            for side, azimuth in ((0, 145), (1, 35)):
                cam = mujoco.MjvCamera()
                cam.lookat[:], cam.distance = (X[2 * j + side] + [0, -.08, .13]) / 2, .42
                cam.azimuth, cam.elevation = azimuth, -8
                r.update_scene(data, cam, options)
                mujoco.mjv_initGeom(r.scene.geoms[r.scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .006),
                                    X[2 * j + side], np.eye(3).ravel(), np.array([1, .1, .1, 1], np.float32))
                r.scene.ngeom += 1
                picture = r.render().copy()
                picture[picture.max(-1) == 0] = (52, 62, 71)
                views.append(picture)
            out[joint] = _jpg(np.hstack(views), 92)
    return out


def build_page(batch: str) -> str:
    items = build_items(batch)
    pictures = {}
    for tag in {i["clip"] for i in items}:
        frames = sorted({i["frame"] for i in items if i["clip"] == tag})
        pictures |= {(tag, f): _jpg(p) for f, p in zip(frames, load_clip(tag).frames(frames))}
    shown = [{k: i[k] for k in ("id", "w", "h", "group") if k in i} | {"jpg": pictures[i["clip"], i["frame"]]} for i in items]
    page = (HERE / "marker.html").read_text(encoding="utf-8")
    for slot, text in {"/*MARKER_JS*/": (HERE / "marker.js").read_text(encoding="utf-8"), "/*BATCH*/": batch,
                       "/*EXAMPLES*/": json.dumps(_examples()), "/*ITEMS*/": json.dumps(shown)}.items():
        page = page.replace(slot, text)
    return page


if __name__ == "__main__":
    batch = sys.argv[1]
    OUT.mkdir(exist_ok=True)
    key = {i["id"]: {"clip": i["clip"], "frame": i["frame"]} for i in build_items(batch)}
    save_key(OUT / f"key-{batch}.json", key)
    (OUT / f"mark-{batch}.html").write_text(build_page(batch), encoding="utf-8")
    print(f"{len(key)} pictures, {(OUT / f'mark-{batch}.html').stat().st_size / 1e6:.0f} MB")
