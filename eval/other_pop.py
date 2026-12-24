"""Puts the recording with the measured camera into the form that pop-so101's scripts/fit_camera.py reads, and tells how far off its camera is.

    python eval/other_pop.py write       # then run their script, unchanged (Apache-2.0, https://huggingface.co/khanhnd61/pop-so101):
    python data/others/pop/scripts/fit_camera.py --shard data/others/pop/shard --urdf data/others/pop/urdf/so101_new_calib.urdf \
        --out data/others/pop/out --info data/others/pop/shard/info.json
    python eval/other_pop.py read
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measured_camera as measured                              # noqa: E402
from armcam.models import DATA                                  # noqa: E402

HOME = DATA / "others" / "pop"


def write():
    clip, shard = measured.recording(), HOME / "shard"
    shard.mkdir(parents=True, exist_ok=True)
    pictures = np.stack([np.asarray(Image.fromarray(p).resize((256, 256), Image.BOX)) for _, p in clip.walk(range(len(clip.log)))])
    pictures.tofile(shard / "agent.u8")
    np.savez(shard / "arrays.npz", state=clip.log, ep=np.zeros(len(clip.log), int))
    (shard / "meta.json").write_text(json.dumps(dict(frames=len(pictures), res=256, dataset="N04-012", agent="front")))
    (shard / "episodes.json").write_text("[]")
    (shard / "info.json").write_text(json.dumps({"features": {"front": {"shape": [480, 640, 3]}}}))


def read():
    out = json.loads((HOME / "out" / "shard.json").read_text())
    R, base = measured.base_in_E()
    true = 100 * R.T @ (measured.LENS_E - base)
    at = 100 * np.array(out["camera_center_base_m"])
    print(f"pop-so101: camera {at.round(1)} cm, measured {true.round(1)}, off by {np.linalg.norm(at - true):.1f} cm; "
          f"lens {out['focal_source_px']:.0f} px, measured {measured.FOCAL[0]}; joint errors {np.round(out['joint_offsets_deg'], 1).tolist()}")


if __name__ == "__main__":
    {"write": write, "read": read}[sys.argv[1]]()
