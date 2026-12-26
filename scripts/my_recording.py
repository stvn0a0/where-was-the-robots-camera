"""Where was the camera of your own recording?

    python scripts/my_recording.py <LeRobot dataset folder> <camera> [--episode 0] [--arm so100] [--angles old] [--out where-was-it]

The folder is one LeRobot dataset in the v2 layout, with the joints logged in degrees. <camera> is the name after "observation.images.".
The camera has to stand still beside the arm, not ride on it. Writes <out>.json, the whole answer, and <out>.jpg, the solved arm drawn
over eight pictures of the video. Look at the picture: when the outline isn't on the arm, don't use the answer.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

JOINTS = {"pan": "base, turning", "lift": "shoulder", "elbow": "elbow", "wrist_bend": "wrist, bending", "wrist_roll": "wrist, turning"}
FRONT = {"so100": (0, -1), "so101": (1, 0)}         # where the arm reaches when its log says 0 for the base, in the model's own x and y


def recording(home, camera, episode):
    """The clip, or an end with a message that says what to do."""
    import av

    from armcam.clips import BadClip, Recording, read_clip
    info = home / "meta" / "info.json"
    version = json.loads(info.read_text(encoding="utf-8")).get("codebase_version", "v2") if info.exists() else "v2"
    if not version.startswith("v2"):
        sys.exit(f"This dataset has the layout {version}. Only v2 can be read, with one video file for each episode.")
    wanted = Recording("yours", "your/recording", episode, camera)
    if not (home / wanted.video).exists():
        there = sorted(p.name.split(".")[-1] for p in home.glob("videos/chunk-*/observation.images.*"))
        if camera not in there:
            sys.exit(f"There's no camera called {camera} in {home}. It has: {', '.join(there) or 'none'}.")
    for name in (wanted.video, wanted.log, wanted.stats):
        if not (home / name).exists():
            sys.exit(f"{home / name} is missing.")
    try:
        return read_clip(wanted, home)
    except BadClip as why:
        sys.exit(f"This recording can't be used: {why}")
    except (av.FFmpegError, OSError, ValueError) as why:
        sys.exit(f"One of this recording's files can't be read: {why}\nIf the dataset came with git, run `git lfs pull` in its folder first.")


def place(xyz, arm):
    """A place in words, in meters from the base. Front is where the arm reaches when its log says 0 for the base."""
    (fx, fy), (x, y, z) = FRONT[arm], (100 * float(v) for v in xyz)
    ahead, left = x * fx + y * fy, y * fx - x * fy
    return (f"{abs(ahead):.0f} cm {'in front of' if ahead >= 0 else 'behind'} the base, {abs(left):.0f} cm to its {'left' if left >= 0 else 'right'}, "
            f"{abs(z):.0f} cm {'above' if z >= 0 else 'below'} it")


def told(a, size, arm):
    """The answer in a few lines. A refusal has only its reason: the numbers behind it aren't worth using."""
    if a.status != "answer":
        return f"Cannot tell: {a.reason}."
    from armcam.camera import across
    wide = lambda end: across(a.ranges["focal_px"][end], a.ranges["k1"][end], size[0])          # noqa: E731    both at their ends: at least 95%
    lines = [f"The camera stood {100 * np.linalg.norm(a.camera_arm):.0f} cm from the arm's base, give or take {a.width_cm:.0f} cm.",
             f"  best guess: {place(a.camera_arm, arm)}",
             f"  lens: sees {across(a.focal_px, a.lens.k1, size[0]):.0f} degrees across (95% range {wide(1):.0f} to {wide(0):.0f})",
             "  video: {:.0f} ms behind the log (95% range {:.0f} to {:.0f}; below 0 means ahead of it)".format(a.delay_ms, *a.ranges["delay_ms"])]
    lines += ["  log is off by {:.1f} degrees (95% range {:.1f} to {:.1f}): {}".format(off, *a.ranges[f"{joint}_deg"], name) for (joint, name), off in zip(JOINTS.items(), a.zeros_deg)]
    return "\n".join(lines)


def picture(a, arm, clip):
    """Eight moments with the solved arm's outline."""
    from PIL import Image, ImageDraw

    from armcam.outline import drawn_lines
    frames = np.unique(np.linspace(0, len(clip) - 1, 8).astype(int))
    wide, high = 480, round(480 * clip.size[1] / clip.size[0])
    sheet = Image.new("RGB", (4 * wide, -(-len(frames) // 4) * high))
    outlines = drawn_lines(a, arm, np.asarray(clip.log, float), clip.fps, frames) if a.lens else [[] for _ in frames]
    for n, (photo, lines) in enumerate(zip(clip.frames(frames), outlines)):
        photo = Image.fromarray(photo)
        for line in lines:
            ImageDraw.Draw(photo).line([*map(tuple, line), tuple(line[0])], fill=(56, 163, 224) if a.status == "answer" else (240, 154, 46), width=max(3, clip.size[0] // 250))
        sheet.paste(photo.resize((wide, high)), (n % 4 * wide, n // 4 * high))
    return sheet


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("camera")
    a.add_argument("--episode", type=int, default=0)
    a.add_argument("--arm", choices=["so100", "so101"], default="so100")
    a.add_argument("--angles", choices=["old", "new"], default="old", help="where the arm's angles count as zero: 'new' is how recent LeRobot versions calibrate an SO-101")
    a.add_argument("--out", type=Path, default=Path("where-was-it"))
    a = a.parse_args()

    from armcam import door
    from armcam.arm import load_arm
    from armcam.finder import find
    from armcam.models import ROOT
    from armcam.outline import sharpen
    from armcam.solve import load_rules, solve
    arm, rules, weights = load_arm(a.arm), load_rules(), ROOT / "runs" / "finder" / "finder.pt"
    if f"lerobot-{a.angles}" not in arm.conventions:
        sys.exit(f"The {a.arm} is only known with --angles {' or '.join(c.split('-')[1] for c in arm.conventions)}.")
    clip = recording(a.folder, a.camera, a.episode)
    if not weights.exists():
        sys.exit(f"The trained network is missing: {weights}")
    found = find(clip, np.arange(len(clip)), weights=weights)
    answer = sharpen(solve(found, clip.log, clip.fps, clip.size, arm, rules, f"lerobot-{a.angles}"), found, clip, arm, rules)
    print(told(answer, clip.size, a.arm))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(door.as_dict(answer), indent=1), encoding="utf-8")
    picture(answer, arm, clip).save(a.out.with_suffix(".jpg"), quality=88)
    print(f"Saved {a.out.with_suffix('.json')} and {a.out.with_suffix('.jpg')}.")


if __name__ == "__main__":
    main()
