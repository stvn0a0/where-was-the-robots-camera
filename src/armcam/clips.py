"""Recordings: polite downloads, and one clean Clip object whatever the recording looks like."""
import json
import re
import subprocess
import time
import tomllib
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

from armcam.models import DATA, ROOT

COLLECTION = DATA / "collection"
MOST_SPARE = 2        # frames or log rows that may be left over at the end
FINAL_TAG = "final-frozen"     # from this git tag on, the sealed accounts may be opened
LARGEST_PERCENT = 101  # newer recordings log joints as -100..100 instead of degrees


class Sealed(Exception):
    """The account is kept back for the final test, so nothing of it may be downloaded yet."""


class BadClip(Exception):
    """The recording can't be used. The message says why."""


@dataclass(frozen=True)
class Recording:
    tag: str
    dataset: str
    episode: int
    camera: str

    @property
    def account(self):
        return self.dataset.split("/")[0]

    @property
    def video(self):
        return f"videos/chunk-{self.episode // 1000:03d}/observation.images.{self.camera}/episode_{self.episode:06d}.mp4"

    @property
    def log(self):
        return f"data/chunk-{self.episode // 1000:03d}/episode_{self.episode:06d}.parquet"

    stats = "meta/episodes_stats.jsonl"


@dataclass(frozen=True, eq=False)
class Clip:
    tag: str
    dataset: str
    episode: int
    camera: str
    fps: float
    size: tuple          # (width, height) of the video
    log: np.ndarray      # (T,6) degrees, the gripper in percent
    note: str
    path: Path = field(repr=False)

    def __len__(self):
        return len(self.log)

    def walk(self, indices):
        """Yield (index, RGB picture) for these frames, from first to last, reading the video only once."""
        wanted = {int(i) for i in indices}
        if wanted and not 0 <= min(wanted) <= max(wanted) < len(self):
            raise IndexError(f"{self.tag} has frames 0 to {len(self) - 1}")
        with av.open(str(self.path)) as c:
            c.streams.video[0].codec_context.thread_type = "AUTO"
            for i, f in enumerate(c.decode(video=0)):
                if i in wanted:
                    yield i, f.to_ndarray(format="rgb24")
                if i >= max(wanted):
                    return

    def frames(self, indices) -> np.ndarray:
        """(n,h,w,3) RGB pictures, in the order asked."""
        got = dict(self.walk(indices))
        return np.stack([got[int(i)] for i in indices])

    def frame(self, i) -> np.ndarray:
        return self.frames([i])[0]


def _practice_file():
    return tomllib.loads((ROOT / "clips" / "practice.toml").read_text(encoding="utf-8"))


def practice() -> list[Recording]:
    return [Recording(tag, **r) for tag, r in _practice_file()["clip"].items()]


def final_file():
    return tomllib.loads((ROOT / "clips" / "final.toml").read_text(encoding="utf-8"))


def final() -> list[Recording]:
    return [Recording(tag, **r) for tag, r in final_file()["clip"].items()]


def final_is_frozen() -> bool:
    return subprocess.run(["git", "rev-parse", "-q", "--verify", f"refs/tags/{FINAL_TAG}"], cwd=ROOT, capture_output=True).returncode == 0


def download(url: str, path: Path, wait: float = 2) -> Path:
    """Fetch once, try 3 times. The file only gets its real name when every byte has arrived."""
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for left in (2, 1, 0):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
                size = int(r.headers.get("Content-Length") or f.tell())
                if f.tell() != size:
                    raise ConnectionError(f"{url} stopped after {f.tell()} of {size} bytes")
            return part.replace(path)
        except OSError:
            if not left:
                raise
            time.sleep(wait * (3 - left))


def fetch_dataset(dataset: str, files=(Recording.stats,)) -> Path:
    """Fetch these files of one dataset, at most 3 at a time. Returns the dataset's folder."""
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", dataset) or any(".." in x for x in (dataset, *files)):
        raise ValueError(f"not a dataset and its files: {dataset} {files}")
    if dataset.split("/")[0] not in {r.account for r in practice()} and not final_is_frozen():
        raise Sealed(f"{dataset} belongs to an account that is kept back for the final test")
    source = _practice_file()
    base = f"https://huggingface.co/datasets/{source['collection']}/resolve/{source['version']}/{dataset}/"
    home = COLLECTION / dataset
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda f: download(base + urllib.parse.quote(f), home / f), files))
    return home


def _recording(tag: str) -> Recording:
    return next(r for r in practice() + final() if r.tag == tag)


def fetch(tag: str) -> Path:
    r = _recording(tag)
    return fetch_dataset(r.dataset, (r.video, r.log, r.stats))


def _uses_degrees(stats: Path) -> bool:
    furthest = 0
    for line in stats.read_text(encoding="utf-8").splitlines():
        s = json.loads(line)["stats"]["observation.state"]
        furthest = max(furthest, np.abs([s["min"][:5], s["max"][:5]]).max())
    return furthest > LARGEST_PERCENT


def read_clip(rec: Recording, home: Path) -> Clip:
    log = np.array(pq.read_table(home / rec.log, columns=["observation.state"])["observation.state"].to_pylist(), float)
    if log.ndim != 2 or log.shape[1] != 6:
        raise BadClip(f"{rec.tag}: its log has {log.shape[-1]} joints, one arm has 6")
    if not np.isfinite(log).all():
        raise BadClip(f"{rec.tag}: its joint log has holes")
    if not _uses_degrees(home / rec.stats):
        raise BadClip(f"{rec.tag}: no joint in this dataset ever goes past {LARGEST_PERCENT}, "
                      "so its angles are probably not in degrees")
    with av.open(str(home / rec.video)) as c:
        s = c.streams.video[0]
        s.codec_context.thread_type = "AUTO"
        fps, size = float(s.average_rate), (s.codec_context.width, s.codec_context.height)
        frames = sum(1 for _ in c.decode(video=0))
    spare, note = len(log) - frames, ""
    if abs(spare) > MOST_SPARE:
        raise BadClip(f"{rec.tag}: {frames} frames of video but {len(log)} rows in the joint log")
    if spare:
        note = f"left out {abs(spare)} spare {'log rows' if spare > 0 else 'frames'} at the end"
    return Clip(rec.tag, rec.dataset, rec.episode, rec.camera, fps, size, log[:frames], note, home / rec.video)


def load_clip(tag: str) -> Clip:
    return read_clip(_recording(tag), fetch(tag))


if __name__ == "__main__":
    for rec in practice():
        c = load_clip(rec.tag)
        print(f"{c.tag:10} {c.size[0]}x{c.size[1]}  {len(c):4} frames  {c.fps:g} fps  {c.dataset}  {c.note}")
