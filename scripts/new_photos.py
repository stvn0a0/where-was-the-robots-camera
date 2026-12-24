"""375 background photos no other drawing has used, for the last 300 drawn videos.   python scripts/new_photos.py

They come from COCO's test2017 photos. That file is 6 GB, so only the 375 are fetched out of it (about 60 MB).
"""
import io
import struct
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from armcam import draw

URL, COUNT, SEED = "http://images.cocodataset.org/zips/test2017.zip", 375, 20261226


def part(first, last) -> bytes:
    """Bytes first to last of the big file, both included."""
    for left in (2, 1, 0):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": f"bytes={first}-{last}"}), timeout=60) as r:
                if r.status != 206:
                    raise SystemExit("the server sends only the whole file")
                got = r.read()
            if len(got) == last - first + 1:
                return got
        except OSError:
            if not left:
                raise
    raise SystemExit("the connection keeps breaking off")


class FarAway(io.RawIOBase):
    """Just enough of a file for zipfile to read the list of contents."""

    def __init__(self):
        with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=60) as r:
            self.size, self.at = int(r.headers["Content-Length"]), 0

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, to, whence=0):
        self.at = to + (0, self.at, self.size)[whence]
        return self.at

    def read(self, count=-1):
        last = self.size if count < 0 else min(self.at + count, self.size)
        got = part(self.at, last - 1) if last > self.at else b""
        self.at = last
        return got


def fetch(entry: zipfile.ZipInfo) -> bytes:
    room = 30 + len(entry.filename.encode()) + 300              # what stands before the photo itself
    raw = part(entry.header_offset, entry.header_offset + room + entry.compress_size)
    names = sum(struct.unpack("<HH", raw[26:30]))
    data = raw[30 + names:30 + names + entry.compress_size]
    data = data if entry.compress_type == zipfile.ZIP_STORED else zlib.decompress(data, -15)
    if zlib.crc32(data) != entry.CRC:
        raise SystemExit(f"{entry.filename} arrived damaged")
    return data


if __name__ == "__main__":
    if draw.NEW_PHOTOS.exists():
        raise SystemExit(f"already here: {draw.NEW_PHOTOS}")
    everything = sorted((e for e in zipfile.ZipFile(FarAway()).infolist() if e.filename.endswith(".jpg")), key=lambda e: e.filename)
    chosen = [everything[i] for i in np.sort(np.random.default_rng(SEED).choice(len(everything), COUNT, replace=False))]
    half = draw.NEW_PHOTOS.with_suffix(".part")
    with ThreadPoolExecutor(4) as pool, zipfile.ZipFile(half, "w") as out:
        for entry, data in zip(chosen, pool.map(fetch, chosen)):
            out.writestr(entry.filename, data)
    half.replace(draw.NEW_PHOTOS)
    print(f"{COUNT} of {len(everything)} photos, {draw.NEW_PHOTOS.stat().st_size / 1e6:.0f} MB: {draw.NEW_PHOTOS}")
