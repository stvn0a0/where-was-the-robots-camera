import http.server
import json
import threading

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from armcam import clips
from armcam.clips import BadClip, Recording, Sealed, download, fetch_dataset, final, practice, read_clip


@pytest.fixture
def make_clip(tmp_path):
    """A made-up recording on disk (frame i is a flat gray of brightness 2i), read back the normal way."""
    def make(frames=100, rows=100, log_range=(-60, 180), joints=6, hole=False):
        rec = Recording("made-up", "someone/thing", 0, "side")
        video, log, stats = (tmp_path / rec.video, tmp_path / rec.log, tmp_path / rec.stats)
        for p in (video, log, stats):
            p.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(video), "w") as c:
            s = c.add_stream("libx264", rate=30, options={"crf": "5"})
            x = s.codec_context
            x.width, x.height, x.pix_fmt = 64, 48, "yuv420p"
            for i in range(frames):
                c.mux(s.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), 2 * i, np.uint8), format="rgb24")))
            c.mux(s.encode())
        a = np.linspace(*log_range, rows * joints).reshape(rows, joints).astype(np.float32)
        if hole:
            a[rows // 2, 2] = np.nan
        pq.write_table(pa.table({"observation.state": a.tolist()}), log)
        one = {"observation.state": {"min": a.min(0).tolist(), "max": a.max(0).tolist()}}
        stats.write_text(json.dumps({"episode_index": 0, "stats": one}) + "\n")
        return read_clip(rec, tmp_path)
    return make


@pytest.fixture
def broken_server():
    """Promises 1000 bytes, sends 500, hangs up. `asked` counts the requests."""
    class Half(http.server.BaseHTTPRequestHandler):
        asked = 0

        def do_GET(self):
            type(self).asked += 1
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"x" * 500)

        def log_message(self, *_):
            pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Half)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/file", Half
    s.shutdown()


@pytest.fixture
def asked(monkeypatch):
    """What would have been downloaded. Nothing is."""
    urls = []
    monkeypatch.setattr(clips, "download", lambda url, path: urls.append(url))
    return urls


def test_a_sealed_account_opens_only_after_the_final_tag(monkeypatch, asked):
    monkeypatch.setattr(clips, "final_is_frozen", lambda: False)
    with pytest.raises(Sealed):
        fetch_dataset("somebody/anything")
    assert not asked
    monkeypatch.setattr(clips, "final_is_frozen", lambda: True)
    fetch_dataset("somebody/anything")
    assert len(asked) == 1 and "/somebody/anything/" in asked[0]


def test_no_way_around_the_seal(monkeypatch, asked):
    monkeypatch.setattr(clips, "final_is_frozen", lambda: False)
    for sly in ("Bartm3/../somebody/x", "Bartm3/..", "Bartm3", "Bartm3/dice2/../../x", "/Bartm3/dice2"):
        with pytest.raises((Sealed, ValueError)):
            fetch_dataset(sly)
    with pytest.raises(ValueError):
        fetch_dataset("Bartm3/dice2", ["../../somebody/x/meta/info.json"])
    assert not asked


def test_only_accounts_with_a_used_recording_are_named():
    f, used = clips.final_file(), {r.account for r in practice()}
    named = f["accounts"] + sum((more["accounts"] for more in f["after"]), [])
    picked = [r.account for r in final() if r.tag != "r02"]                   # its owner has taken the dataset down
    assert sorted(named) == sorted(picked) and not {a.lower() for a in used} & {a.lower() for a in named}


def test_frames_come_back_in_the_order_asked(make_clip):
    got = make_clip(frames=60, rows=60).frames([50, 3, 20])
    assert got.shape == (3, 48, 64, 3)
    assert np.allclose(got.mean((1, 2, 3)), [100, 6, 40], atol=2)


def test_log_and_size_are_read(make_clip):
    c = make_clip()
    assert c.size == (64, 48) and c.fps == 30 and c.log.shape == (100, 6) and c.note == ""
    assert np.allclose([c.log[0, 0], c.log[-1, -1]], [-60, 180])


def test_two_extra_log_rows_are_trimmed_and_noted(make_clip):
    c = make_clip(frames=100, rows=102)
    assert len(c.log) == 100 and "2" in c.note


def test_two_extra_frames_are_trimmed_and_noted(make_clip):
    c = make_clip(frames=102, rows=100)
    assert len(c) == 100 and "2" in c.note
    with pytest.raises(IndexError):
        c.frame(100)


def test_ten_extra_log_rows_are_refused(make_clip):
    with pytest.raises(BadClip, match="100 frames.*110"):
        make_clip(frames=100, rows=110)


def test_angles_that_are_not_degrees_are_refused(make_clip):
    with pytest.raises(BadClip, match="degrees"):
        make_clip(log_range=(-1, 1))


def test_cut_off_download_leaves_no_finished_file(broken_server, tmp_path):
    url, server = broken_server
    with pytest.raises(OSError):
        download(url, tmp_path / "video.mp4", wait=0)
    assert server.asked == 3
    assert [p.name for p in tmp_path.iterdir()] == ["video.mp4.part"]


def test_practice_list():
    assert {c.account for c in practice()} == {"Bartm3", "DorayakiLin", "RasmusP", "Mwuqiu", "VoicAndrei", "dragon-95", "CSCSXX", "aractingi", "Mohamedal"}
    assert len(practice()) == 9


def test_a_log_of_two_arms_or_with_holes_is_refused(make_clip):
    with pytest.raises(BadClip, match="12 joints"):
        make_clip(joints=12)
    with pytest.raises(BadClip, match="holes"):
        make_clip(hole=True)


def test_every_pick_says_which_other_camera_is_checked_too_before_the_marks_come_in():
    f = clips.final_file()
    assert f["second_camera"].keys() == f["clip"].keys()
    assert all(camera == "none" or camera.startswith("image") and camera != f["clip"][tag]["camera"] for tag, camera in f["second_camera"].items())
