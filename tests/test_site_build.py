import functools
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest

from armcam import door
from armcam.camera import across

SITE = Path(__file__).parents[1] / "site"
spec = importlib.util.spec_from_file_location("site_build", SITE.parent / "page" / "build.py")      # "site" is also a Python module's name
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


@functools.cache
def built_clip():
    c = json.loads((SITE / "clip" / "dice2.json").read_text(encoding="utf-8"))
    A, B = (SimpleNamespace(**c[k] | {"miss": np.array(c[k]["miss"]), "place": np.array(c[k]["place"])}) for k in "AB")
    return SimpleNamespace(**c | {"A": A, "B": B, "still_frames": [c["still"]]})


def distance(a, b):
    return np.linalg.norm(a.place - b.place)


def test_the_trick_is_real():
    c = built_clip()
    still = c.still_frames
    assert .17 < distance(c.A, c.B) < .23                     # cameras about 20 cm apart
    assert c.B.miss[still].max() < 4.5                         # B looks right on the still moment
    assert np.median(c.B.miss) > 2 * np.median(c.A.miss)       # and drifts once the arm moves


def test_the_words_match_the_numbers():
    c = built_clip()
    n = c.numbers
    assert n["apart_cm"] == round(100 * distance(c.A, c.B))
    assert n["a_typical_px"] == round(float(np.median(c.A.miss)), 1) and n["b_typical_px"] == round(float(np.median(c.B.miss)), 1)
    assert max(c.A.miss[c.still], c.B.miss[c.still]) < n["still_within_px"] <= 3
    assert [n["a_wide_deg"], n["b_wide_deg"]] == [round(across(x.focal_px, x.k1, c.size[0])) for x in (c.A, c.B)]
    page = (SITE / "index.html").read_text(encoding="utf-8")
    used = re.findall(r'data-number="(\w+)"', page)
    assert used and set(used) <= set(n)


def test_one_odd_frame_does_not_show_in_the_line():
    assert build.calmed(np.array([1, 1, 9, 1, 2, 2, 2.]), 1).tolist() == [1, 1, 1, 2, 2, 2, 2]


def test_lines_get_simpler_without_moving():
    along = np.linspace(0, 100, 200)
    corner = np.concatenate([np.stack([along, 0 * along], 1), np.stack([0 * along + 100, along], 1)[1:]])
    assert build.simpler(corner, .25).tolist() == [[0, 0], [100, 0], [100, 100]]
    assert build.packed(np.array([[100, 50.5], [100.5, 49.5], [100.5, 51.5]])) == [1000, 505, 5, -10, 0, 20]


def test_every_frame_has_its_outlines():
    c = built_clip()
    drawn = json.loads((SITE / "clip" / "dice2-outlines.json").read_text(encoding="utf-8"))
    with av.open(str(SITE / "clip" / "dice2.mp4")) as v:
        frames = sum(1 for _ in v.decode(video=0))
        assert v.streams.video[0].codec_context.name == "h264"      # older iPhones and Macs can't play the original's AV1
        assert not v.streams.audio
    assert frames == c.frames == len(c.A.miss) == len(c.B.miss) == len(c.elbow) == len(drawn["A"]) == len(drawn["B"])
    assert c.outline == {"A": drawn["A"][c.still], "B": drawn["B"][c.still]}


def test_the_page_never_starts_by_itself_and_loads_nothing_from_elsewhere():
    page = (SITE / "index.html").read_text(encoding="utf-8")
    code = page + "".join(p.read_text(encoding="utf-8") for p in [*SITE.glob("*.js"), SITE / "style.css"])
    assert "autoplay" not in code
    assert not re.search(r'(?:src|url|import|fetch)\s*[=(]?\s*["\'(]*https?:', code)
    assert not re.search(r'<link[^>]+href="https?:', page)


def test_the_clip_and_the_closest_projects_get_credit():
    page = (SITE / "index.html").read_text(encoding="utf-8")
    for name in ("Bartm3", "Apache", "Antares", "pop-so101", "demodyne", "CalibAll", "DREAM"):
        assert name in page


def test_the_page_says_what_it_measures_against_and_where_the_network_started():
    page = re.sub(r"<[^>]+>", "", (SITE / "index.html").read_text(encoding="utf-8"))
    assert "where my network found the joints" in page
    assert "started from a network trained on ordinary photos" in page and "nothing but drawn" not in page
    assert "nobody has looked at" not in page


def recordings():
    return json.loads((SITE / "solve" / "index.json").read_text(encoding="utf-8"))


def recording(tag):
    return json.loads((SITE / "solve" / f"{tag}.json").read_text(encoding="utf-8"))


def close(a, b, where="answer"):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for k in a:
            close(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, f"{where}.{i}")
    elif isinstance(a, float) and b is not None:
        assert abs(a - b) <= 1e-6 * max(1, abs(a)), where
    else:
        assert a == b, where


@pytest.mark.skipif(not door.PROGRAM.exists(), reason="the C++ solver isn't built here")
def test_every_problem_on_the_page_gives_the_saved_answer():
    for r in recordings():
        saved = recording(r["tag"])
        close(saved["quick"], door.cpp(saved["problem"]), r["tag"])
        assert saved["quick"]["status"] == r["status"] and saved["full"]["status"] in ("answer", "cannot tell")


def test_there_is_an_answer_and_a_cannot_tell_to_try():
    assert {r["status"] for r in recordings()} == {"answer", "cannot tell"} and recordings()[0]["tag"] == "dice2"


def test_the_recordings_from_the_test_come_with_the_answers_that_were_scored():
    scored = {r["tag"]: r for r in results()["ten"]}
    assert [r["tag"] for r in recordings()] == ["dice2", "r06", "r08", "r04", "r03"]
    for r in recordings()[1:]:
        full, row = recording(r["tag"])["full"], scored[r["tag"]]
        assert (full["status"], full["reason"], round(full["width_cm"])) == (row["status"], row["reason"], row["reach_cm"]) and row["shown"]
        assert (r["by"], r["dataset"]) == (row["by"], row["dataset"])


def test_the_mirrored_video_is_called_mirrored():
    assert [r["tag"] for r in recordings() if "mirrored" in r.get("remark", "")] == ["r03"]


def test_every_recording_on_the_page_has_its_credit_and_its_license():
    page = (SITE / "index.html").read_text(encoding="utf-8")
    for r in recordings():
        assert r["dataset"].split("/")[0] == r["by"] and r["license"] == "Apache-2.0" and r["changed"]
        assert r["by"] in page and r["dataset"].split("/")[1] in page


def test_every_frame_of_a_recording_is_in_its_video():
    for r in recordings():
        saved = recording(r["tag"])
        with av.open(str(SITE / "solve" / f"{r['tag']}.mp4")) as v:
            frames, picture = sum(1 for _ in v.decode(video=0)), v.streams.video[0].codec_context
            assert picture.name == "h264" and [picture.width, picture.height] == saved["problem"]["size"] and not v.streams.audio
        assert frames == len(saved["problem"]["log"]) and max(saved["problem"]["frames"]) < frames
        assert 0 <= r["still"] < frames and (SITE / "solve" / f"{r['tag']}.jpg").exists()
        assert abs(r["seconds"] - frames / saved["problem"]["fps"]) < .06


def test_the_page_says_how_far_its_ranges_can_be_trusted():
    page = re.sub(r"<[^>]+>|\s+", " ", (SITE / "index.html").read_text(encoding="utf-8"))
    result = (SITE.parent / "docs" / "ranges-result.md").read_text(encoding="utf-8")
    camera, base = (int(re.search(rf"(\d+) of 212{more}", result)[1]) for more in ("", r" \(11\.8%\)"))
    assert f"in {round(100 * (1 - camera / 212))}% of the answers" in page and f"only {round(100 * (1 - base / 212))}%" in page


def test_small():
    sizes = {p.relative_to(SITE).as_posix(): p.stat().st_size / 1e6 for p in SITE.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    assert max(sizes.values()) < 1.5, sizes                                        # one recording more never costs more than this
    late = ("solve/", "ten/", "steps/")                                            # when it's chosen, or when it scrolls into view
    assert sum(mb for name, mb in sizes.items() if not name.startswith(late)) < 2.5
    assert sum(mb for name, mb in sizes.items() if name.startswith(late[1:])) < 1


def results():
    return build.results()


def words(name="index.html"):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", (SITE / name).read_text(encoding="utf-8")))


def test_the_results_are_the_ones_in_the_written_report():
    r, text = results(), (SITE.parent / "docs" / "final-result.md").read_text(encoding="utf-8")
    table = [[x.strip(" *") for x in line.split("|")[1:-1]] for line in text.splitlines() if re.match(r"\| r\d\d \| \d+ \| \d", line)]
    assert len(table) == len(r["ten"]) == 10
    for row, (tag, clear, miss, says, far, reach, good) in zip(r["ten"], table):
        assert row["tag"] == tag and row["clear"] == int(clear) and f"{row['miss_px']:.2f} px" == miss
        assert says.startswith(row["status"]) and row["good"] == (good == "yes")
        assert (f"{row['far_cm']} cm", f"{row['reach_cm']} cm") == (far, reach) if far else row["far_cm"] is None
    assert r["good"] == sum(x["good"] for x in r["ten"]) and r["verdict"] == "passed" and "passed" in text.splitlines()[0]
    assert f"{r['read']} accounts were read, {r['taken']} recordings taken" in text and r["passed_over"] == r["read"] - r["taken"]
    assert f"{r['own_px']:.2f} px apart" in text


def test_every_number_in_the_results_section_comes_from_the_results():
    r, page = results(), (SITE / "index.html").read_text(encoding="utf-8")
    assert build.ten_shown(r) in page and page == build.filled(page, r)
    assert build.steps_shown(r) in page
    section = re.search(r'<section class="test".*?</section>', page, re.S)[0]
    told = re.sub(r'<ol class="ten">.*?</ol>|<span data-result="\w+">[^<]*</span>', "", section, flags=re.S)
    assert not re.search(r"\d", re.sub(r"<[^>]+>", "", told)), "a number that nobody checks"


def test_all_ten_are_shown_in_the_order_they_were_picked():
    shown = re.findall(r'<li class="(\w+)" data-tag="(r\d\d)">(.*?)</li>', build.ten_shown(results()), re.S)
    assert [tag for _, tag, _ in shown] == [f"r{n:02d}" for n in range(1, 11)]
    for (kind, _, html), row in zip(shown, results()["ten"]):
        assert (kind == "refused") == (row["status"] == "cannot tell") == ("Cannot tell" in html) and f"{row['miss_px']:.1f} px" in html


def test_the_pictures_load_late_and_the_one_whose_owner_took_it_down_is_not_shown():
    html = build.ten_shown(results())
    for row in results()["ten"]:
        assert (SITE / "ten" / f"{row['tag']}.jpg").exists() == row["shown"] == (f"ten/{row['tag']}.jpg" in html)
    assert [x["tag"] for x in results()["ten"] if not x["shown"]] == ["r02"]
    assert html.count("<img") == html.count('loading="lazy"') == 9


def test_everybody_whose_recording_is_shown_gets_credit():
    page, credit = (SITE / "index.html").read_text(encoding="utf-8"), build.recorded(results())
    assert credit in page and "Apache License 2.0" in credit
    for row in results()["ten"]:
        assert not row["shown"] or f"“{row['dataset'].split('/')[1]}” by {row['by']}" in credit


def test_each_recording_is_credited_to_the_collection_it_came_from():
    from armcam.clips import final_file
    picks = final_file()
    of = {a: "v1" for a in picks["accounts"]} | {a: more["collection"][-2:] for more in picks["after"] for a in more["accounts"]}
    parts = re.findall(r'community_dataset_(v\d)">[^<]*</a>: ([^.;]*)[.;]', build.recorded(results()))
    assert [v for v, _ in parts] == ["v1", "v2", "v3"]
    for row in results()["ten"]:
        assert [v for v, names in parts if f" by {row['by']}" in names] == ([of[row["by"]]] if row["shown"] else [])


def test_the_picture_shown_is_the_typical_one_unless_somebody_is_in_it():
    clear, off = [dict(frame=f) for f in (1, 1, 5, 5, 9, 9, 12)], np.array([1, 1, 2.9, 3.1, 4, 4, 3])
    assert build.the_typical_picture(clear, off, 3) == 5                   # frame 12 has only one mark
    assert build.the_typical_picture(clear, off, 3, {5}) == 9              # 1 px away, frame 1 is 2 px away
    for row in results()["ten"]:
        assert row["frame"] not in build.SOMEBODY.get(row["tag"], ())


def test_the_four_steps_show_what_they_say():
    r, saved = results(), recording("dice2")
    page = (SITE / "index.html").read_text(encoding="utf-8")
    assert re.findall(r'<li class="step"><div class="shot">.*?(?:steps/(\w+)\.jpg|(<svg))', page, re.S) == [("drawings", ""), ("points", ""), ("points", ""), ("", "<svg")]
    whole, short = saved["quick"], door.cpp(build.first_part(saved["problem"], build.SHORT)) if door.PROGRAM.exists() else None
    assert r["whole_cm"] == round(whole["width_cm"]) and r["whole_s"] == f"{len(saved['problem']['log']) / saved['problem']['fps']:.1f}"
    if short:
        assert short["status"] == "cannot tell" and r["short_cm"] == round(short["width_cm"]) and r["short_s"] == str(build.SHORT)


def test_the_limits_are_told_as_in_the_reports():
    page, docs = words(), {n: (SITE.parent / "docs" / f"{n}.md").read_text(encoding="utf-8") for n in ("ranges-result", "measured-camera", "practice-result", "why-it-matters")}
    for told, name, written in (("typically 0.7 cm", "ranges-result", "0.66 cm"), ("71% of the videos", "ranges-result", "201 (71%)"),
                                ("3.3 cm off", "measured-camera", "3.3 cm"), ("camera 59 cm away", "measured-camera", "59"),
                                ("four came out well, and I had asked for five", "practice-result", "4 good recordings of the 5 needed"),
                                ("53 to 66 ms", "ranges-result", "53 to 66 ms"), ("34 to 48 ms", "ranges-result", "34 to 48 ms"),
                                ("within 60 cm of the arm", "ranges-result", "| under 60 cm | 100 of 104 |"), ("marked 42 joints", "practice-result", "| dice2 | 42 |"),
                                ("typically 1.6 pixels", "practice-result", "| dice2 | 42 | 1.51 px | 1.56 px |"), ("sample of 198 datasets", "why-it-matters", "**198**"),
                                ("24 mm and 1 degree", "why-it-matters", "24.2 mm and 1 degree"), ("74% to 49.5%", "why-it-matters", "74% to 49.5%")):
        assert told in page and written in docs[name], told


def test_the_folder_that_gets_published_holds_only_what_the_page_uses():
    kinds = {p.suffix for p in SITE.rglob("*") if p.is_file()}
    assert kinds <= {".html", ".css", ".js", ".json", ".jpg", ".mp4", ".svg", ".woff2", ".wasm", ".txt", ""} and not list(SITE.glob("*.json"))
    assert [p.name for p in SITE.rglob("*") if p.is_file() and not p.suffix] == ["_headers"]             # for the host


def test_whoever_took_a_dataset_down_is_not_named():
    gone = [r for r in results()["ten"] if not r["shown"]]
    assert [(r["tag"], r["by"], r["dataset"]) for r in gone] == [("r02", None, None)]


def test_the_page_leads_to_the_code():
    assert '<a href="https://github.com/stvn0a0/where-was-the-robots-camera">' in (SITE / "index.html").read_text(encoding="utf-8")


def test_a_range_is_called_the_tools_own():
    for row, tile in zip(results()["ten"], re.findall(r"<li .*?</li>", build.ten_shown(results()), re.S)):
        assert ("its 95% range:" in tile) == (row["status"] == "answer") and "camera within" not in tile


def test_what_changed_while_picking_is_told():
    assert "I changed those rules twice" in words()


def test_the_licenses_of_everything_in_the_page_come_with_it():
    text, page = (SITE / "licenses.txt").read_text(encoding="utf-8"), (SITE / "index.html").read_text(encoding="utf-8")
    for name in ("Eigen 3.4.1", "Mozilla Public License Version 2.0", "JSON for Modern C++", "Niels Lohmann", "Emscripten", "Apache License", "Version 2.0, January 2004", "The Robot Studio", "MuJoCo Menagerie", "Bartm3/dice2"):
        assert name in text, name
    assert 'href="licenses.txt"' in page and "“dice2” by Bartm3" in (SITE.parent / "README.md").read_text(encoding="utf-8")
