import functools
import json
import re
from collections import Counter

import pytest

from armcam.clips import Recording
from marker import build
from marker.build import build_items, build_page

built_page = functools.cache(build_page)


def items_embedded_in(page):
    return json.loads(re.search(r'<script id="items" type="application/json">(.*?)</script>', page, re.S).group(1))


def test_practice_batch():
    items = build_items("practice")
    assert len(items) == 135                                      # 9 recordings x 15
    per = Counter(i["clip"] for i in items)
    assert set(per.values()) == {15}
    assert len({(i["clip"], i["frame"]) for i in items}) == 126   # one hidden repeat per recording
    assert len({i["id"] for i in items}) == 135


def test_repeats_come_much_later():
    seen, gaps = {}, []
    for n, i in enumerate(build_items("practice")):
        spot = i["clip"], i["frame"]
        if spot in seen:
            gaps.append(n - seen[spot])
        seen[spot] = n
    assert len(gaps) == 9 and min(gaps) >= 20


def test_building_again_keeps_the_same_ids():   # so marks already made still fit
    assert build_items("practice") == build_items("practice")


def test_page_gives_nothing_away():
    page = built_page("practice")
    items = items_embedded_in(page)
    assert len(items) == 135
    for x in items:
        assert set(x) == {"id", "w", "h", "jpg"}
    assert not [i["clip"] for i in build_items("practice") if i["clip"] in re.sub(r"base64,[^\"]*", "", page)]


@pytest.fixture
def final_list(monkeypatch):
    """Builds the final page's items for made-up recordings, given by the letters of their datasets."""
    def items(letters):
        recs = [Recording(f"r{n + 1:02}", f"someone/{x}", 0, "image") for n, x in enumerate(letters)]
        monkeypatch.setattr(build, "final", lambda: recs)
        monkeypatch.setattr(build, "load_clip", lambda tag: range_clip(300 + ord(recs[int(tag[1:]) - 1].dataset[-1])))
        return build_items("final"), {r.tag: r.dataset for r in recs}
    return items


def test_marks_still_fit_when_the_list_gets_longer(final_list):       # too few clear marks, so more recordings are picked
    old, new = final_list("abcdefghijklm")[0], final_list("abcdefghijklmno")[0]
    assert new[:len(old)] == old and len(new) == len(old) + 2 * 14


def test_a_mark_never_ends_up_on_another_recording(final_list):       # one recording dropped from the middle, one added at the end
    (old, was), (new, now) = final_list("abcdefghijklm"), final_list("abdefghijklmn")
    before, after = ({i["id"]: (names[i["clip"]], i["frame"]) for i in items} for items, names in ((old, was), (new, now)))
    both = set(before) & set(after)
    assert len(both) > 150 and all(before[i] == after[i] for i in both)


def test_a_key_that_marks_may_need_is_never_replaced(tmp_path):
    key = tmp_path / "key-final.json"
    build.save_key(key, {"a": {"clip": "r01", "frame": 1}})
    build.save_key(key, {"a": {"clip": "r02", "frame": 1}, "b": {"clip": "r01", "frame": 5}})      # longer, and the old picture is still there
    with pytest.raises(SystemExit, match="marks"):
        build.save_key(key, {"b": {"clip": "r01", "frame": 5}})
    assert set(json.loads(key.read_text())) == {"a", "b"}


def test_final_batch(final_list):
    items, names = final_list("abcdefghijklm")
    tags = list(names)
    assert len(items) == 13 * 14 + 10 and items == final_list("abcdefghijklm")[0]
    assert all(tags[i["group"]] == i["clip"] for i in items)
    ten, spares = items[:150], items[150:]
    assert {i["group"] for i in ten} == set(range(10)) and [i["group"] for i in spares] == [10] * 14 + [11] * 14 + [12] * 14
    assert len({(i["clip"], i["frame"]) for i in ten}) == 140               # one hidden repeat in each of the ten, none in the spares
    assert len({i["group"] for i in ten[:14]}) > 5                          # mixed, not one recording after the other


def range_clip(count):
    class Fake:
        size = (640, 480)
        __len__ = lambda self: count
    return Fake()
