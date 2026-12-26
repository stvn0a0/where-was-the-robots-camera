"""The page in a real browser (this PC's Edge). Skipped where Edge or Playwright is missing.

PAGE_AT=https://… runs the same tests on a page that is served somewhere else."""
import gzip
import http.server
import os
import re
import threading
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
SITE = Path(__file__).parents[1] / "site"
LAPTOP = {"viewport": {"width": 1280, "height": 720}}
HEADERS = dict(line.strip().split(": ", 1) for line in (SITE / "_headers").read_text(encoding="utf-8").split("\n\n")[0].splitlines()[1:])
PHONE = {"viewport": {"width": 390, "height": 780}, "is_mobile": True, "has_touch": True}


class Quiet(http.server.SimpleHTTPRequestHandler):
    """Python's file server, plus what a web host does: byte ranges for jumping around in a video, and compressed data."""

    def __init__(self, *a):
        super().__init__(*a, directory=str(SITE))

    def log_message(self, *a):
        pass

    def end_headers(self):
        for name, value in HEADERS.items():
            self.send_header(name, value)
        super().end_headers()

    def handle(self):
        try:
            super().handle()
        except ConnectionError:              # the browser hung up in the middle, as it does when it jumps ahead
            pass

    def do_GET(self):
        part, path = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", "")), Path(self.translate_path(self.path))
        if path.suffix == ".json" and path.is_file():
            return self.send(200, gzip.compress(path.read_bytes()), {"Content-Type": "application/json", "Content-Encoding": "gzip"})
        if not part or not path.is_file():
            return super().do_GET()
        data = path.read_bytes()
        a, b = int(part[1]), min(int(part[2] or len(data) - 1), len(data) - 1)
        self.send(206, data[a:b + 1], {"Content-Type": "video/mp4", "Accept-Ranges": "bytes", "Content-Range": f"bytes {a}-{b}/{len(data)}"})

    def send(self, code, data, headers):
        self.send_response(code)
        for name, value in {**headers, "Content-Length": len(data)}.items():
            self.send_header(name, str(value))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(scope="module")
def address():
    if there := os.environ.get("PAGE_AT"):
        yield there.rstrip("/") + "/"
        return
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch(channel="msedge")
        except sync_api.Error:
            pytest.skip("Edge isn't installed")
        yield b
        b.close()


@pytest.fixture
def opened(browser, address):
    contexts = []

    def open_it(before=None, wait=True, **view):
        c = browser.new_context(**{"bypass_csp": True, **(view or LAPTOP)})          # Playwright's own waiting needs eval, which the page forbids
        c.set_default_timeout(12_000)
        contexts.append(c)
        page = c.new_page()
        if before:
            before(page)
        page.goto(address)
        if wait:
            page.wait_for_selector("#play:enabled")
        return page
    yield open_it
    for c in contexts:
        c.close()


def slow(page, bytes_per_second=60_000):
    line = page.context.new_cdp_session(page)
    line.send("Network.enable")
    line.send("Network.emulateNetworkConditions", {"offline": False, "latency": 100, "downloadThroughput": bytes_per_second, "uploadThroughput": bytes_per_second})


def says(page):
    return page.text_content("#say")


def click_plot(page, share, **how):
    box = page.locator("#plot").bounding_box()
    page.mouse.click(box["x"] + box["width"] * share, box["y"] + 40, **how)


def loaded(page):
    page.wait_for_function("video.readyState === 4")


def test_it_waits_for_the_visitor(opened):
    page = opened()
    loaded(page)
    page.wait_for_timeout(300)
    assert page.evaluate("video.paused && video.currentTime === 0") and page.is_hidden(".off >> nth=0") and page.is_hidden("#answer")
    assert says(page).startswith("Pick one")


def test_play_after_jumping_ahead_on_a_slow_line(opened):
    page = opened(before=slow)
    page.click("#play")
    click_plot(page, .6)
    page.click("#play")
    page.wait_for_function("!video.paused && video.currentTime > .62 * video.duration")
    page.wait_for_function("play.textContent === 'Pause'")


def test_a_double_click_on_play_is_not_a_failed_download(opened):
    page = opened()
    loaded(page)
    page.click('[data-camera="B"] .guess')
    click_plot(page, .999)
    page.wait_for_selector("#answer:visible")
    page.dblclick("#play")
    page.wait_for_timeout(400)
    assert says(page) == "It’s A, not B."
    assert page.text_content("#play") == ("Play" if page.evaluate("video.paused") else "Pause")


def test_dragging_never_downloads_the_recording_again(opened):
    page = opened()
    loaded(page)
    page.evaluate("window.again = 0; video.addEventListener('loadstart', () => window.again++)")
    box = page.locator("#plot").bounding_box()
    page.mouse.move(box["x"] + 50, box["y"] + 40)
    page.mouse.down()
    page.mouse.move(box["x"] + 600, box["y"] + 40, steps=25)
    page.mouse.up()
    page.focus("#time")
    for _ in range(10):
        page.keyboard.press("ArrowLeft")
    page.wait_for_timeout(400)
    assert page.evaluate("window.again") == 0


def test_a_phone_that_loads_no_video_before_play(opened):
    """Some phones ignore preload and load() until the visitor presses play."""
    page = opened(before=lambda p: p.add_init_script(
        "Object.defineProperty(HTMLMediaElement.prototype, 'preload', { set() {} }); HTMLMediaElement.prototype.load = () => {};"))
    page.click("#play")
    page.wait_for_function("video.currentTime > .3")


def test_scrolling_over_the_plot_on_a_phone_leaves_the_video_alone(opened):
    page = opened(**PHONE)
    loaded(page)
    page.locator("#plot").scroll_into_view_if_needed()
    box, touch = page.locator("#plot").bounding_box(), page.context.new_cdp_session(page)
    x, y = box["x"] + 100, box["y"] + 40
    at = lambda dx, dy: {"touchPoints": [{"x": x + dx, "y": y + dy}]}
    touch.send("Input.dispatchTouchEvent", {"type": "touchStart", **at(0, 0)})
    for k in range(1, 9):
        touch.send("Input.dispatchTouchEvent", {"type": "touchMove", **at(0, -12 * k)})
    touch.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    page.wait_for_timeout(300)
    assert page.evaluate("video.currentTime") == 0
    box = page.locator("#plot").bounding_box()
    page.touchscreen.tap(box["x"] + box["width"] / 2, box["y"] + 40)                # a tap still goes there
    page.wait_for_function("Math.abs(video.currentTime / video.duration - .5) < .05")


def test_a_missing_recording_says_so_and_can_be_tried_again(opened):
    page = opened(before=lambda p: p.route("**/*.mp4", lambda r: r.abort()))
    page.click("#play")
    page.wait_for_function("say.textContent.includes('didn’t load')")
    assert page.text_content("#play") == "Play"
    page.unroute("**/*.mp4")
    page.click("#play")
    page.wait_for_function("video.currentTime > .3")
    assert "Watch the elbow" in says(page)


# ---- "Solve it yourself"

SLOW_WORKER = "window.Worker = class extends Worker { postMessage(job) { setTimeout(() => super.postMessage(job), 400); } };"


def bench(page):
    """Scrolled to the part where a visitor solves a recording."""
    page.locator("#solver").scroll_into_view_if_needed()
    page.wait_for_selector("#solve-it:enabled")
    return page


def give(page, seconds):
    page.evaluate("s => { much.value = s; much.dispatchEvent(new Event('input', { bubbles: true })); much.dispatchEvent(new Event('change', { bubbles: true })); }", seconds)


def found(page, start):
    page.wait_for_function("start => found.textContent.startsWith(start)", arg=start)


def choose(page, title):
    page.click(f"#recordings button:has-text('{title}')")


def test_a_visitor_solves_a_recording(opened):
    page = bench(opened())
    assert page.text_content("#found") == "The solver hasn’t looked at this recording yet." and page.locator("#numbers tbody tr").count() == 0
    page.click("#solve-it")
    found(page, "The camera stood 60 cm from the arm’s base, give or take 4 cm.")
    assert page.locator("#numbers tbody tr").count() == 8
    assert "in your browser" in page.text_content("#note") and "0.3 cm from this one" in page.text_content("#note")


def test_with_less_of_the_recording_it_says_cannot_tell(opened):
    page = bench(opened())
    page.click("#solve-it")
    found(page, "The camera stood")
    give(page, 2.8)
    found(page, "Cannot tell: the arm barely moves")
    assert page.locator("#numbers tbody tr").count() == 8 and "full tool" not in page.text_content("#note")
    give(page, .5)
    found(page, "Cannot tell: 15 pictures are too few.")
    assert page.is_hidden("#numbers")
    give(page, 9.3)
    found(page, "The camera stood 60 cm")


def test_moving_on_while_it_solves_never_mixes_two_recordings(opened):
    page = bench(opened(before=lambda p: p.add_init_script(SLOW_WORKER)))
    page.evaluate("""() => { window.seen = [];
        new MutationObserver(() => seen.push([document.querySelector('#recordings [aria-pressed=true]').textContent, found.textContent]))
            .observe(found, { childList: true, characterData: true, subtree: true }); }""")
    page.dblclick("#solve-it")
    choose(page, "Blue arm")
    page.wait_for_selector("#solve-it:enabled")
    page.click("#solve-it")
    found(page, "The camera stood 68 cm")
    page.wait_for_timeout(600)
    assert page.text_content("#found").startswith("The camera stood 68 cm")
    assert not [s for s in page.evaluate("seen") if "Blue" in s[0] and "60 cm" in s[1]]


@pytest.mark.parametrize("broken", ["no WebAssembly", "no solver"])
def test_a_browser_that_cannot_run_the_solver_still_shows_the_answer(opened, broken):
    before = {"no WebAssembly": lambda p: p.add_init_script("delete window.WebAssembly"), "no solver": lambda p: p.route("**/solver.js", lambda r: r.abort())}
    page = opened(before=before[broken])
    page.locator("#solver").scroll_into_view_if_needed()
    if broken == "no solver":
        page.wait_for_selector("#solve-it:enabled")
        page.click("#solve-it")
    found(page, "The camera stood 60 cm")
    assert "can’t run the solver" in page.text_content("#note") and "beforehand" in page.text_content("#note")
    assert page.is_disabled("#solve-it") and page.is_disabled("#much") and page.locator("#numbers tbody tr").count() == 8
    choose(page, "Black arm")
    found(page, "Cannot tell: a near, wide lens and a far, narrow one")


WORKERS = {"can't be made": "window.Worker = class { constructor() { throw new Error('no worker for you'); } };",
           "takes no job": "window.Worker = class { postMessage() { throw new Error('no job for me'); } terminate() {} };"}
LATE_ERROR = "window.Worker = class { postMessage() { window.fail ??= () => this.onerror(new Event('error')); } terminate() {} };"


@pytest.mark.parametrize("worker", WORKERS)
def test_a_worker_that_fails_at_once_leaves_the_saved_answer(opened, worker):
    page = bench(opened(before=lambda p: p.add_init_script(WORKERS[worker])))
    page.click("#solve-it")
    found(page, "The camera stood 60 cm")
    assert "can’t run the solver" in page.text_content("#note") and page.is_disabled("#solve-it")
    choose(page, "Black arm")
    found(page, "Cannot tell: a near, wide lens and a far, narrow one")


@pytest.mark.parametrize("asked_again", [True, False])
def test_a_worker_that_fails_after_moving_on_leaves_the_saved_answer(opened, asked_again):
    page = bench(opened(before=lambda p: p.add_init_script(LATE_ERROR)))
    page.click("#solve-it")
    choose(page, "Blue arm")
    page.wait_for_selector("#solve-it:enabled")
    if asked_again:
        page.click("#solve-it")
        assert page.text_content("#found") == "Solving"
    page.evaluate("fail()")
    found(page, "The camera stood 67 cm")
    assert "can’t run the solver" in page.text_content("#note") and page.is_disabled("#solve-it") and page.locator("#numbers tbody tr").count() == 8


def test_the_security_rules_let_the_whole_page_through(opened):
    told = []
    page = opened(before=lambda p: (p.on("console", lambda m: told.append(m.text)), p.on("pageerror", lambda e: told.append(str(e)))), bypass_csp=False, **LAPTOP)
    page.click("#play")
    page.wait_for_selector("#play:has-text('Pause')")
    page.locator("#solver").scroll_into_view_if_needed()
    page.click("#solve-it")
    page.wait_for_selector("#found:has-text('The camera stood 60 cm')")
    page.click("#watch")
    page.wait_for_selector("#watch:has-text('Pause')")
    page.locator("section.credits").scroll_into_view_if_needed()
    page.wait_for_timeout(300)
    told = [t for t in told if "Images loaded lazily" not in t                   # Edge says this about every page with such images
            and "static.cloudflareinsights.com" not in t]                        # Cloudflare's own visitor counter, blocked on the live page
    assert not told, "\n".join(told)


def test_an_old_answer_is_marked_as_old_while_a_new_one_is_worked_out(opened):
    page = bench(opened(before=lambda p: p.add_init_script(SLOW_WORKER)))
    page.click("#solve-it")
    found(page, "The camera stood 60 cm")
    assert not page.evaluate("found.closest('.result').classList.contains('old')")
    give(page, 5)
    assert page.evaluate("found.closest('.result').classList.contains('old')") and page.text_content("#found").startswith("The camera stood 60 cm")
    page.wait_for_function("!found.closest('.result').classList.contains('old')")
    assert "from the first 5.0 seconds" in page.text_content("#note")
    give(page, 9.3)
    page.wait_for_function("note.textContent.includes('from all 9.3 seconds')")


def test_a_video_that_does_not_load_says_so_and_can_be_tried_again(opened):
    page = bench(opened(before=lambda p: p.route("**/solve/dice2.mp4", lambda r: r.abort())))
    page.click("#watch")
    page.wait_for_function("document.getElementById('by').textContent.startsWith('The video didn’t load.')")
    page.unroute("**/solve/dice2.mp4")
    page.click("#watch")
    page.wait_for_function("film.currentTime > .2")
    assert "recorded by Bartm3" in page.text_content("#by")


def test_the_mirrored_recording_says_so_with_its_answer(opened):
    page = bench(opened())
    choose(page, "Gray arm")
    page.wait_for_selector("#solve-it:enabled")
    assert "mirrored" not in page.text_content("#note")
    page.click("#solve-it")
    found(page, "Cannot tell: a near, wide lens and a far, narrow one")
    assert "This video is mirrored" in page.text_content("#note")
    choose(page, "Green arm")
    page.wait_for_selector("#solve-it:enabled")
    page.click("#solve-it")
    found(page, "The camera stood 60 cm")
    assert "mirrored" not in page.text_content("#note")


def test_a_recording_that_does_not_load_can_be_tried_again(opened):
    page = opened(before=lambda p: p.route("**/solve/r08.json", lambda r: r.abort()))
    bench(page)
    choose(page, "Blue arm")
    found(page, "The recording didn’t load.")
    page.unroute("**/solve/r08.json")
    choose(page, "Blue arm")
    page.wait_for_selector("#solve-it:enabled")
    page.click("#solve-it")
    found(page, "The camera stood 68 cm")


def test_nothing_is_wider_than_a_small_phone(opened):
    page = bench(opened(viewport={"width": 360, "height": 740}, is_mobile=True, has_touch=True))
    page.click("#solve-it")
    found(page, "The camera stood")
    assert page.evaluate("document.documentElement.scrollWidth") <= 360


def painted(page, canvas, color):
    """How many of a canvas's pixels have about this color."""
    return page.evaluate("""([id, [r, g, b]]) => {
        const c = document.getElementById(id), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        let n = 0;
        for (let i = 0; i < d.length; i += 4) n += d[i + 3] > 200 && Math.abs(d[i] - r) + Math.abs(d[i + 1] - g) + Math.abs(d[i + 2] - b) < 30;
        return n; }""", [canvas, color])


BLUE, ORANGE = (127, 208, 255), (255, 183, 74)


def test_the_solved_arm_is_drawn_over_the_recording_and_a_refusal_in_another_color(opened):
    page = bench(opened())
    assert painted(page, "joints", BLUE) == painted(page, "joints", ORANGE) == 0
    page.click("#solve-it")
    found(page, "The camera stood")
    assert painted(page, "joints", BLUE) > 300 and painted(page, "joints", ORANGE) == 0
    give(page, 2.8)
    found(page, "Cannot tell: the arm barely moves")
    assert painted(page, "joints", ORANGE) > 300 and painted(page, "joints", BLUE) == 0
    choose(page, "Blue arm")
    page.wait_for_selector("#solve-it:enabled")
    assert painted(page, "joints", BLUE) == painted(page, "joints", ORANGE) == 0


def test_the_drawn_arm_moves_with_the_recording(opened):
    page = bench(opened())
    page.click("#solve-it")
    found(page, "The camera stood")
    page.click("#watch")
    page.wait_for_function("film.currentTime > .2")
    one = page.evaluate("joints.toDataURL()")
    page.wait_for_function("film.currentTime > 1.5")
    page.click("#watch")
    page.wait_for_function("watch.textContent === 'Play the recording'")
    assert page.evaluate("joints.toDataURL()") != one


def test_the_room_turns_with_the_arrow_keys_and_the_mouse(opened):
    page = bench(opened())
    page.click("#solve-it")
    found(page, "The camera stood")
    one = page.evaluate("room.toDataURL()")
    page.focus("#room")
    page.keyboard.press("ArrowRight")
    two = page.evaluate("room.toDataURL()")
    box = page.locator("#room").bounding_box()
    page.mouse.move(box["x"] + 100, box["y"] + 100)
    page.mouse.down()
    page.mouse.move(box["x"] + 200, box["y"] + 120, steps=4)
    page.mouse.up()
    assert len({one, two, page.evaluate("room.toDataURL()")}) == 3
