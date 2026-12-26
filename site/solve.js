// "Solve it yourself": the solver runs in the visitor's browser, on what my network found beforehand.
import { frameAt } from './app.js';
import { facing, pixelOf, placesAt } from './arm.js';
import { beyond, cloud, framing, room, scene } from './room.js';

/** The same problem with only the pictures from frame `from` up to `to`. The arm's log stays whole. */
export function part(problem, from, to) {
  const keep = problem.frames.map(f => f >= from && f < to), some = rows => rows.filter((_, i) => keep[i]);
  return { ...problem, frames: some(problem.frames), xy: some(problem.xy), sigma: some(problem.sigma), seen: some(problem.seen) };
}

const JOINTS = { pan: 'Base, turning', lift: 'Shoulder', elbow: 'Elbow', wrist_bend: 'Wrist, bending', wrist_roll: 'Wrist, turning' };
const signed = degrees => `${degrees.toFixed(1).replace('-', '−')}°`;
const side = ms => (ms < 0 ? 'ahead of' : 'behind');
const ms = x => `${Math.abs(Math.round(x))} ms`;
const cm = meters => 100 * Math.hypot(...meters);

/** How many degrees the lens sees from the picture's left edge to its right one, with its bend. The same as across() in src/armcam/camera.py. */
export function across(focal, k1, wide) {
  const edge = wide / 2 / focal, bend = Math.max(k1, -4 / 27 / edge ** 2);       // more bend than that would fold the picture back before its edge
  let low = 0, high = 1.5 * edge;
  for (let i = 0; i < 50; i++) {
    const x = (low + high) / 2;
    if (x * (1 + bend * x * x) < edge) low = x; else high = x;
  }
  return 2 * Math.atan(low) * 180 / Math.PI;
}

/** An answer in words: one sentence, then a row for each number with its 95% range.
 *  When there were fewer pictures than the solver ever accepts, that's the reason to give. */
export function told(answer, size, { pictures, needed } = {}) {
  const { status, reason, camera_arm: camera, width_cm: width, ranges, lens, delay_ms: delay, zeros_deg: zeros } = answer;
  if (!ranges) return { headline: pictures < needed ? `Cannot tell: ${pictures} pictures are too few. The solver needs at least ${needed}.` : `Cannot tell: ${reason}.`, rows: [] };
  const sees = (focal, k1) => `${Math.round(across(focal, k1, size[0]))}°`, [narrow, wide] = [1, 0].map(end => sees(ranges.focal_px[end], ranges.k1[end]));      // both at their ends: at least 95%
  const [early, late] = ranges.delay_ms, near = [early, late].sort((a, b) => Math.abs(a) - Math.abs(b));
  return {
    headline: status === 'answer' ? `The camera stood ${Math.round(cm(camera))} cm from the arm’s base, give or take ${Math.round(width)} cm.` : `Cannot tell: ${reason}.`,
    rows: [
      { name: 'Camera’s distance', value: `${cm(camera).toFixed(1)} cm from the arm’s base`, range: `within ${width.toFixed(1)} cm of there` },
      { name: 'Lens', value: `sees ${sees(lens.focal_px, lens.k1)} across`, range: `${narrow} to ${wide}` },
      { name: 'Video', value: `${ms(delay)} ${side(delay)} the log`,
        range: early * late < 0 ? `${ms(early)} ahead to ${ms(late)} behind` : `${Math.abs(Math.round(near[0]))} to ${ms(near[1])}` },
      ...Object.entries(JOINTS).map(([joint, name], j) => ({ name, value: `log is off by ${signed(zeros[j])}`, range: ranges[`${joint}_deg`].map(signed).join(' to ') })),
    ],
  };
}

/** The browser leaves out the last step of the whole tool. What difference does that make? */
export function compared(quick, full) {
  const [here, there] = [quick, full].map(a => a.status === 'answer'), tool = 'My full tool also lines up the arm’s outline with the video';
  if (here && there) return `${tool}. It puts the camera ${cm(quick.camera_arm.map((x, i) => x - full.camera_arm[i])).toFixed(1)} cm from this one.`;
  if (there) return `${tool}, and with that it gives an answer here: ${Math.round(cm(full.camera_arm))} cm from the arm’s base, give or take ${Math.round(full.width_cm)} cm.`;
  return here ? `${tool}, and with that it says “cannot tell” here: ${full.reason}.` : `${tool}. It also says “cannot tell”${full.ranges ? `, and that the camera could be ${Math.round(full.width_cm)} cm away from its best guess` : ''}.`;
}

/** Hands out one job at a time. While one is being worked on, only the newest of the others waits.
 *  An answer is shown unless the visitor has chosen a recording since, even the same one again.
 *  `show` also hears whether that was the newest job. */
export function newestFirst(send, show) {
  let working = null, waiting = null, wanted = null, round = 0;
  return {
    ask(asked) {
      const job = { ...asked, round };
      wanted = job.tag;
      if (working) waiting = job;
      else send(working = job);
    },
    done(answer) {
      const job = working;
      working = waiting; waiting = null;
      if (working) send(working);
      if (job && job.tag === wanted && job.round === round) show(job, answer, !working);
    },
    forget() { round++; wanted = waiting = null; },
    /** Whoever was working is gone, so no answer is on its way any more. */
    stop() { round++; wanted = waiting = working = null; },
  };
}

const YET = 'The solver hasn’t looked at this recording yet.';
const AS_LOGGED = { delay_ms: 0, zeros_deg: [0, 0, 0, 0, 0], give: 0 };       // the arm before anything is solved
const INK = { answer: '#7fd0ff', 'cannot tell': '#ffb74a' };

function start() {
  const $ = id => document.getElementById(id);
  const [section, picks, film, watch, much, length, go, headline, table, note, aloud] =
    ['solver', 'recordings', 'film', 'watch', 'much', 'length', 'solve-it', 'found', 'numbers', 'note', 'aloud'].map($);
  const joints = $('joints'), view = room($('room')), outside = $('outside'), by = $('by'), result = headline.closest('.result');
  let list = [], chosen = null, saved = null, asked = false, worker = null, broken = !('WebAssembly' in window && 'Worker' in window), later;
  let answer = null, frame = 0, moved = false, frame3d = null;

  const get = async url => {
    const answer = await fetch(url);
    if (!answer.ok) throw new Error(`${url}: ${answer.status}`);
    return answer.json();
  };

  // ---- what the page says

  function say(line, rows = [], more = '') {
    headline.textContent = line;
    table.hidden = !rows.length;
    table.tBodies[0].replaceChildren(...rows.map(({ name, value, range }) => {
      const row = document.createElement('tr'), head = document.createElement('th');
      head.scope = 'row'; head.textContent = name;
      row.append(head, ...[value, range].map(text => Object.assign(document.createElement('td'), { textContent: text })));
      return row;
    }));
    note.textContent = more;
    clearTimeout(later);                                       // a screen reader hears the last answer, not every step of the slider
    later = setTimeout(() => { aloud.textContent = line; }, 700);
  }

  /** The arm as the shown answer has it, over the recording and in the room. */
  function picture() {
    const [wide, high] = saved?.problem.size ?? [4, 3], sharp = Math.min(window.devicePixelRatio || 1, 2);
    Object.assign(joints, { width: Math.round(joints.clientWidth * sharp), height: Math.round(joints.clientWidth * sharp * high / wide) });       // this also wipes it
    outside.hidden = true;
    if (!saved) return view.show(null);
    const solved = answer?.R ? answer : null, here = { ...scene(saved.problem, solved ?? AS_LOGGED, frame), framing: frame3d, cloud: solved && cloud(solved), sure: solved?.status === 'answer' };
    outside.hidden = !(solved && beyond(here));
    view.show(outside.hidden ? here : { ...here, camera: null });
    if (!solved) return;
    const ctx = joints.getContext('2d'), line = facing(placesAt(saved.problem, solved, frame), solved.R, solved.t).map(X => pixelOf(solved.lens, solved.R, solved.t, X));
    const scale = joints.width / wide, thin = 2.4 * wide / joints.clientWidth;
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.lineJoin = ctx.lineCap = 'round';
    for (const [color, more] of [['rgba(20, 10, 6, .65)', 2.2], [INK[solved.status], 1]]) {
      ctx.strokeStyle = ctx.fillStyle = color; ctx.lineWidth = thin * more;
      ctx.beginPath(); line.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke();
      for (const [x, y] of line.slice(1, 4)) { ctx.beginPath(); ctx.arc(x, y, thin * (1.4 + more), 0, 7); ctx.fill(); }
    }
  }

  const remark = () => (chosen.remark ? ` ${chosen.remark}` : '');

  function showAnswer({ whole, used, problem }, { answer: got, seconds, trouble }, newest) {
    if (trouble) { console.warn(`The solver didn’t run: ${trouble}`); return giveUp(); }
    answer = got;
    result.classList.toggle('old', !newest);
    picture();
    const { headline: line, rows } = told(answer, saved.problem.size, { pictures: problem.frames.length, needed: saved.problem.rules.refuse.frames });
    say(line, rows, `Solved in ${Math.max(.01, seconds).toFixed(2)} seconds, in your browser, from ${used}.${whole ? ` ${compared(answer, saved.full)}` : ''}${remark()}`);
  }

  /** This browser can't run the solver. The answer from beforehand is there anyway. */
  function giveUp() {
    broken = true;
    go.disabled = much.disabled = true;
    result.classList.remove('old');
    if (!saved) return;
    much.value = much.max; tellLength();
    answer = saved.full;
    picture();
    const { headline: line, rows } = told(saved.full, saved.problem.size);
    say(line, rows, 'Your browser can’t run the solver, or it didn’t load. This is the answer I worked out beforehand, with the full tool.' + remark());
  }

  function tellLength() {
    const whole = +much.value >= +much.max;
    length.textContent = whole ? `all ${chosen.seconds} seconds` : `the first ${(+much.value).toFixed(1)} of ${chosen.seconds} seconds`;
    much.setAttribute('aria-valuetext', length.textContent);
    much.style.setProperty('--share', `${100 * (much.value - much.min) / (much.max - much.min)}%`);
  }

  // ---- solving

  const jobs = newestFirst(({ problem }) => {
    try {
      if (!worker) {
        worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module' });
        worker.onmessage = ({ data }) => jobs.done(data);
        worker.onerror = () => noWorker('the worker didn’t start');
      }
      worker.postMessage(problem);
    } catch (why) {
      noWorker(why);
    }
  }, showAnswer);

  /** The worker didn't start or took no job, whichever recording that was for: nothing will come from it. */
  function noWorker(why) {
    console.warn(`The solver didn’t run: ${why}`);
    worker?.terminate();
    worker = null;
    jobs.stop();
    giveUp();
  }

  function solve() {
    if (!saved || broken) return;
    const frames = Math.round(much.value * saved.problem.fps), whole = +much.value >= +much.max;
    if (!asked) say('Solving');
    else if (answer) result.classList.add('old');                // until the new one is there
    asked = true;
    film.preload = 'auto';
    jobs.ask({ tag: chosen.tag, whole, used: `${whole ? 'all' : 'the first'} ${(+much.value).toFixed(1)} seconds`, problem: whole ? saved.problem : part(saved.problem, 0, frames) });
  }

  // ---- choosing

  const credit = () => { by.textContent = `“${chosen.dataset.split('/')[1]}”, recorded by ${chosen.by}, ${chosen.license}`; };

  async function choose(entry) {
    jobs.forget();
    result.classList.remove('old');
    chosen = entry; saved = answer = null; asked = moved = false; frame = entry.still;
    picture();
    for (const b of picks.children) b.setAttribute('aria-pressed', b.dataset.tag === entry.tag);
    film.pause(); film.removeAttribute('src'); film.load();
    film.poster = `solve/${entry.tag}.jpg`;
    credit();
    Object.assign(much, { min: .5, max: entry.seconds, step: .1 });
    much.value = entry.seconds;
    go.disabled = much.disabled = true;
    tellLength(); say('Loading the recording');
    try {
      const got = await get(`solve/${entry.tag}.json`);
      if (chosen !== entry) return;
      saved = got;
    } catch {
      if (chosen === entry) say('The recording didn’t load. Check your connection, then choose it again.');
      return;
    }
    film.src = `solve/${entry.tag}.mp4`;
    const known = scene(saved.problem, saved.quick, frame), [x, y] = known.camera.place;
    frame3d = framing(known);
    view.face(Math.atan2(y, x) - 1.15);                         // from the side, so that neither stands in front of the other
    picture();
    if (broken) return giveUp();
    go.disabled = much.disabled = false;
    say(YET);
  }

  go.addEventListener('click', solve);
  much.addEventListener('input', () => {
    tellLength();
    if (!asked) return;
    solve();
    film.pause();
    if (film.readyState) { moved = true; film.currentTime = (Math.round(much.value * saved.problem.fps) - .5) / saved.problem.fps; }      // the last picture it gets
  });
  watch.addEventListener('click', () => {
    if (film.error) { credit(); film.load(); }                  // the last try failed, so start over
    if (film.paused) film.play().catch(() => {}); else film.pause();
  });
  film.addEventListener('error', () => {
    if (!film.getAttribute('src')) return;
    by.textContent = 'The video didn’t load. Check your connection, then press the button again.';
    watch.textContent = 'Play the recording';
  });
  film.addEventListener('play', () => { moved = true; });
  const show = time => { if (saved && moved) { frame = frameAt(time, saved.problem.fps, saved.problem.log.length); picture(); } };
  if ('requestVideoFrameCallback' in film) {
    const next = (_, { mediaTime }) => { show(mediaTime); film.requestVideoFrameCallback(next); };
    film.requestVideoFrameCallback(next);
  } else {
    for (const event of ['timeupdate', 'seeked']) film.addEventListener(event, () => show(film.currentTime));
  }
  new ResizeObserver(picture).observe(joints);
  for (const event of ['play', 'pause', 'emptied']) film.addEventListener(event, () => { watch.textContent = film.paused ? 'Play the recording' : 'Pause'; });

  // Nothing of this part loads until the visitor comes near it.
  new IntersectionObserver(async ([seen], observer) => {
    if (!seen.isIntersecting) return;
    observer.disconnect();
    try {
      list = await get('solve/index.json');
    } catch {
      return say('This part didn’t load. Reload the page to try again.');
    }
    picks.replaceChildren(...list.map(entry => {
      const button = Object.assign(document.createElement('button'), { type: 'button', className: 'pick' });
      const [title, does] = [entry.title, `${entry.does}, ${Math.round(entry.seconds)} s`].map((text, i) => Object.assign(document.createElement(i ? 'span' : 'b'), { textContent: text }));
      button.dataset.tag = entry.tag; button.append(title, ' ', does);
      button.addEventListener('click', () => choose(entry));
      return button;
    }));
    choose(list[0]);
  }, { rootMargin: '500px' }).observe(section);
}

if (typeof document !== 'undefined') start();
