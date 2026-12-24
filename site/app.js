// Two pictures of the same moment, each with the arm's outline as one camera would see it. Play moves both.

export const frameAt = (time, fps, count) => Math.min(count - 1, Math.max(0, Math.round(time * fps)));

/** An outline arrives as whole tenths of a pixel: the first point, then only the steps. */
export function unpacked(steps) {
  const line = [];
  for (let i = 0, x = 0, y = 0; i < steps.length; i += 2) line.push([(x += steps[i]) / 10, (y += steps[i + 1]) / 10]);
  return line;
}

export const verdict = guess => ({ A: 'You were right: it’s A.', B: 'It’s A, not B.' })[guess] ?? 'It’s A.';

/** The line under the plot. */
export function message({ trouble, finished, playing, loading, guess }) {
  if (trouble) return 'The recording didn’t load. Check your connection, then press play again.';
  if (finished) return verdict(guess);
  if (playing && loading) return 'Loading the recording, under 1 MB.';
  if (playing) return `${guess ? `You said ${guess}. ` : ''}Watch the elbow in the round window.`;
  return guess ? `You said ${guess}. Now press play and watch the elbow.` : 'Pick one, then press play and watch the elbow.';
}

const LENS = { x: 552, y: 88, r: 78, times: 3 };      // the magnifier, in the video's pixels: over the empty wall
const INK = { A: '#7fd0ff', B: '#ffb74a' };           // the two colors a step lighter, to show on a dark green arm
const TOP = 6.5;                                      // the plot's upper edge, in pixels of miss

function start() {
  const $ = id => document.getElementById(id);
  const [video, play, time, say, plot] = ['video', 'play', 'time', 'say', 'plot'].map($);
  const sides = [...document.querySelectorAll('.side')].map(el => ({
    name: el.dataset.camera, canvas: el.querySelector('canvas'), img: el.querySelector('img'),
    off: el.querySelector('.off'), button: el.querySelector('.guess') }));
  const state = { guess: null, loading: false, trouble: false, finished: false };
  let clip, outlines, frame = 0, seen = -1, moved = false, asked = false;

  const get = async url => {
    const answer = await fetch(url);
    if (!answer.ok) throw new Error(`${url}: ${answer.status}`);
    return answer.json();
  };

  // ---- drawing

  function trace(ctx, lines, color, width) {
    ctx.beginPath();
    for (const line of lines) {
      line.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    }
    ctx.lineJoin = 'round';
    ctx.strokeStyle = 'rgba(20, 10, 6, .6)'; ctx.lineWidth = width * 2.4; ctx.stroke();
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
  }

  function draw() {
    for (const { name, canvas, img } of sides) {
      const wide = canvas.clientWidth, sharp = Math.min(window.devicePixelRatio || 1, 2);
      const [w, h] = [Math.round(wide * sharp), Math.round(wide * sharp * clip.size[1] / clip.size[0])];
      if (canvas.width !== w || canvas.height !== h) Object.assign(canvas, { width: w, height: h });
      const ctx = canvas.getContext('2d'), scale = w / clip.size[0], thin = 1.7 * clip.size[0] / wide;
      const picture = moved ? video : img;
      const lines = (moved ? outlines[name][frame] : clip.outline[name]).map(unpacked);
      ctx.setTransform(scale, 0, 0, scale, 0, 0);
      ctx.drawImage(picture, 0, 0, ...clip.size);
      trace(ctx, lines, INK[name], thin);
      if (!moved) continue;
      const [x, y] = clip.elbow[frame], { x: X, y: Y, r, times } = LENS, small = r / times, far = Math.hypot(X - x, Y - y);
      ctx.strokeStyle = '#f3ecea'; ctx.lineWidth = thin * .8;
      ctx.beginPath(); ctx.arc(x, y, small, 0, 7); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x + (X - x) * small / far, y + (Y - y) * small / far);
      ctx.lineTo(X - (X - x) * r / far, Y - (Y - y) * r / far); ctx.stroke();
      ctx.save();
      ctx.beginPath(); ctx.arc(X, Y, r, 0, 7); ctx.clip();
      ctx.translate(X, Y); ctx.scale(times, times); ctx.translate(-x, -y);
      ctx.drawImage(picture, 0, 0, ...clip.size);
      trace(ctx, lines, INK[name], thin * 1.5 / times);
      ctx.restore();
      ctx.lineWidth = thin * 1.5; ctx.beginPath(); ctx.arc(X, Y, r, 0, 7); ctx.stroke();
    }
  }

  const share = i => `${100 * i / (clip.frames - 1)}%`;

  function drawPlot() {
    const last = clip.frames - 1, y = v => TOP - v;
    const lines = sides.map(({ name }) => `<polyline class="line" stroke="var(--${name.toLowerCase()})" points="${clip[name].line.map((v, i) => `${i},${y(v)}`).join(' ')}"/>`);
    $('lines').setAttribute('viewBox', `0 0 ${last} ${TOP}`);
    $('lines').innerHTML = `<defs><clipPath id="past"><rect x="-1" y="-1" width="0" height="${TOP + 2}"/></clipPath></defs>`
      + [0, 2, 4, 6].map(v => `<line class="grid" x1="0" x2="${last}" y1="${y(v)}" y2="${y(v)}"/>`).join('')
      + `<line class="mark" x1="${clip.still}" x2="${clip.still}" y1="0" y2="${TOP}"/><g clip-path="url(#past)">${lines.join('')}</g>`;
    for (const v of [0, 2, 4, 6]) {
      const tick = Object.assign(document.createElement('span'), { className: 'tick', textContent: v });
      tick.style.top = `${100 * y(v) / TOP}%`;
      plot.append(tick);
    }
    $('first').style.left = `calc(${share(clip.still)} + .3rem)`;
    $('first').hidden = false;
    time.max = last; time.value = clip.still;
  }

  function point(i) {
    $('head').hidden = false; $('head').style.left = share(i);
    time.value = i;
  }

  /** Everything that depends on the moment shown. */
  function show(i) {
    frame = i; moved = true; seen = Math.max(seen, i);
    draw();
    if (!video.seeking) point(i);                       // else the visitor has already moved on
    document.querySelector('#past rect').setAttribute('width', seen + 1);
    const now = sides.map(({ name, off }) => {
      off.hidden = false;
      return [name, off.querySelector('b').textContent = clip[name].line[i].toFixed(1)];
    });
    time.setAttribute('aria-valuetext', `${(i / clip.fps).toFixed(1)} seconds. ${now.map(([n, v]) => `${n} is ${v} pixels off`).join(', ')}`);
    state.trouble = false;
    if (i === clip.frames - 1) finish();
    tell();
  }

  function finish() {
    state.finished = true;
    for (const { button } of sides) button.disabled = true;
    $('answer').hidden = false;
  }

  function drawAbove() {
    // centimeters, the arm's base at 0 0, up on the page is away from the cameras
    const all = [[-12, -12], [12, 12]], at = ([x, y]) => [100 * x, -100 * y], line = p => p.map(q => q.map(v => v.toFixed(1)).join(',')).join(' ');
    const cone = name => {
      const { place, ahead, focal_px } = clip[name], half = Math.atan(clip.size[0] / 2 / focal_px), [x, y] = at(place);
      const edge = turn => {
        const a = Math.atan2(-ahead[1], ahead[0]) + turn, far = (100 * Math.hypot(...place) + 14) / Math.cos(half);
        const end = [x + far * Math.cos(a), y + far * Math.sin(a)];
        all.push([x - 12, y + 6], end);
        return end;
      };
      const color = `var(--${name.toLowerCase()})`;
      return `<polygon points="${line([[x, y], edge(-half), edge(half)])}" fill="${color}" fill-opacity=".1"/>`
        + `<polyline points="${line([edge(-half), [x, y], edge(half)])}" fill="none" stroke="${color}" stroke-width="1" stroke-linejoin="round"/>`
        + `<circle cx="${x}" cy="${y}" r="2.4" fill="${color}"/><text x="${x + (name === 'A' ? 4.5 : -3.6)}" y="${y + (name === 'A' ? -2.5 : 2)}" text-anchor="${name === 'A' ? 'start' : 'end'}">${name}</text>`;
    };
    const cones = cone('B') + cone('A'), [left, top] = [0, 1].map(k => Math.min(...all.map(p => p[k])) - 1);
    const [right, bottom] = [0, 1].map(k => Math.max(...all.map(p => p[k])) + 1);
    $('above').setAttribute('viewBox', [left, top, right - left, bottom - top].map(v => v.toFixed(1)).join(' '));
    $('above').innerHTML = cones
      + `<polyline points="${line([[0, 0], ...clip.arm_from_above.map(at)])}" fill="none" stroke="var(--table)" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>`
      + `<rect x="-4.5" y="-4.5" width="9" height="9" rx="1" fill="var(--table)"/><text x="8" y="-3">Arm</text>`;
  }

  // ---- playing

  /** The picture and the outline always belong to the same frame: draw only when the video says which one it shows.
   *  The video also reports its first frame when it has merely loaded. That one isn't shown: nobody asked for it. */
  const onPicture = 'requestVideoFrameCallback' in HTMLVideoElement.prototype
    ? () => { const next = (_, { mediaTime }) => { if (asked) show(frameAt(mediaTime, clip.fps, clip.frames)); video.requestVideoFrameCallback(next); }; video.requestVideoFrameCallback(next); }
    : () => {
      const next = () => { if (asked && video.readyState > 1) show(frameAt(video.currentTime, clip.fps, clip.frames)); if (!video.paused) requestAnimationFrame(next); };
      video.addEventListener('playing', next); video.addEventListener('seeked', next);
    };

  /** The button and the line under the plot, from what the video is doing right now. */
  function tell() {
    const playing = !video.paused, line = message({ ...state, playing });
    play.textContent = !outlines || (playing && state.loading) ? 'Loading' : playing ? 'Pause' : video.ended ? 'Play again' : 'Play';
    if (say.textContent !== line) say.textContent = line;               // a screen reader reads out every change
  }

  function fail() {
    state.trouble = true;
    video.pause();
    tell();
  }

  // Straight from the click to play(): some phones load nothing until then, and refuse a play() that comes later.
  play.addEventListener('click', () => {
    if (!video.paused) return video.pause();
    asked = true; state.trouble = false;
    if (video.error) video.load();
    video.play().catch(why => { if (why.name !== 'AbortError') fail(); });        // AbortError: paused before it got going
    tell();
  });
  video.addEventListener('error', () => { if (asked) fail(); });
  video.addEventListener('waiting', () => { state.loading = true; });
  for (const event of ['playing', 'pause']) video.addEventListener(event, () => { state.loading = false; });
  video.addEventListener('playing', () => { state.trouble = false; });
  for (const event of ['play', 'waiting', 'playing', 'pause', 'seeking', 'ended']) video.addEventListener(event, tell);
  video.addEventListener('ended', () => show(clip.frames - 1));

  function go(i) {
    const to = Math.min(clip.frames - 1, Math.max(0, i));
    asked = true;
    video.pause();
    if (video.error) video.load();
    video.currentTime = (to + .5) / clip.fps;
    point(to);
  }
  time.addEventListener('input', () => go(+time.value));

  // A mouse goes there at once. A finger may only be scrolling past: it counts when it taps or moves sideways.
  let press = null;
  const goTo = e => { const box = plot.getBoundingClientRect(); go(Math.round((e.clientX - box.left) / box.width * (clip.frames - 1))); };
  plot.addEventListener('pointerdown', e => {
    if (!outlines || !e.isPrimary) return;
    plot.setPointerCapture(e.pointerId);
    press = { x: e.clientX, y: e.clientY, counts: e.pointerType === 'mouse' };
    if (press.counts) goTo(e);
  });
  plot.addEventListener('pointermove', e => {
    if (!press || !e.isPrimary) return;
    const [across, down] = [Math.abs(e.clientX - press.x), Math.abs(e.clientY - press.y)];
    press.counts ||= across > 6 && across > down;
    if (press.counts) goTo(e);
  });
  plot.addEventListener('pointerup', e => { if (press && e.isPrimary) { if (!press.counts) goTo(e); press = null; } });
  plot.addEventListener('pointercancel', () => { press = null; });

  for (const { name, button } of sides) {
    button.addEventListener('click', () => {
      state.guess = name;
      for (const s of sides) s.button.setAttribute('aria-pressed', s.name === name);
      tell();
    });
  }

  // ---- first picture, then the rest

  (async () => {
    [clip] = await Promise.all([get('clip/dice2.json'), ...sides.map(s => s.img.decode())]);
    for (const el of document.querySelectorAll('[data-number]')) el.textContent = clip.numbers[el.dataset.number];
    drawPlot(); drawAbove(); draw(); onPicture();
    new ResizeObserver(draw).observe(sides[0].canvas);
    for (const { button } of sides) button.disabled = false;
    tell();
    outlines = await get('clip/dice2-outlines.json');
    play.disabled = time.disabled = false;
    tell();
    video.preload = 'auto';                           // only a hint: pressing play works without it
  })().catch(() => { say.textContent = 'The page didn’t load completely. Reload it to try again.'; });
}

if (typeof document !== 'undefined') start();
