// The arm, the camera and the cloud of places where the camera may have stood, in 3D on a plain canvas.
import { apply, cross, dot, flipped, minus, placesAt, plus, rad, spine, times, turned } from './arm.js';

const REACH = Math.sqrt(7.815);        // 95% of a normal spread in three directions lies within this many deviations
const unit = v => v.map(x => x / Math.hypot(...v));

/** Everything in one frame of reference: the one the arm's log uses, in which the answer's camera and its range are told. */
export function scene(problem, answer, frame) {
  const { arm, convention } = problem, joint = arm.joints[0], pivot = joint.position;
  const T = turned(apply(joint.rotation, joint.axis), rad(arm.conventions[convention].sign[0] * answer.zeros_deg[0]));
  const moved = X => plus(pivot, apply(T, minus(X, pivot))), points = placesAt(problem, answer, frame).map(moved);
  const camera = answer.R && { place: moved(apply(flipped(answer.R), answer.t).map(x => -x)), R: times(answer.R, flipped(T)), lens: answer.lens };
  return { points, camera };
}

/** The spread of the answer's camera. `root` turns three plain dice rolls into one draw from it (Cholesky). */
export function cloud({ camera_arm: middle, camera_cov: S }) {
  const a = Math.sqrt(S[0][0]), b = S[1][0] / a, c = S[2][0] / a, d = Math.sqrt(S[1][1] - b * b), e = (S[2][1] - b * c) / d;
  return { middle, root: [[a, 0, 0], [b, d, 0], [c, e, Math.sqrt(S[2][2] - c * c - e * e)]] };
}

/** Does the 95% region hold a place this far from its middle? */
export function inside([[a], [b, d], [c, e, f]], [x, y, z]) {
  const u = x / a, v = (y - b * u) / d;
  return Math.hypot(u, v, (z - c * u - e * v) / f) <= REACH;
}

/** The region's skin, as rings. */
export function surface({ middle, root }, fine = 24) {
  return Array.from({ length: fine + 1 }, (_, i) => Array.from({ length: 2 * fine + 1 }, (_, j) => {
    const down = Math.PI * i / fine, around = Math.PI * j / fine;
    return plus(middle, apply(root, [Math.sin(down) * Math.cos(around), Math.sin(down) * Math.sin(around), Math.cos(down)].map(x => REACH * x)));
  }));
}

/** What has to fit into the picture. Taken once for a recording, so that nothing jumps while the answer changes. */
export function framing({ points, camera }) {
  const all = [...points, [0, 0, 0], ...(camera ? [camera.place] : [])], middle = [0, 1, 2].map(i => (Math.min(...all.map(X => X[i])) + Math.max(...all.map(X => X[i]))) / 2);
  return { middle, radius: Math.max(...all.map(X => Math.hypot(...minus(X, middle)))) };
}

/** Could the camera be so far away that the picture would show nothing useful? Then it's better to say so.
 *  Counted in radii of the framed ball, so that walking around never changes it. The viewer stands at 3.4. */
export function beyond(room) {
  const { middle, radius } = room.framing ?? framing(room), far = X => Math.hypot(...minus(X, middle)) / radius;
  return far(room.camera.place) > 1.5 || !!room.cloud && surface(room.cloud, 8).flat().some(X => far(X) > 3);
}

/** From a place to [x, y, distance from the viewer], for a viewer who has walked around by `turn` and up by `tilt`. */
export function looking(room, { turn, tilt }, wide, high) {
  const { middle, radius } = room.framing ?? framing(room), far = 3.4 * radius;
  const back = [Math.cos(tilt) * Math.cos(turn), Math.cos(tilt) * Math.sin(turn), Math.sin(tilt)], right = unit(cross([0, 0, 1], back)), up = cross(back, right);
  const zoom = .94 * Math.min(wide, high) / 2 * Math.sqrt(far * far - radius * radius) / radius;
  return X => {
    const Y = minus(X, middle), away = far - dot(Y, back);
    return [wide / 2 + zoom * dot(Y, right) / away, high / 2 - zoom * dot(Y, up) / away, away, zoom / away];
  };
}

/** The outer line around points on the page. */
function hull(points) {
  const sorted = [...points].sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  const half = list => list.reduce((line, p) => {
    while (line.length > 1) {
      const [[a, b], [c, d]] = line.slice(-2);
      if ((c - a) * (p[1] - b) - (d - b) * (p[0] - a) > 0) break;
      line.pop();
    }
    return [...line, p];
  }, []);
  return [...half(sorted).slice(0, -1), ...half(sorted.reverse()).slice(0, -1)];
}

export function draw(ctx, room, view, wide, high, ink) {
  const see = looking(room, view, wide, high), { middle, radius } = room.framing ?? framing(room);
  const path = (places, close) => {
    ctx.beginPath();
    places.map(see).forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    if (close) ctx.closePath();
  };
  const line = (places, color, width) => { path(places); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke(); };
  const flat = ([x, y]) => [x, y, 0];
  ctx.clearRect(0, 0, wide, high);
  ctx.lineCap = ctx.lineJoin = 'round';

  // the table, in squares of 10 cm
  const [left, front] = middle.map(x => 10 * Math.round(x * 10) / 100), size = Math.ceil(radius * 11) / 10;
  for (let k = -size; k <= size + .01; k += .1) {
    line([[left + k, front - size, 0], [left + k, front + size, 0]], ink.grid, 1);
    line([[left - size, front + k, 0], [left + size, front + k, 0]], ink.grid, 1);
  }

  const arm = spine(room.points), thick = [.06, .044, .038, .028];
  const limbs = (places, color, more = 0) => places.slice(1).forEach((to, i) => line([places[i], to], color, more + thick[i] * see(to)[3]));
  const drawArm = () => {
    limbs(arm, ink.edge, 3);
    limbs(arm, ink.arm);
    for (const X of arm.slice(1, 4)) { const [x, y, , near] = see(X); ctx.beginPath(); ctx.arc(x, y, .011 * near, 0, 7); ctx.fillStyle = ink.edge; ctx.fill(); }
  };
  ctx.globalAlpha = .45;
  limbs(arm.map(flat), ink.edge);
  ctx.globalAlpha = 1;
  if (!room.camera) return drawArm();

  const { place, R, lens } = room.camera, back = flipped(R), ahead = back.map(row => row[2]);
  const corners = depth => [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([i, j]) => plus(place, apply(back, [i * lens.size[0] / 2 / lens.focal_px * depth, j * lens.size[1] / 2 / lens.focal_px * depth, depth])));
  const drawCamera = () => {
    const skin = surface(room.cloud), seen = hull(skin.flat().map(see)), far = corners(.5 * Math.max(.1, dot(minus(arm[1], place), ahead)));
    line([place, flat(place)], ink.quiet, 1.2);
    ctx.globalAlpha = .1; path([place, ...far.slice(0, 2)], true); ctx.fillStyle = ink.camera; ctx.fill();
    for (let i = 0; i < 4; i++) { ctx.globalAlpha = .1; path([place, far[i], far[(i + 1) % 4]], true); ctx.fill(); ctx.globalAlpha = .5; line([place, far[i]], ink.camera, 1); }
    line([...far, far[0]], ink.camera, 1);
    ctx.globalAlpha = .28; ctx.beginPath(); seen.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath(); ctx.fill();
    ctx.globalAlpha = .9; ctx.strokeStyle = ink.camera; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.globalAlpha = 1;
    const body = corners(.045);
    path([...body], true); ctx.fillStyle = ink.edge; ctx.fill(); line([...body, body[0]], ink.paper, 2);
    for (const X of body) line([place, X], ink.paper, 2);
  };
  // whatever is farther away comes first
  const [one, two] = see(place)[2] > see(arm[2])[2] ? [drawCamera, drawArm] : [drawArm, drawCamera];
  one(); two();
}

/** Puts the view on a canvas: drag it or use the arrow keys to walk around. Returns the function that shows a scene. */
export function room(canvas) {
  let shown = null, view = { turn: 0, tilt: .42 }, press = null;
  const css = getComputedStyle(document.documentElement), color = name => css.getPropertyValue(name).trim();
  const again = () => {
    if (!shown || !canvas.clientWidth) return;
    const sharp = Math.min(window.devicePixelRatio || 1, 2), [wide, high] = [canvas.clientWidth, canvas.clientHeight];
    if (canvas.width !== Math.round(wide * sharp)) Object.assign(canvas, { width: Math.round(wide * sharp), height: Math.round(high * sharp) });
    const ctx = canvas.getContext('2d');
    ctx.setTransform(sharp, 0, 0, sharp, 0, 0);
    draw(ctx, shown, view, wide, high, { grid: color('--wall-dim'), arm: color('--table'), edge: color('--door'), paper: color('--paper'), quiet: color('--quiet'), camera: color(shown.sure === false ? '--b' : '--a') });
  };
  const walk = (turn, up) => { view = { turn: view.turn + turn, tilt: Math.min(1.45, Math.max(.03, view.tilt + up)) }; again(); };
  canvas.addEventListener('pointerdown', e => { press = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', e => {
    if (!press) return;
    walk((press[0] - e.clientX) / 140, (e.clientY - press[1]) / 180);
    press = [e.clientX, e.clientY];
  });
  for (const over of ['pointerup', 'pointercancel']) canvas.addEventListener(over, () => { press = null; });
  canvas.addEventListener('keydown', e => {
    const way = { ArrowLeft: [-.15, 0], ArrowRight: [.15, 0], ArrowUp: [0, .1], ArrowDown: [0, -.1] }[e.key];
    if (way) { e.preventDefault(); walk(...way); }
  });
  new ResizeObserver(again).observe(canvas);
  return { show(scene) { shown = scene; again(); }, face(turn) { view = { turn, tilt: .42 }; again(); } };
}
