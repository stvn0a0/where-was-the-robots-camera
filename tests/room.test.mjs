// The 3D view and the drawn joints, against the solver's own numbers.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { pixelOf, placesAt } from '../site/arm.js';
import { cloud, inside, looking, scene, surface } from '../site/room.js';

const at = path => new URL(`../${path}`, import.meta.url), file = path => fileURLToPath(at(path));
const read = tag => JSON.parse(readFileSync(at(`site/solve/${tag}.json`), 'utf8'));
const python = file('.venv/Scripts/python.exe'), skip = existsSync(python) ? false : 'needs Python with this project installed';
const near = (a, b, off, what) => a.forEach((x, i) => assert.ok(Math.abs(x - b[i]) < off, `${what}: ${a} and ${b}`));
const length = v => Math.hypot(...v);

test('a point seen from the solved camera lands where the solver puts it', { skip }, () => {
  for (const [tag, frames] of [['dice2', [0, 1, 50, 170, 279]], ['r08', [0, 250, 745]]]) {
    const { problem, quick } = read(tag), theirs = JSON.parse(execFileSync(python, [file('tests/drawn_for_page.py'), tag, ...frames], { encoding: 'utf8' }));
    frames.forEach((frame, n) => {
      const places = placesAt(problem, quick, frame), room = scene(problem, quick, frame);
      places.forEach((X, k) => {
        near(X, theirs.places[n][k], 1e-9, `${tag} ${frame}, place of point ${k}`);
        near(pixelOf(quick.lens, quick.R, quick.t, X), theirs.pixels[n][k], 1e-6, `${tag} ${frame}, pixel of point ${k}`);
        const { R, place } = room.camera, t = R.map(row => -row.reduce((s, r, i) => s + r * place[i], 0));
        near(pixelOf(quick.lens, R, t, room.points[k]), theirs.pixels[n][k], 1e-6, `${tag} ${frame}, point ${k} in the room`);
      });
      near(room.camera.place, quick.camera_arm, 1e-9, 'the camera in the room');
    });
  }
});

test('the cloud holds 95% of draws from the answer’s spread', () => {
  let seed = 7;
  const even = () => { seed = (seed * 48271) % 2147483647; return seed / 2147483647; };
  const normal = () => Math.sqrt(-2 * Math.log(even())) * Math.cos(2 * Math.PI * even());
  for (const tag of ['dice2', 'r04']) {
    const { quick } = read(tag), { root } = cloud(quick);
    let held = 0;
    for (let n = 0; n < 40000; n++) {
      const z = [normal(), normal(), normal()];
      held += inside(root, root.map(row => row.reduce((s, r, i) => s + r * z[i], 0)));
    }
    assert.ok(Math.abs(held / 40000 - .95) < .01, `${tag}: ${held / 40000}`);
  }
});

test('the cloud reaches as far as the answer says', () => {
  for (const tag of ['dice2', 'r06', 'r08', 'r04', 'r03']) {
    const { quick } = read(tag), far = Math.max(...surface(cloud(quick), 60).flat().map(X => 100 * length(X.map((x, i) => x - quick.camera_arm[i]))));
    assert.ok(Math.abs(far / quick.width_cm - 1) < .01, `${tag}: ${far} and ${quick.width_cm}`);
  }
});

test('from every side, the arm and the camera are in the picture', () => {
  for (const tag of ['dice2', 'r06', 'r08', 'r04', 'r03']) {
    const { problem, quick } = read(tag), room = scene(problem, quick, 40);
    for (let turn = 0; turn < 6.3; turn += .3) for (const tilt of [.05, .6, 1.4]) {
      const see = looking(room, { turn, tilt }, 400, 300);
      for (const X of [...room.points, room.camera.place, [0, 0, 0]]) {
        const [x, y, away] = see(X);
        assert.ok(away > 0 && x > 0 && x < 400 && y > 0 && y < 300, `${tag}, turn ${turn}, tilt ${tilt}: ${x}, ${y}`);
      }
    }
  }
});
