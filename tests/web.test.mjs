// The browser build of the solver against the command-line one. Skipped where it hasn't been built:
//   see "In the browser" in cpp/CMakeLists.txt
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import test from 'node:test';

const HERE = new URL('..', import.meta.url), at = (path) => new URL(path, HERE);
const BUILT = existsSync(at('cpp/build-web/solver.mjs')) && existsSync(at('cpp/build/armcam-solve.exe'));
const skip = BUILT ? false : 'the browser build isn’t here';
const { fileURLToPath } = await import('node:url');
const file = (path) => fileURLToPath(at(path));

if (BUILT) execFileSync(file('.venv/Scripts/python.exe'), [file('tests/problems_for_web.py'), file('runs/problems')], { stdio: 'inherit' });
const problems = BUILT ? readdirSync(at('runs/problems')).map((name) => [name, readFileSync(at(`runs/problems/${name}`), 'utf8')]) : [];
const fresh = async () => (await import(at('cpp/build-web/solver.mjs'))).default();
const inBrowser = (solver, text) => JSON.parse(solver.solve(text));
const onCommandLine = (text) => JSON.parse(spawnSync(file('cpp/build/armcam-solve.exe'), ['-'], { input: text, maxBuffer: 1e8 }).stdout);

function close(a, b, where = 'answer') {
  if (typeof a === 'number' && typeof b === 'number') return assert.ok(Math.abs(a - b) <= 1e-6 * Math.max(1, Math.abs(a)), `${where}: ${a} and ${b}`);
  if (a === null || typeof a !== 'object') return assert.equal(b, a, where);
  assert.deepEqual(Object.keys(b), Object.keys(a), where);
  for (const key of Object.keys(a)) close(a[key], b[key], `${where}.${key}`);
}

test('the browser build gives the command-line numbers', { skip }, async () => {
  assert.equal(problems.length, 9);
  const solver = await fresh();
  for (const [name, text] of problems) close(onCommandLine(text), inBrowser(solver, text), name);
});

test('two solves in a row match two fresh ones', { skip }, async () => {
  const [[, one], [, two]] = problems, both = await fresh();
  const inARow = [inBrowser(both, one), inBrowser(both, two), inBrowser(both, one)];
  assert.deepEqual(inARow, [inBrowser(await fresh(), one), inBrowser(await fresh(), two), inARow[0]]);
});

test('a broken problem gives a message, not a crash', { skip }, async () => {
  const solver = await fresh(), good = problems[0][1];
  for (const broken of ['', '{', '[]', '{}', JSON.stringify({ ...JSON.parse(good), fps: 0 }), JSON.stringify({ ...JSON.parse(good), xy: 'no' })]) {
    const answer = inBrowser(solver, broken);
    assert.equal(typeof answer.error, 'string', broken.slice(0, 40));
    assert.deepEqual(answer, onCommandLine(broken));
  }
  close(onCommandLine(good), inBrowser(solver, good), 'after the broken ones');
});

test('five thousand frames fit, and the next recording still works', { skip }, async () => {
  const [, text] = problems.find(([name]) => name.startsWith('dice2')), p = JSON.parse(text), solver = await fresh();
  const last = p.log.length - 1, row = Array.from({ length: 5000 }, (_, i) => Math.min(i % (2 * last), 2 * last - i % (2 * last)));      // the same movement, back and forth
  const of = (r) => Math.min(r, p.frames.length - 1), long = JSON.stringify({ ...p, frames: row.map((_, i) => i), log: row.map((r) => p.log[r]),
    xy: row.map((r) => p.xy[of(r)]), sigma: row.map((r) => p.sigma[of(r)]), seen: row.map((r) => p.seen[of(r)]) });
  const began = performance.now(), answer = inBrowser(solver, long), seconds = (performance.now() - began) / 1000;
  console.log(`5,000 frames, ${(long.length / 1e6).toFixed(1)} MB of text: ${seconds.toFixed(1)} s`);
  assert.ok(seconds < 30);
  close(onCommandLine(long), answer, 'long');
  close(onCommandLine(text), inBrowser(solver, text), 'the one after');
});

test('small enough', { skip }, () => {
  const size = statSync(at('cpp/build-web/solver.wasm')).size;
  console.log(`solver.wasm: ${Math.round(size / 1000)} KB`);
  assert.ok(size < 1e6);
});

test('the page has the solver that was built last', { skip }, () => {
  for (const [built, onPage] of [['solver.wasm', 'solver.wasm'], ['solver.mjs', 'solver.js']]) {
    const [one, two] = [`cpp/build-web/${built}`, `site/solver/${onPage}`].map((path) => readFileSync(at(path), 'latin1').replaceAll('\r\n', '\n'));      // git may change line ends
    assert.ok(one === two, `copy cpp/build-web/${built} to site/solver/${onPage}`);
  }
});
