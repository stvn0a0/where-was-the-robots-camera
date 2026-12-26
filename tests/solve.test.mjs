// The part of the page where a visitor solves a recording, with the real solver.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { beyond, cloud, framing, scene } from '../site/room.js';
import { across, compared, newestFirst, part, told } from '../site/solve.js';
import load from '../site/solver/solver.js';

const read = tag => JSON.parse(readFileSync(new URL(`../site/solve/${tag}.json`, import.meta.url), 'utf8'));
const solver = await load(), solved = problem => JSON.parse(solver.solve(JSON.stringify(problem)));
const dice2 = read('dice2');

test('part keeps the log and drops only pictures', () => {
  const some = part(dice2.problem, 30, 90);
  assert.equal(some.log, dice2.problem.log);
  assert.deepEqual(some.frames, dice2.problem.frames.filter(f => f >= 30 && f < 90));
  for (const key of ['xy', 'sigma', 'seen']) assert.deepEqual(some[key], dice2.problem[key].slice(30, 90), key);
  assert.equal(dice2.problem.frames.length, 280);
});

test('the browser gives the saved answer', () => {
  const now = solved(dice2.problem);
  assert.equal(now.status, 'answer');
  now.camera_arm.forEach((x, i) => assert.ok(Math.abs(x - dice2.quick.camera_arm[i]) < 1e-6));
});

test('less of the recording gives a wider range, and in the end "cannot tell"', () => {
  const [all, half, little] = [280, 140, 80].map(n => solved(part(dice2.problem, 0, n)));
  assert.deepEqual([all.status, half.status, little.status], ['answer', 'answer', 'cannot tell']);
  assert.ok(all.width_cm < half.width_cm && half.width_cm < little.width_cm);
  assert.match(told(little, dice2.problem.size).headline, /^Cannot tell: the arm barely moves/);
  const none = solved(part(dice2.problem, 0, 20));
  assert.match(told(none, dice2.problem.size).headline, /^Cannot tell: too little of the arm is visible/);
  assert.equal(told(none, dice2.problem.size, { pictures: 20, needed: 40 }).headline, 'Cannot tell: 20 pictures are too few. The solver needs at least 40.');
  assert.match(told(none, dice2.problem.size, { pictures: 60, needed: 40 }).headline, /too little of the arm is visible/);
  assert.deepEqual(told(none, dice2.problem.size).rows, []);
});

test('told names every number’s unit and range', () => {
  const { headline, rows } = told(dice2.quick, dice2.problem.size);
  assert.equal(headline, 'The camera stood 60 cm from the arm’s base, give or take 4 cm.');
  assert.deepEqual(rows.map(r => r.name), ['Camera’s distance', 'Lens', 'Video', 'Base, turning', 'Shoulder', 'Elbow', 'Wrist, bending', 'Wrist, turning']);
  assert.deepEqual(rows[0], { name: 'Camera’s distance', value: '59.7 cm from the arm’s base', range: 'within 3.6 cm of there' });
  assert.deepEqual(rows[1], { name: 'Lens', value: 'sees 69° across', range: '65° to 73°' });
  assert.deepEqual(rows[2], { name: 'Video', value: '41 ms behind the log', range: '34 to 48 ms' });
  assert.deepEqual(rows[5], { name: 'Elbow', value: 'log is off by −9.8°', range: '−10.6° to −9.0°' });
  for (const r of rows) assert.ok(/cm|°|ms/.test(r.value) && /cm|°|ms/.test(r.range), r.name);
});

// The command for somebody's own recording has to say the same: tests/test_my_recording.py has the same list.
test('how much a lens sees counts its bend', () => {
  for (const [focal, k1, wide, degrees] of [[448.72284, 0, 640, 70.99], [448.72284, .07970251, 640, 69.00], [500, -.2, 640, 70.92], [1500, .3, 1920, 60.33], [300, -.5, 640, 115.99]])
    assert.ok(Math.abs(across(focal, k1, wide) - degrees) < .01, `${focal} ${k1}: ${across(focal, k1, wide)}`);
  const straight = { ...dice2.quick, lens: { ...dice2.quick.lens, k1: 0 }, ranges: { ...dice2.quick.ranges, k1: [0, 0] } };
  assert.deepEqual(told(straight, dice2.problem.size).rows[1], { name: 'Lens', value: 'sees 71° across', range: '68° to 74°' });
});

test('a video ahead of the log is said that way round', () => {
  const early = { ...dice2.quick, delay_ms: -12.4, ranges: { ...dice2.quick.ranges, delay_ms: [-20, -4.6] } };
  assert.deepEqual(told(early, [640, 480]).rows[2], { name: 'Video', value: '12 ms ahead of the log', range: '5 to 20 ms' });
  const either = { ...dice2.quick, delay_ms: 3, ranges: { ...dice2.quick.ranges, delay_ms: [-4, 10] } };
  assert.deepEqual(told(either, [640, 480]).rows[2], { name: 'Video', value: '3 ms behind the log', range: '4 ms ahead to 10 ms behind' });
});

test('the page says how the full tool differs from the browser', () => {
  assert.match(compared(dice2.quick, dice2.full), /0\.3 cm from this one/);
  const { quick, full } = read('r04');
  assert.match(compared(quick, full), /also says “cannot tell”, and that the camera could be 8 cm away/);
  const gray = read('r03');
  assert.match(compared(gray.quick, gray.full), /could be 46 cm away/);                 // the browser says 38
  assert.match(compared(dice2.quick, full), /says “cannot tell” here/);
  assert.match(compared(quick, dice2.full), /gives an answer here/);
});

test('an old answer never replaces a newer one', () => {
  const sent = [], shown = [], { ask, done, forget } = newestFirst(job => sent.push(job), (job, answer) => shown.push([job.id, answer]));
  ask({ id: 1, tag: 'green' }); ask({ id: 2, tag: 'green' }); ask({ id: 3, tag: 'green' });
  assert.deepEqual(sent.map(j => j.id), [1]);                    // one at a time
  done('one');
  assert.deepEqual(sent.map(j => j.id), [1, 3]);                 // the second is skipped: a newer one is waiting
  assert.deepEqual(shown, [[1, 'one']]);                         // the same recording, so it may be shown on the way
  ask({ id: 4, tag: 'black' });
  done('three');                                                 // belongs to a recording that isn't on the page any more
  done('four');
  assert.deepEqual(shown, [[1, 'one'], [4, 'four']]);
  ask({ id: 5, tag: 'black' }); forget(); done('five');
  assert.deepEqual(shown.length, 2);
  ask({ id: 6, tag: 'white' }); done('six');
  assert.deepEqual(shown.at(-1), [6, 'six']);
});

test('an answer on its way is never shown after the recording was chosen again', () => {
  const shown = [], { ask, done, forget } = newestFirst(() => {}, job => shown.push(job.id));
  ask({ id: 1, tag: 'green' }); forget(); ask({ id: 2, tag: 'green' });
  done('one');
  assert.deepEqual(shown, []);
  done('two');
  assert.deepEqual(shown, [2]);
});

test('after the worker failed, nothing it was asked holds up the next job', () => {
  const sent = [], shown = [], { ask, done, stop } = newestFirst(job => sent.push(job.id), job => shown.push(job.id));
  ask({ id: 1, tag: 'green' }); ask({ id: 2, tag: 'green' }); stop();
  ask({ id: 3, tag: 'green' });
  assert.deepEqual(sent, [1, 3]);
  done('three');
  assert.deepEqual(shown, [3]);
});

test('a job that can’t even be handed over is not waited for', () => {
  let fails = true;
  const sent = [], shown = [], jobs = newestFirst(job => { if (fails) jobs.stop(); else sent.push(job.id); }, job => shown.push(job.id));
  jobs.ask({ id: 1, tag: 'green' });
  fails = false;
  jobs.ask({ id: 2, tag: 'green' }); jobs.ask({ id: 3, tag: 'green' });
  fails = true;
  jobs.done('two');                                              // the third fails while the second's answer comes in
  assert.deepEqual([sent, shown], [[2], []]);
});

test('the room says when the camera could be far outside of it', () => {
  const { problem, quick } = read('r03'), frame = framing(scene(problem, quick, 125));
  const out = answer => beyond({ ...scene(problem, answer, 125), framing: frame, cloud: cloud(answer) });
  assert.equal(out(quick), false);
  const far = solved(part(problem, 0, 190));
  assert.ok(far.width_cm > 300, `${far.width_cm}`);
  assert.equal(out(far), true);
  for (const tag of ['dice2', 'r06', 'r08', 'r04']) {
    const { problem, quick } = read(tag), room = scene(problem, quick, 40);
    assert.equal(beyond({ ...room, cloud: cloud(quick) }), false, tag);
  }
});
