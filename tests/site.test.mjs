import test from 'node:test';
import assert from 'node:assert/strict';
import { frameAt, message, unpacked, verdict } from '../site/app.js';

test('outline for a video time picks the nearest frame', () => assert.equal(frameAt(1.02, 30, 280), 31));
test('time past the end stays on the last frame', () => assert.equal(frameAt(99, 30, 280), 279));
test('a time before the start is the first frame', () => assert.equal(frameAt(-1, 30, 280), 0));

test('an outline is stored as steps of a tenth of a pixel', () =>
  assert.deepEqual(unpacked([1000, 505, 5, -10, 0, 20]), [[100, 50.5], [100.5, 49.5], [100.5, 51.5]]));

test('the verdict answers the guess', () => {
  assert.match(verdict('A'), /^You were right/);
  assert.match(verdict('B'), /^It’s A, not B/);
  assert.match(verdict(null), /^It’s A/);
});

test('the line under the plot fits what is happening', () => {
  assert.match(message({}), /^Pick one/);
  assert.match(message({ guess: 'B' }), /^You said B. Now press play/);
  assert.match(message({ guess: 'B', playing: true }), /^You said B. Watch the elbow/);
  assert.match(message({ playing: true, loading: true }), /^Loading/);
  assert.match(message({ playing: true, trouble: true }), /didn’t load/);
  assert.equal(message({ guess: 'B', finished: true, playing: true }), verdict('B'));
});
