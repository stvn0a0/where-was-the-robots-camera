import test from 'node:test';
import assert from 'node:assert/strict';
import { back, exported, inPlay, next, toScreen, toVideo, fileName, JOINTS } from '../marker/marker.js';

const ITEMS = [{ id: 'a' }, { id: 'b' }];

test('click maps back to video pixels at any zoom', () =>
  assert.deepEqual(toVideo({ x: 150, y: 90 }, { zoom: 3, left: 30, top: 30 }), { x: 40, y: 20 }));

test('a mark is drawn where it was clicked', () =>
  assert.deepEqual(toScreen({ x: 40, y: 20 }, { zoom: 3, left: 30, top: 30 }), { x: 150, y: 90 }));

test('reopening continues at the first unmarked joint', () =>
  assert.deepEqual(next(ITEMS, { a: { shoulder: 1, elbow: 1, wrist: 1 }, b: { shoulder: 1 } }), { id: 'b', joint: 'elbow' }));

test('nothing is left when every joint is marked', () =>
  assert.equal(next([{ id: 'a' }], { a: { shoulder: 1, elbow: 1, wrist: 1 } }), null));

test('going back crosses into the picture before', () => {
  assert.deepEqual(back(ITEMS, { id: 'b', joint: 'shoulder' }), { id: 'a', joint: 'wrist' });
  assert.deepEqual(back(ITEMS, { id: 'a', joint: 'shoulder' }), { id: 'a', joint: 'shoulder' });
});

test('the export lists each mark once, with no place for a joint that cannot be seen', () =>
  assert.deepEqual(exported(ITEMS, { b: { shoulder: { x: 1.25, y: 2, kind: 'clear' } }, a: { elbow: { x: null, y: null, kind: 'cant_see' } } }), [
    { id: 'a', joint: 'elbow', x: null, y: null, kind: 'cant_see' },
    { id: 'b', joint: 'shoulder', x: 1.25, y: 2, kind: 'clear' },
  ]));

// Twelve recordings of 14 pictures, and the first picture of recording 0 a second time.
const MANY = Array.from({ length: 12 }, (_, group) => Array.from({ length: 14 }, (_, n) => ({ id: `${group}-${n}`, group, jpg: `${group}/${n}` }))).flat();
MANY.splice(30, 0, { id: 'again', group: 0, jpg: '0/0' });
const markAll = (items, clearIn) => Object.fromEntries(items.map(i => [i.id, Object.fromEntries(['shoulder', 'elbow', 'wrist'].map((joint, j) =>
  [joint, { x: 1, y: 1, kind: 3 * Number(i.id.split('-')[1] ?? 0) + j < clearIn(i.group) ? 'clear' : 'estimate' }]))]));
const groups = (items) => [...new Set(items.map(i => i.group))];

test('the practice page shows every picture', () => assert.equal(inPlay(ITEMS, {}), ITEMS));

test('the final page starts with ten recordings', () => assert.deepEqual(groups(inPlay(MANY, {})), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]));

test('the page ends once ten recordings have 20 clear marks each', () => {
  const ten = inPlay(MANY, {}), marks = markAll(ten, () => 20);
  assert.equal(next(inPlay(MANY, marks), marks), null);
});

test('a spare comes for a recording with 19, and another one if the spare falls short too', () => {
  const marks = markAll(inPlay(MANY, {}), group => (group === 4 ? 19 : 42));
  assert.deepEqual(groups(inPlay(MANY, marks)).at(-1), 10);
  assert.equal(next(inPlay(MANY, marks), marks).id, '10-0');
  Object.assign(marks, markAll(MANY.filter(i => i.group === 10), () => 3));
  assert.deepEqual(groups(inPlay(MANY, marks)).at(-1), 11);
  Object.assign(marks, markAll(MANY.filter(i => i.group === 11), () => 3));
  assert.equal(next(inPlay(MANY, marks), marks), null);        // no spares left: the page still ends
});

test('no spare before a recording is finished, and the repeated picture counts once', () => {
  const marks = markAll(inPlay(MANY, {}), group => (group === 0 ? 19 : 42));      // picture 0 again would make it 22
  assert.deepEqual(groups(inPlay(MANY, marks)).at(-1), 10);
  delete marks['0-13'].wrist;
  assert.deepEqual(groups(inPlay(MANY, marks)).at(-1), 9);
});

test('a file exported before the end says so in its name', () => {
  assert.equal(fileName('final', [{ id: 'a' }], {}), 'marks-final-unfinished.json');
  const all = { a: Object.fromEntries(JOINTS.map((joint) => [joint, { x: 1, y: 1, kind: 'clear' }])) };
  assert.equal(fileName('final', [{ id: 'a' }], all), 'marks-final.json');
});
