// What the page's host does with the videos. Cloudflare's file server always sends the whole file; an iPhone only plays a video it can get in pieces.
import assert from 'node:assert/strict';
import test from 'node:test';
import host from '../page/host.js';

const video = Uint8Array.from({ length: 1000 }, (_, i) => i % 251);
const ASSETS = { fetch: async request => (new URL(request.url).pathname === '/clip/there.mp4'
  ? new Response(request.method === 'HEAD' ? null : video, { headers: { 'Content-Type': 'video/mp4', 'Content-Length': '1000', ETag: '"one"' } })
  : new Response('not here', { status: 404 })) };
const ask = (headers = {}, { name = 'there', method = 'GET' } = {}) => host.fetch(new Request(`https://page.test/clip/${name}.mp4`, { method, headers }), { ASSETS });
const bytes = async answer => new Uint8Array(await answer.arrayBuffer());

test('a piece of the video, as an iPhone asks for it', async () => {
  const first = await ask({ Range: 'bytes=0-1' });
  assert.equal(first.status, 206);
  assert.equal(first.headers.get('Content-Range'), 'bytes 0-1/1000');
  assert.equal(first.headers.get('Content-Length'), '2');
  assert.equal(first.headers.get('Content-Type'), 'video/mp4');
  assert.deepEqual(await bytes(first), video.slice(0, 2));
  const rest = await ask({ Range: 'bytes=900-' }), end = await ask({ Range: 'bytes=-10' }), more = await ask({ Range: 'bytes=990-5000' });
  assert.deepEqual([rest, end, more].map(a => a.headers.get('Content-Range')), ['bytes 900-999/1000', 'bytes 990-999/1000', 'bytes 990-999/1000']);
  assert.deepEqual(await bytes(rest), video.slice(900));
  assert.deepEqual(await bytes(end), video.slice(990));
});

test('the whole video says that it can be had in pieces', async () => {
  const whole = await ask();
  assert.equal(whole.status, 200);
  assert.equal(whole.headers.get('Accept-Ranges'), 'bytes');
  assert.equal((await bytes(whole)).length, 1000);
  assert.equal((await ask({}, { method: 'HEAD' })).headers.get('Accept-Ranges'), 'bytes');
});

test('a piece that isn’t there, and what isn’t a piece', async () => {
  const beyond = await ask({ Range: 'bytes=1000-' });
  assert.equal(beyond.status, 416);
  assert.equal(beyond.headers.get('Content-Range'), 'bytes */1000');
  for (const odd of ['bytes=5-2', 'bytes=-', 'bytes=0-1,5-6', 'lines=1-2']) assert.equal((await ask({ Range: odd })).status, 200, odd);
  assert.equal((await ask({ Range: 'bytes=0-1' }, { name: 'gone' })).status, 404);
});

test('pieces of an older version are never mixed with this one', async () => {
  assert.equal((await ask({ Range: 'bytes=0-1', 'If-Range': '"one"' })).status, 206);
  assert.equal((await ask({ Range: 'bytes=0-1', 'If-Range': '"older"' })).status, 200);
});
