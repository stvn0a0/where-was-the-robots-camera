// The page's host on Cloudflare. Its file server always sends whole files, but an iPhone only plays a video it can get in pieces,
// and no browser can jump around in one without them. Only the videos come through here (see wrangler.jsonc).
export default {
  async fetch(request, { ASSETS }) {
    const file = await ASSETS.fetch(request);
    if (file.status !== 200) return file;
    const headers = new Headers(file.headers);
    headers.set('Accept-Ranges', 'bytes');
    const wanted = /^bytes=(\d*)-(\d*)$/.exec(request.headers.get('Range') ?? ''), same = request.headers.get('If-Range');
    if (request.method !== 'GET' || !wanted || (!wanted[1] && !wanted[2]) || (same && same !== headers.get('ETag'))) return new Response(file.body, { headers });
    const all = await file.arrayBuffer(), size = all.byteLength, [from, to] = [wanted[1], wanted[2]].map(x => (x ? +x : null));
    const start = from ?? Math.max(0, size - to), end = from === null || to === null ? size - 1 : Math.min(to, size - 1);
    if (from !== null && to !== null && to < from) return new Response(all, { headers });
    headers.delete('Content-Length');
    if (start >= size) {
      headers.set('Content-Range', `bytes */${size}`);
      return new Response(null, { status: 416, headers });
    }
    headers.set('Content-Range', `bytes ${start}-${end}/${size}`);
    headers.set('Content-Length', String(end - start + 1));
    return new Response(all.slice(start, end + 1), { status: 206, headers });
  },
};
