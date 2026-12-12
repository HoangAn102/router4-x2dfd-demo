// SafeVision — trang ẩn: chạy tầng 1 trên máy (YuNet + blending, onnxruntime-web wasm). Không gửi gì ra mạng ngoài
// việc tải đúng ảnh đang hiện trên trang (bằng quyền host của extension, không kèm cookie).
import * as ort from './ort/ort.wasm.min.mjs';
import { Tier1 } from './tier1/tier1.js';

ort.env.wasm.wasmPaths = chrome.runtime.getURL('ort/');
ort.env.wasm.numThreads = 1;   // trang extension không cross-origin isolated ⇒ 1 luồng (đã đo, xem README)
let t1 = null;
const cache = new Map();       // url → kết quả (tối đa 500)
const get = async () => (t1 ||= await Tier1.create(ort, chrome.runtime.getURL('tier1')));

async function bitmapFrom(url) {
  const r = await fetch(url, { credentials: 'omit' });
  if (!r.ok) throw Object.assign(new Error(`HTTP ${r.status}`), { code: 'fetch' });
  return createImageBitmap(await r.blob());
}

async function analyze(item) {
  const m = await get();
  if (item.kind === 'image') {
    if (cache.has(item.url)) return cache.get(item.url);
    let bmp;
    try { bmp = await bitmapFrom(item.url); } catch (e) { return { error: 'fetch' }; }
    const r = await m.analyze(bmp, bmp.width, bmp.height);
    bmp.close();
    const out = { face: r.face, alert: r.alert, B: r.B ?? null, ms: r.ms };
    if (cache.size >= 500) cache.delete(cache.keys().next().value);
    cache.set(item.url, out);
    return out;
  }
  if (item.kind === 'frames') {
    const rs = [];
    for (const u of item.frames) {
      const bmp = await bitmapFrom(u);
      rs.push(await m.analyze(bmp, bmp.width, bmp.height));
      bmp.close();
    }
    const agg = Tier1.aggregate(rs, m.threshold);
    const best = rs.reduce((b, r, i) => (r.face && (b < 0 || r.B > rs[b].B) ? i : b), -1);
    return { ...agg, bestFrame: best, ms: rs.map(r => r.ms) };
  }
  return { error: 'kind' };
}

chrome.runtime.onMessage.addListener((msg, _s, reply) => {
  if (msg?.target !== 'offscreen' || msg.type !== 'analyze') return false;
  analyze(msg.item).then(reply, e => reply({ error: String(e?.message || e) }));
  return true;
});
