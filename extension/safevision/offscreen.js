// SafeVision — trang ẩn: chạy tầng 1 trên máy (YuNet + bộ phân loại tầng 1, onnxruntime-web wasm). Không gửi gì ra mạng ngoài
// việc tải đúng ảnh đang hiện trên trang (bằng quyền host của extension, không kèm cookie).
import * as ort from './ort/ort.wasm.min.mjs';
import { Tier1 } from './tier1/tier1.js';
import { loadModel } from './tier1/modelStore.js';

ort.env.wasm.wasmPaths = chrome.runtime.getURL('ort/');
ort.env.wasm.numThreads = 1;   // trang extension không cross-origin isolated ⇒ 1 luồng (đã đo, xem README)
let t1 = null;
const cache = new Map();       // url → kết quả (tối đa 500)
// 0.3.0: mô hình tầng 1 tải lần đầu từ máy chủ (apiBase do background gửi kèm), kiểm SHA-256, lưu cache.
// Trang ẩn chỉ có chrome.runtime ⇒ tiến độ gửi về background để popup hiển thị.
let loading = null;
const progress = (e) => chrome.runtime.sendMessage({ type: 'sv-model-progress', ...e }).catch(() => {});
async function get(apiBase) {
  if (t1) return t1;
  loading ||= Tier1.create(ort, chrome.runtime.getURL('tier1'), {
    loadModel: (spec) => loadModel(spec, [`${apiBase}/api/v1/models/${encodeURIComponent(spec.file)}`], { onProgress: progress }),
  }).then((m) => (t1 = m)).finally(() => { loading = null; });
  return loading;
}

async function bitmapFrom(url) {
  const r = await fetch(url, { credentials: 'omit' });
  if (!r.ok) throw Object.assign(new Error(`HTTP ${r.status}`), { code: 'fetch' });
  return createImageBitmap(await r.blob());
}

async function analyze(item, apiBase) {
  const m = await get(apiBase);
  if (item.kind === 'image') {
    if (cache.has(item.url)) return cache.get(item.url);
    let bmp;
    try { bmp = await bitmapFrom(item.url); } catch (e) { return { error: 'fetch' }; }
    const r = await m.analyze(bmp, bmp.width, bmp.height);
    bmp.close();
    const out = { face: r.face, alert: r.alert, label3: r.label3 ?? null, B: r.B ?? null, ms: r.ms };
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
    const agg = Tier1.aggregate(rs, m.threshold, m.cfg.t_low ?? null);
    const best = rs.reduce((b, r, i) => (r.face && (b < 0 || r.B > rs[b].B) ? i : b), -1);
    return { ...agg, bestFrame: best, ms: rs.map(r => r.ms) };
  }
  return { error: 'kind' };
}

chrome.runtime.onMessage.addListener((msg, _s, reply) => {
  if (msg?.target !== 'offscreen') return false;
  if (msg.type === 'warmup') { get(msg.apiBase).then(() => reply({ ok: true }), (e) => reply({ error: String(e?.message || e) })); return true; }
  if (msg.type !== 'analyze') return false;
  analyze(msg.item, msg.apiBase).then(reply, e => reply({ error: String(e?.message || e) }));
  return true;
});
