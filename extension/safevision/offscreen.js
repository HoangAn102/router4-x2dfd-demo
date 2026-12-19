// SafeVision — trang ẩn: chạy tầng 1 trên máy (YuNet + học trò, onnxruntime-web wasm).
// Mạng: (1) tải đúng ảnh đang hiện trên trang (quyền host của extension, không kèm cookie); (2) tải mô hình lần đầu;
// (3) CHỈ khi người dùng bấm 🛡 / Alt+S VÀ đã đồng ý: gửi Ô MẶT ĐÃ CẮT (256×256 PNG, không phải cả ảnh) lên máy chủ để
// lấy lời giải thích (explain() bên dưới; background chỉ gọi khi content script yêu cầu từ cú bấm của người dùng).
import * as ort from './ort/ort.wasm.min.mjs';
import { Tier1 } from './tier1/tier1.js';
import { loadModel } from './tier1/modelStore.js';
import { callServer, directBase, fetchWithTimeout, friendly, WAKING } from './server.js';

ort.env.wasm.wasmPaths = chrome.runtime.getURL('ort/');
ort.env.wasm.numThreads = 1;   // trang extension không cross-origin isolated ⇒ 1 luồng (đã đo, xem README)
let t1 = null;
const cache = new Map();       // url → kết quả (tối đa 500)
const crops = new Map();       // token → { crop canvas, cam } của các lần phân tích gần nhất (tối đa 50) — cho thẻ kết quả
let loading = null;
const progress = (e) => chrome.runtime.sendMessage({ type: 'sv-model-progress', ...e }).catch(() => {});

// 0.4.0: phiên ONNX được tạo một lần và giữ suốt đời trang ẩn; background gọi warmup ngay khi service worker khởi động.
let loadingBase = null;
async function get(apiBase) {
  if (t1) return t1;
  if (loading && loadingBase !== apiBase) { await loading.catch(() => {}); if (t1) return t1; }   // đổi máy chủ giữa chừng
  if (!loading) loadingBase = apiBase;
  loading ||= Tier1.create(ort, chrome.runtime.getURL('tier1'), {
    loadModel: async (spec) => {   // thẳng tunnel trước (nhanh hơn, không phụ thuộc Render ngủ), rồi qua Render
      const d = await directBase(apiBase).catch(() => null);
      const urls = [d, apiBase].filter(Boolean).map(b => `${b}/api/v1/models/${encodeURIComponent(spec.file)}`);
      return loadModel(spec, urls, { onProgress: progress });
    },
  }).then(async (m) => {
    // chạy thử một lần (ảnh đen) để wasm biên dịch/khởi tạo xong trước cú bấm đầu tiên
    const c = new OffscreenCanvas(64, 64);
    await m.analyze(c, 64, 64);
    await m.blending(new OffscreenCanvas(256, 256)).catch(() => {});
    return (t1 = m);
  }).finally(() => { loading = null; });
  return loading;
}

async function bitmapFrom(url) {
  const r = await fetch(url, { credentials: 'omit' });
  if (!r.ok) throw Object.assign(new Error(`HTTP ${r.status}`), { code: 'fetch' });
  return createImageBitmap(await r.blob());
}

// Mã hoá ô mặt 256×256 bằng canvas của tài liệu (toDataURL đồng bộ, vài ms). OffscreenCanvas.convertToBlob trong trang ẩn
// mất ~1 s mỗi lần (đo 19/12, Chromium headless) nên không dùng.
const docCanvas = Object.assign(document.createElement('canvas'), { width: 256, height: 256 });
function encode(crop, type, quality) {
  docCanvas.width = crop.width; docCanvas.height = crop.height;
  docCanvas.getContext('2d').drawImage(crop, 0, 0);
  return docCanvas.toDataURL(type, quality);
}
function dataURLToBlob(u) {
  const [head, b64] = u.split(',');
  const bin = atob(b64), a = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i);
  return new Blob([a], { type: head.slice(5, head.indexOf(';')) });
}

function remember(crop, cam) {
  const token = crypto.randomUUID();
  if (crops.size >= 50) crops.delete(crops.keys().next().value);
  crops.set(token, { crop, cam });
  return token;
}

async function detailOf(r) {   // ảnh mặt đã căn (để hiện bản đồ nhiệt) + CAM 7×7
  return detailFromToken(remember(r.crop, r.cam));
}

async function analyze(item, apiBase, detail) {
  const m = await get(apiBase);
  if (item.kind === 'image') {
    const hit = item.nocache ? null : cache.get(item.url);
    if (hit && (!detail || !hit.face || crops.has(hit.token))) {
      return detail && hit.face ? { ...hit, ...(await detailFromToken(hit.token)), cached: true } : { ...hit, cached: true };
    }
    let bmp;
    try {
      bmp = await bitmapFrom(item.url);
      if (item.crop) {   // ảnh chụp tab: cắt đúng vùng phần tử (toạ độ CSS × devicePixelRatio)
        const { x, y, w, h } = item.crop;
        const sub = await createImageBitmap(bmp, Math.round(x), Math.round(y), Math.max(1, Math.round(w)), Math.max(1, Math.round(h)));
        bmp.close(); bmp = sub;
      }
    } catch (e) { return { error: 'fetch' }; }
    const r = await m.analyze(bmp, bmp.width, bmp.height, { detail: true });
    bmp.close();
    const out = { face: r.face, alert: r.alert, label3: r.label3 ?? null, B: r.B ?? null, ms: r.ms };
    if (r.face) out.token = remember(r.crop, r.cam);
    if (!item.nocache) {
      if (cache.size >= 500) cache.delete(cache.keys().next().value);
      cache.set(item.url, out);
    }
    return detail && r.face ? { ...out, ...(await detailFromToken(out.token)) } : out;
  }
  if (item.kind === 'frames') {
    const rs = [];
    for (const u of item.frames) {
      const bmp = await bitmapFrom(u);
      rs.push(await m.analyze(bmp, bmp.width, bmp.height, { detail: true }));
      bmp.close();
    }
    const agg = Tier1.aggregate(rs, m.threshold, m.cfg.t_low ?? null);
    const best = rs.reduce((b, r, i) => (r.face && (b < 0 || r.B > rs[b].B) ? i : b), -1);
    const out = { ...agg, bestFrame: best, ms: rs.map(r => r.ms) };
    if (detail && best >= 0) Object.assign(out, await detailOf(rs[best]));
    return out;
  }
  return { error: 'kind' };
}

async function detailFromToken(token) {
  const c = crops.get(token);
  return { token, cropUrl: encode(c.crop, 'image/jpeg', 0.9), cam: c.cam ? { data: [...c.cam.data], h: c.cam.h, w: c.cam.w } : null };
}

// ---- Lời giải thích (chỉ theo cú bấm của người dùng đã đồng ý) ----
const sleep = ms => new Promise(r => setTimeout(r, ms));
const MOCK_TEXT = 'This is a mock explanation (test mode, no image was sent). The face region shows smooth skin texture and consistent lighting.';

async function explain({ token, apiBase, mock, tabId, frameId }) {
  const emit = (ev) => chrome.runtime.sendMessage({ type: 'sv-explain-event', tabId, frameId, token, ev }).catch(() => {});
  const t0 = performance.now();
  if (mock) {   // chế độ thử: không gửi gì
    for (let k = 1; k <= 4; k++) { await sleep(150); emit({ kind: 'partial', text: MOCK_TEXT.slice(0, Math.ceil(MOCK_TEXT.length * k / 4)), ms: performance.now() - t0 }); }
    return emit({ kind: 'done', text: MOCK_TEXT, serverVerdict: null, ms: performance.now() - t0, mock: true });
  }
  const c = crops.get(token);
  if (!c) return emit({ kind: 'error', reason: 'crop', text: 'Không còn ô mặt để gửi — bấm 🛡 lại.' });
  try {
    const png = dataURLToBlob(encode(c.crop, 'image/png'));   // chỉ ô mặt đã cắt 256×256
    const { res: r, base } = await callServer('/api/v1/analyze/image', () => {
      const fd = new FormData(); fd.append('file', png, 'face.png');
      return { method: 'POST', body: fd };
    }, { apiBase, onStatus: (st) => { if (st.waking) emit({ kind: 'status', text: WAKING }); } });
    const resp = await r.json();
    const f = resp.final || {};
    const serverVerdict = f.verdict_3 || f.verdict || null;
    emit({ kind: 'verdict', serverVerdict, base, ms: performance.now() - t0 });
    if (f.explanation && resp.provenance?.explanation_status !== 'pending') {
      return emit({ kind: 'done', text: f.explanation, serverVerdict, ms: performance.now() - t0 });
    }
    let shown = '', fails = 0;
    for (const deadline = performance.now() + 180000; performance.now() < deadline;) {
      let s = null;
      try {
        const q = await fetchWithTimeout(`${base}/api/v1/analyze/explanation/${encodeURIComponent(resp.request_id)}`, { credentials: 'omit' }, { timeoutMs: 20000 });
        if (q.status === 404) return emit({ kind: 'error', reason: 'expired', text: 'Lời giải thích đã hết hạn trên máy chủ — bấm 🛡 lại.' });
        if (q.ok) { s = await q.json(); fails = 0; } else fails++;
      } catch { fails++; }   // mạng chập chờn: thử lại tới hạn
      if (fails >= 8) return emit({ kind: 'error', reason: 'poll', text: friendly(null) });
      if (s?.status === 'streaming' && typeof s.partial === 'string' && s.partial.length > shown.length) {
        shown = s.partial; emit({ kind: 'partial', text: shown, ms: performance.now() - t0 });
      } else if (s && s.status === 'ready') {
        return emit({ kind: 'done', text: s.explanation || shown, serverVerdict, consistent: s.explanation_consistent, ms: performance.now() - t0 });
      } else if (s && (s.status === 'failed' || s.status === 'cancelled')) {
        return emit({ kind: 'error', reason: s.status, text: 'Máy chủ không tạo được lời giải thích cho ảnh này.' });
      }
      await sleep(s?.status === 'streaming' ? 250 : fails ? 1000 : 400);
    }
    return emit({ kind: 'error', reason: 'timeout', text: 'Lời giải thích chưa sẵn sàng sau 3 phút — thử lại sau.' });
  } catch (e) {
    return emit({ kind: 'error', reason: e?.code || 'unreachable', text: friendly(e), detail: String(e?.detail || e?.message || e) });
  }
}

chrome.runtime.onMessage.addListener((msg, _s, reply) => {
  if (msg?.target !== 'offscreen') return false;
  if (msg.type === 'warmup') { get(msg.apiBase).then(() => reply({ ok: true }), (e) => reply({ error: String(e?.message || e) })); return true; }
  if (msg.type === 'explain') { explain(msg); reply({ ok: true }); return false; }
  if (msg.type === 'crop-png') { const c = crops.get(msg.token); reply(c ? { png: encode(c.crop, 'image/png') } : { error: 'crop' }); return false; }
  if (msg.type !== 'analyze') return false;
  const t0 = performance.now();
  analyze(msg.item, msg.apiBase, !!msg.detail).then(r => reply({ ...r, tOff: Math.round(performance.now() - t0) }), e => reply({ error: String(e?.message || e) }));
  return true;
});
