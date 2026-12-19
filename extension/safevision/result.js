// SafeVision 0.4.0 — cửa sổ dự phòng của menu chuột phải (khi không mở được thẻ ngay trên trang).
// Nhãn LUÔN tính trên máy trước (học trò, qua trang ẩn); máy chủ chỉ để tạo lời giải thích, chỉ khi người dùng đã đồng ý,
// và chỉ gửi ô mặt đã cắt. Gọi máy chủ: thẳng tunnel → Render, timeout 20 s, thử lại 2 lần; lỗi hiện câu dễ hiểu.
import { DEFAULT_API } from './defaults.js';
import { callServer, fetchWithTimeout, friendly, WAKING } from './server.js';

const $ = id => document.getElementById(id);
const send = (msg) => chrome.runtime.sendMessage(msg).catch(() => ({ error: 'runtime' }));
const LABEL = { fake: ['fake', 'Có dấu hiệu GIẢ MẠO'], uncertain: ['uncertain', 'KHÔNG CHẮC — hãy gọi điện xác minh trực tiếp với người thân'], real: ['real', 'Không thấy dấu hiệu giả mạo'] };

function drawHeat(cropUrl, cam) {
  const cv = $('heat'), ctx = cv.getContext('2d'), img = new Image();
  img.onload = () => {
    ctx.drawImage(img, 0, 0, 160, 160);
    if (cam) {
      const { data, w, h } = cam; let lo = Math.min(...data), hi = Math.max(...data);
      const sm = new OffscreenCanvas(w, h), sx = sm.getContext('2d'), id = sx.createImageData(w, h);
      data.forEach((v, i) => { const t = hi > lo ? (v - lo) / (hi - lo) : 0;
        id.data.set([255 * Math.min(1, 2 * t), 255 * (1 - Math.abs(2 * t - 1)), 255 * Math.min(1, 2 * (1 - t)), 70 + 110 * t], 4 * i); });
      sx.putImageData(id, 0, 0); ctx.imageSmoothingEnabled = true; ctx.drawImage(sm, 0, 0, 160, 160);
    }
  };
  img.src = cropUrl;
  cv.hidden = false; $('heatNote').hidden = false;
}

async function explain(r, s) {
  $('why').hidden = true; $('explain').hidden = false;
  $('explainText').textContent = 'Đang tạo lời giải thích…';
  if (s.mock) { $('explainText').textContent = 'Lời giải thích thử (chế độ thử, không gửi ảnh).'; return; }
  try {
    const d = await send({ type: 'sv-crop-png', token: r.token });
    if (!d?.png) throw Object.assign(new Error('crop'), { code: 'crop' });
    const bin = atob(d.png.split(',')[1]), a = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i);
    const blob = new Blob([a], { type: 'image/png' });
    const { res, base } = await callServer('/api/v1/analyze/image', () => { const fd = new FormData(); fd.append('file', blob, 'face.png'); return { method: 'POST', body: fd }; },
      { apiBase: s.apiBase, onStatus: (st) => { if (st.waking) $('explainText').textContent = WAKING; } });
    const resp = await res.json(), f = resp.final || {};
    const sv = f.verdict_3 || f.verdict;
    if (sv) $('server').textContent = `Máy chủ (mô hình đầy đủ): ${sv === 'FAKE' ? 'GIẢ' : sv === 'REAL' ? 'THẬT' : 'KHÔNG CHẮC'}`;
    if (f.explanation && resp.provenance?.explanation_status !== 'pending') { $('explainText').textContent = f.explanation; return; }
    let fails = 0;
    for (const end = Date.now() + 180000; Date.now() < end;) {
      let st = null;
      try { const q = await fetchWithTimeout(`${base}/api/v1/analyze/explanation/${encodeURIComponent(resp.request_id)}`, { credentials: 'omit' }); if (q.ok) st = await q.json(); else fails++; }
      catch { fails++; }
      if (fails >= 8) throw new Error('poll');
      if (st?.status === 'streaming' && st.partial) $('explainText').textContent = st.partial;
      if (st?.status === 'ready') { $('explainText').textContent = st.explanation || ''; $('explainNotes').replaceChildren(Object.assign(document.createElement('li'), { textContent: 'Lời giải thích do mô hình sinh ra (tiếng Anh), có thể không chính xác.' })); return; }
      if (st && ['failed', 'cancelled'].includes(st.status)) throw new Error(st.status);
      await new Promise(rs => setTimeout(rs, st?.status === 'streaming' ? 250 : 500));
    }
    throw new Error('timeout');
  } catch (e) {
    $('explainText').textContent = `Không tải được lời giải thích. ${friendly(e)}`;
  }
}

async function main() {
  const id = new URLSearchParams(location.search).get('id');
  const item = id && (await chrome.storage.session.get(id))[id];
  if (!item) { $('status').textContent = 'Không có ảnh để kiểm tra.'; return; }
  const s = await chrome.storage.sync.get({ apiBase: DEFAULT_API, mock: false, explainConsent: null });
  $('mode').textContent = s.mock ? '(chế độ thử — không gửi ảnh)' : '';
  $('thumb').src = item.srcUrl;
  const r = await send({ type: 'sv-analyze', item: { kind: 'image', url: item.srcUrl, nocache: true }, user: true, detail: true });
  if (!r || r.error) { $('status').textContent = 'Không đọc được ảnh này (đường dẫn ảnh có thể đã hết hạn). Hãy trỏ chuột vào ảnh trên trang rồi bấm 🛡 hoặc Alt+S.'; return; }
  if (!r.face) { $('status').textContent = 'Không tìm thấy khuôn mặt trong ảnh.'; return; }
  const [tone, text] = LABEL[r.label3 || (r.alert ? 'fake' : 'real')] || LABEL.real;
  $('status').hidden = true; $('result').hidden = false;
  $('verdict').textContent = text; $('verdict').className = `verdict ${tone}`;
  $('score').textContent = `${Math.round(100 * r.B)}%`;
  if (s.explainConsent === true) return explain(r, s);
  drawHeat(r.cropUrl, r.cam);
  $('why').hidden = false;
  $('why').onclick = async () => { await chrome.storage.sync.set({ explainConsent: true }); explain(r, s); };
}

main();
