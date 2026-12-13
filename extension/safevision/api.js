// SafeVision extension — client API (dùng được trong trang extension và trong node --test).
export { DEFAULT_API } from './defaults.js';
import { DEFAULT_API } from './defaults.js';
const ERR = {
  NO_FACE_DETECTED: 'Không tìm thấy khuôn mặt trong ảnh.',
  INVALID_IMAGE: 'Ảnh không hợp lệ hoặc định dạng không hỗ trợ.',
  FILE_TOO_LARGE: 'Ảnh quá lớn.',
};

export async function analyzeImage(blob, { apiBase = DEFAULT_API, fetchImpl = fetch, filename = 'image.jpg' } = {}) {
  const fd = new FormData();
  fd.append('file', blob, filename);
  const r = await fetchImpl(`${apiBase}/api/v1/analyze/image`, { method: 'POST', body: fd });
  let body = null;
  try { body = await r.json(); } catch { /* không phải JSON */ }
  if (!r.ok) {
    const code = body?.error?.code || `HTTP_${r.status}`;
    const e = new Error(ERR[code] || body?.error?.message || `Máy chủ trả lỗi (${r.status}).`);
    e.code = code;
    throw e;
  }
  return body;
}

export async function getExplanation(requestId, { apiBase = DEFAULT_API, fetchImpl = fetch } = {}) {
  const r = await fetchImpl(`${apiBase}/api/v1/analyze/explanation/${encodeURIComponent(requestId)}`);
  if (r.status === 404) return { status: 'expired' };
  if (!r.ok) return { status: 'failed', error: `HTTP ${r.status}` };
  return r.json();
}

// Chờ lời giải thích (chế độ EXPLANATION_ASYNC). Trả về {status, explanation, explanation_consistent}.
export async function waitExplanation(requestId, { intervalMs = 1000, timeoutMs = 120000, sleep = ms => new Promise(r => setTimeout(r, ms)), ...o } = {}) {
  const t0 = Date.now();
  for (;;) {
    const s = await getExplanation(requestId, o);
    if (s.status !== 'pending') return s;
    if (Date.now() - t0 > timeoutMs) return { status: 'timeout' };
    await sleep(intervalMs);
  }
}

// Chuyển response thành nội dung hiển thị (thuần, để kiểm thử).
export function present(resp) {
  const f = resp.final;
  const fake = f.verdict === 'FAKE';
  const lines = [];
  if (resp.reliability?.level === 'low') lines.push('Độ tin cậy thấp: hãy kiểm tra thêm bằng nguồn khác.');
  return {
    verdict: fake ? 'Có dấu hiệu GIẢ MẠO' : 'Không thấy dấu hiệu giả mạo',
    tone: fake ? 'fake' : 'real',
    score: `${Math.round(f.fake_probability * 100)}%`,
    scoreLabel: 'Điểm nghi giả (mô hình)',
    threshold: f.decision_threshold,
    expert: resp.router?.selected_alias,
    notes: lines,
    explanationPending: resp.provenance?.explanation_status === 'pending',
    explanation: f.explanation || null,
    explanationConsistent: f.explanation_consistent,
    usesImage: resp.provenance?.llava_uses_image !== 'false',
  };
}

export function explanationNote(consistent, usesImage) {
  const n = [];
  if (consistent === false) n.push('Lời giải thích không nhất quán với kết luận.');
  if (!usesImage) n.push('Lời giải thích không phân tích trực tiếp ảnh.');
  n.push('Lời giải thích do mô hình sinh ra (tiếng Anh), có thể không chính xác.');
  return n;
}
