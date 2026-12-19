// SafeVision 0.4.0 — gọi máy chủ SafeVision một cách bền: thẳng tunnel → qua Render, mỗi lần timeout 20 s, thử lại 2 lần
// (chờ 1 s, 3 s). Render (gói miễn phí) có thể đang ngủ ⇒ báo "Đang đánh thức máy chủ…". Không bao giờ để lộ "Failed to fetch".
// Thuần JS (fetch/sleep/now/storage tiêm vào) ⇒ test được bằng node.

export const FRIENDLY = {
  unreachable: 'Không kết nối được máy chủ SafeVision (máy chủ có thể đang khởi động lại hoặc mạng chập chờn). Thử lại sau ít phút.',
  busy: 'Máy chủ SafeVision đang bận hoặc gặp lỗi tạm thời. Thử lại sau ít phút.',
  NO_FACE_DETECTED: 'Máy chủ không tìm thấy khuôn mặt trong ảnh.',
  INVALID_IMAGE: 'Ảnh không hợp lệ hoặc định dạng không hỗ trợ.',
  FILE_TOO_LARGE: 'Ảnh quá lớn.',
  IMAGE_SIZE_EXCEEDED: 'Ảnh quá lớn.',
};
export const WAKING = 'Đang đánh thức máy chủ… (lần đầu sau một lúc không dùng có thể mất tới 1 phút)';

export class ServerError extends Error {
  constructor(code, friendly, detail) { super(friendly); this.code = code; this.friendly = friendly; this.detail = detail; }
}

// apiBase dạng ".../gpu-api" = proxy Render; ".../gpu-api/origin" trả {origin} = URL tunnel hiện tại (gọi thẳng, CORS cho phép extension).
export const isProxy = (apiBase) => /\/gpu-api\/?$/.test(apiBase || '');
const ORIGIN_KEY = 'svTunnelOrigin', ORIGIN_TTL_MS = 10 * 60 * 1000;

function memStore() { const m = new Map(); return { getItem: k => m.get(k) ?? null, setItem: (k, v) => m.set(k, v), removeItem: k => m.delete(k) }; }
const defaultStore = () => (typeof localStorage !== 'undefined' ? localStorage : memStore());

export async function fetchWithTimeout(url, init = {}, { timeoutMs = 20000, fetchImpl = globalThis.fetch } = {}) {
  const ac = new AbortController();
  const t = setTimeout(() => ac.abort(), timeoutMs);
  try { return await fetchImpl(url, { ...init, signal: ac.signal }); } finally { clearTimeout(t); }
}

// URL tunnel trực tiếp (nếu biết). force: bỏ qua bộ nhớ đệm (vd. sau khi gọi thẳng thất bại).
export async function directBase(apiBase, { fetchImpl = globalThis.fetch, store = defaultStore(), now = Date.now, force = false, timeoutMs = 4000 } = {}) {
  if (!isProxy(apiBase)) return null;
  let c = null;
  try { c = JSON.parse(store.getItem(ORIGIN_KEY) || 'null'); } catch { c = null; }
  if (c && c.proxy === apiBase && !force && now() - c.at < ORIGIN_TTL_MS) return c.origin || null;
  try {
    const r = await fetchWithTimeout(`${apiBase.replace(/\/$/, '')}/origin`, { credentials: 'omit' }, { timeoutMs, fetchImpl });
    const j = r.ok ? await r.json() : null;
    const origin = typeof j?.origin === 'string' && /^https?:\/\//.test(j.origin) ? j.origin.replace(/\/$/, '') : null;
    store.setItem(ORIGIN_KEY, JSON.stringify({ proxy: apiBase, origin, at: now() }));
    return origin;
  } catch {
    return c?.proxy === apiBase ? c.origin : null;   // Render ngủ ⇒ dùng URL tunnel đã biết (nếu có)
  }
}

// Gọi path (vd. "/api/v1/analyze/image") lần lượt trên [tunnel, proxy]; 3 lượt (thử lại 2 lần, chờ 1 s rồi 3 s).
// makeInit() tạo init mới mỗi lần (FormData dùng lại được). 4xx (trừ 408/429) = lỗi của yêu cầu ⇒ không thử lại.
// Trả { res, base }. onStatus({ waking: true }) khi proxy chậm > 3 s hoặc trả 502/503/504.
export async function callServer(path, makeInit = () => ({}), {
  apiBase, fetchImpl = globalThis.fetch, sleep = (ms) => new Promise(r => setTimeout(r, ms)), store = defaultStore(), now = Date.now,
  timeoutMs = 20000, backoff = [1000, 3000], onStatus = () => {}, wakeAfterMs = 3000, log = () => {},
} = {}) {
  let lastErr = null;
  for (let attempt = 0; attempt <= backoff.length; attempt++) {
    if (attempt) await sleep(backoff[attempt - 1]);
    const direct = await directBase(apiBase, { fetchImpl, store, now, force: attempt > 0 });
    const bases = [...new Set([direct, apiBase].filter(Boolean))];
    for (const base of bases) {
      const isP = base === apiBase && isProxy(apiBase);
      const wake = isP ? setTimeout(() => onStatus({ waking: true }), wakeAfterMs) : null;
      const t0 = now();
      try {
        const res = await fetchWithTimeout(`${base}${path}`, { credentials: 'omit', ...makeInit() }, { timeoutMs, fetchImpl });
        log({ base, path, attempt, status: res.status, ms: now() - t0 });
        if (res.ok) return { res, base };
        if (res.status >= 400 && res.status < 500 && res.status !== 408 && res.status !== 429) {
          let code = `HTTP_${res.status}`;
          try { code = (await res.clone().json())?.error?.code || code; } catch { /* không phải JSON */ }
          throw new ServerError(code, FRIENDLY[code] || FRIENDLY.busy, `HTTP ${res.status}`);
        }
        if (isP && [502, 503, 504].includes(res.status)) onStatus({ waking: true });
        lastErr = new ServerError('busy', FRIENDLY.busy, `HTTP ${res.status} @ ${base}`);
      } catch (e) {
        if (e instanceof ServerError && e.code !== 'busy') throw e;
        log({ base, path, attempt, error: String(e?.name || e), ms: now() - t0 });
        lastErr = e instanceof ServerError ? e : new ServerError('unreachable', FRIENDLY.unreachable, `${e?.name || 'Error'}: ${e?.message || e} @ ${base}`);
      } finally {
        if (wake) clearTimeout(wake);
      }
    }
  }
  throw lastErr || new ServerError('unreachable', FRIENDLY.unreachable, 'no base');
}

// Thông báo dễ hiểu cho mọi lỗi (TypeError "Failed to fetch", AbortError, ServerError…).
export function friendly(e) {
  if (e instanceof ServerError) return e.friendly;
  if (e?.code && FRIENDLY[e.code]) return FRIENDLY[e.code];
  return FRIENDLY.unreachable;
}
