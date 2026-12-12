/**
 * V7 A2 fix 3: call the GPU tunnel directly when it answers, otherwise go through Render.
 *
 *   Render (same origin) GET /gpu-api/origin → {origin}
 *   probe {origin}/api/v1/health with a 3 s budget → direct base `${origin}/api/v1`
 *   any failure (no origin, timeout, CORS, network) → '/gpu-api/api/v1'
 * The result is cached for the page; markDirectFailed() switches the rest of the session to Render.
 * `?direct=0` in the page URL disables the direct path (debug / comparison).
 */
export const RENDER_BASE = '/gpu-api/api/v1';
export const PROBE_MS = 3000;

let cached = null;

export function resetApiBase() { cached = null; }

export function markDirectFailed() { cached = Promise.resolve(RENDER_BASE); }

async function withTimeout(fetchImpl, url, ms) {
  const ctl = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const timer = setTimeout(() => ctl?.abort(), ms);
  try {
    return await fetchImpl(url, { signal: ctl?.signal, cache: 'no-store' });
  } finally {
    clearTimeout(timer);
  }
}

export async function resolveApiBase({ fetchImpl = globalThis.fetch, probeMs = PROBE_MS, search = globalThis.location?.search || '' } = {}) {
  if (/[?&]direct=0\b/.test(search)) return RENDER_BASE;
  try {
    const t0 = Date.now();
    const r = await withTimeout(fetchImpl, '/gpu-api/origin', probeMs);
    if (!r.ok) return RENDER_BASE;
    const { origin } = await r.json();
    if (typeof origin !== 'string' || !/^https:\/\/[^/]+$/.test(origin)) return RENDER_BASE;
    const left = probeMs - (Date.now() - t0);
    if (left <= 0) return RENDER_BASE;
    const h = await withTimeout(fetchImpl, `${origin}/api/v1/health`, left);
    return h.ok ? `${origin}/api/v1` : RENDER_BASE;
  } catch {
    return RENDER_BASE;
  }
}

export function apiBase(opts) {
  if (!cached) cached = resolveApiBase(opts);
  return cached;
}
