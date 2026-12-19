// node --test: server.js — thẳng tunnel → proxy, timeout, thử lại 2 lần (1 s, 3 s), "Đang đánh thức", lỗi dễ hiểu.
import test from 'node:test';
import assert from 'node:assert/strict';
import { callServer, directBase, friendly, ServerError, FRIENDLY } from '../server.js';

const P = 'https://render.example/gpu-api', T = 'https://tun.example';
const mem = () => { const m = new Map(); return { getItem: k => m.get(k) ?? null, setItem: (k, v) => m.set(k, v) }; };
const json = (o, status = 200) => new Response(JSON.stringify(o), { status, headers: { 'content-type': 'application/json' } });
function fake(routes) {
  const calls = [];
  const f = async (url, init = {}) => {
    calls.push(url);
    for (const [re, h] of routes) if (re.test(url)) return h(url, init);
    throw new TypeError('Failed to fetch');
  };
  f.calls = calls;
  return f;
}
const noSleep = { sleep: async () => {} };

test('gọi thẳng tunnel trước, thành công ⇒ không qua proxy', async () => {
  const f = fake([[/\/gpu-api\/origin$/, () => json({ origin: T })], [/^https:\/\/tun\.example\/api/, () => json({ ok: 1 })]]);
  const { base } = await callServer('/api/v1/x', () => ({}), { apiBase: P, fetchImpl: f, store: mem(), ...noSleep });
  assert.equal(base, T);
  assert.ok(!f.calls.some(u => u.startsWith(`${P}/api`)));
});

test('tunnel chết ⇒ qua proxy', async () => {
  const f = fake([[/\/gpu-api\/origin$/, () => json({ origin: T })], [/^https:\/\/render\.example\/gpu-api\/api/, () => json({ ok: 1 })]]);
  const { base } = await callServer('/api/v1/x', () => ({}), { apiBase: P, fetchImpl: f, store: mem(), ...noSleep });
  assert.equal(base, P);
});

test('cả hai chết ⇒ 3 lượt (chờ 1 s, 3 s) rồi lỗi dễ hiểu, không có "Failed to fetch"', async () => {
  const waits = [];
  const f = fake([]);
  await assert.rejects(callServer('/api/v1/x', () => ({}), { apiBase: P, fetchImpl: f, store: mem(), sleep: async ms => waits.push(ms) }),
    (e) => e instanceof ServerError && e.code === 'unreachable' && !/Failed to fetch/.test(e.message) && e.message === FRIENDLY.unreachable);
  assert.deepEqual(waits, [1000, 3000]);
});

test('proxy trả 503 rồi OK ⇒ báo đánh thức, thử lại thành công', async () => {
  let n = 0; const st = [];
  const f = fake([[/\/gpu-api\/origin$/, () => { throw new TypeError('Failed to fetch'); }],
    [/^https:\/\/render\.example\/gpu-api\/api/, () => (++n < 2 ? new Response('', { status: 503 }) : json({ ok: 1 }))]]);
  const { base } = await callServer('/api/v1/x', () => ({}), { apiBase: P, fetchImpl: f, store: mem(), onStatus: s => st.push(s), ...noSleep });
  assert.equal(base, P); assert.ok(st.some(s => s.waking));
});

test('timeout 20 s mỗi lần (AbortController)', async () => {
  const f = (url, init) => new Promise((_, rej) => init.signal.addEventListener('abort', () => rej(Object.assign(new Error('aborted'), { name: 'AbortError' }))));
  const t0 = Date.now();
  await assert.rejects(callServer('/api/v1/x', () => ({}), { apiBase: 'https://x.example', fetchImpl: f, store: mem(), timeoutMs: 50, ...noSleep }),
    e => e.code === 'unreachable');
  assert.ok(Date.now() - t0 < 2000);
});

test('4xx của yêu cầu (không mặt) ⇒ không thử lại, thông báo đúng', async () => {
  let n = 0;
  const f = fake([[/\/gpu-api\/origin$/, () => json({ origin: null })], [/analyze/, () => { n++; return json({ error: { code: 'NO_FACE_DETECTED' } }, 422); }]]);
  await assert.rejects(callServer('/api/v1/analyze/image', () => ({}), { apiBase: P, fetchImpl: f, store: mem(), ...noSleep }),
    e => e.code === 'NO_FACE_DETECTED' && e.message === FRIENDLY.NO_FACE_DETECTED);
  assert.equal(n, 1);
});

test('Render ngủ (origin không trả lời) ⇒ dùng URL tunnel đã biết', async () => {
  const store = mem();
  let up = true;
  const f = fake([[/\/gpu-api\/origin$/, () => { if (!up) throw new TypeError('Failed to fetch'); return json({ origin: T }); }]]);
  assert.equal(await directBase(P, { fetchImpl: f, store }), T);
  up = false;
  assert.equal(await directBase(P, { fetchImpl: f, store, force: true }), T);
});

test('friendly(): TypeError "Failed to fetch" ⇒ câu dễ hiểu', () => {
  assert.equal(friendly(new TypeError('Failed to fetch')), FRIENDLY.unreachable);
});
