import test from 'node:test';
import assert from 'node:assert/strict';
import { resolveApiBase, RENDER_BASE } from '../src/apiBase.js';

const ok = (body) => ({ ok: true, json: async () => body });
const T = 'https://abc-def.trycloudflare.com';

test('direct base when Render gives an origin and the tunnel health answers', async () => {
  const calls = [];
  const fetchImpl = async (u) => { calls.push(u); return u === '/gpu-api/origin' ? ok({ origin: T }) : ok({}); };
  assert.equal(await resolveApiBase({ fetchImpl, search: '' }), `${T}/api/v1`);
  assert.deepEqual(calls, ['/gpu-api/origin', `${T}/api/v1/health`]);
});

test('falls back to Render: no origin, bad origin, probe error, probe timeout, ?direct=0', async () => {
  assert.equal(await resolveApiBase({ fetchImpl: async () => ok({ origin: null }), search: '' }), RENDER_BASE);
  assert.equal(await resolveApiBase({ fetchImpl: async () => ok({ origin: 'http://x.y' }), search: '' }), RENDER_BASE);
  const err = async (u) => { if (u === '/gpu-api/origin') return ok({ origin: T }); throw new TypeError('Failed to fetch'); };
  assert.equal(await resolveApiBase({ fetchImpl: err, search: '' }), RENDER_BASE);
  const slow = (u, { signal }) => u === '/gpu-api/origin' ? Promise.resolve(ok({ origin: T }))
    : new Promise((_, rej) => signal.addEventListener('abort', () => rej(new Error('abort'))));
  const t0 = Date.now();
  assert.equal(await resolveApiBase({ fetchImpl: slow, probeMs: 100, search: '' }), RENDER_BASE);
  assert.ok(Date.now() - t0 < 1000);
  let called = false;
  assert.equal(await resolveApiBase({ fetchImpl: async () => { called = true; return ok({}); }, search: '?direct=0' }), RENDER_BASE);
  assert.equal(called, false);
});
