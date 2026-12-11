import assert from 'node:assert/strict';
import { pollExplanation } from '../src/explanationPoll.js';

const sleep = () => Promise.resolve();
const reply = (status, body) => ({ status, ok: status === 200, json: async () => body });

// pending → pending → ready
let n = 0;
const seen = [];
let r = await pollExplanation('abc', {
  sleep, fetchImpl: async (url) => { seen.push(url); n += 1; return reply(200, n < 3 ? { status: 'pending' } : { status: 'ready', explanation: 'This image is fake.', explanation_consistent: true }); },
});
assert.equal(r.status, 'ready');
assert.equal(r.explanation, 'This image is fake.');
assert.equal(seen[0], '/gpu-api/api/v1/analyze/explanation/abc');
assert.equal(n, 3);

// 404 → expired; failed passes through
assert.equal((await pollExplanation('x', { sleep, fetchImpl: async () => reply(404, {}) })).status, 'expired');
assert.equal((await pollExplanation('x', { sleep, fetchImpl: async () => reply(200, { status: 'failed' }) })).status, 'failed');

// network error then ready
let k = 0;
r = await pollExplanation('x', { sleep, fetchImpl: async () => { k += 1; if (k === 1) throw new Error('net'); return reply(200, { status: 'ready', explanation: 'e' }); } });
assert.equal(r.status, 'ready');

// timeout and cancel
assert.equal((await pollExplanation('x', { sleep, timeoutMs: -1, fetchImpl: async () => reply(200, { status: 'pending' }) })).status, 'timeout');
assert.equal((await pollExplanation('x', { sleep, isCancelled: () => true, fetchImpl: async () => reply(200, {}) })).status, 'cancelled');
console.log('explanation poll PASS: pending→ready, expired, failed, retry on network error, timeout, cancel');

// V6 streaming: partials reported in order, then the final body
{
  const seq = [{ status: 'pending' }, { status: 'streaming', partial: 'This' }, { status: 'streaming', partial: 'This image' },
    { status: 'ready', explanation: 'This image is fake.', explanation_consistent: true }];
  const got = [];
  const sleeps = [];
  const r = await pollExplanation('s', {
    sleep: async (ms) => { sleeps.push(ms); }, intervalMs: 1500, streamIntervalMs: 300,
    onPartial: (t) => got.push(t), fetchImpl: async () => reply(200, seq.shift()),
  });
  assert.equal(r.status, 'ready');
  assert.deepEqual(got, ['This', 'This image']);
  assert.deepEqual(sleeps, [1500, 300, 300]);
  console.log('explanation poll PASS: streaming partials in order, fast interval while streaming');
}
