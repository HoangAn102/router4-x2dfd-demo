import { test } from 'node:test';
import assert from 'node:assert/strict';
import { analyzeImage, waitExplanation, present, explanationNote } from '../api.js';
import { mockFetch } from '../mock.js';

const blob = n => new Blob([new Uint8Array(n)], { type: 'image/png' });
const fast = { sleep: () => new Promise(r => setTimeout(r, 5)) };

test('async: kết luận trước, lời giải thích sau', async () => {
  const f = mockFetch({ async: true, delayMs: 0 });
  const r = await analyzeImage(blob(1001), { fetchImpl: f, apiBase: 'https://x' });
  const v = present(r);
  assert.equal(v.tone, 'fake');
  assert.equal(v.score, '87%');
  assert.equal(v.explanationPending, true);
  assert.equal(v.explanation, null);
  const e = await waitExplanation(r.request_id, { fetchImpl: f, apiBase: 'https://x', intervalMs: 100, ...fast });
  assert.equal(e.status, 'ready');
  assert.match(e.explanation, /^This image is fake/);
});

test('đồng bộ: lời giải thích có sẵn', async () => {
  const f = mockFetch({ async: false, delayMs: 0 });
  const v = present(await analyzeImage(blob(1000), { fetchImpl: f, apiBase: 'https://x' }));
  assert.equal(v.tone, 'real');
  assert.equal(v.explanationPending, false);
  assert.match(v.explanation, /^This image is real/);
});

test('lỗi NO_FACE_DETECTED → thông báo tiếng Việt', async () => {
  const f = mockFetch({ delayMs: 0 });
  await assert.rejects(analyzeImage(blob(10), { fetchImpl: f, apiBase: 'https://x' }),
    e => e.code === 'NO_FACE_DETECTED' && /khuôn mặt/.test(e.message));
});

test('id hết hạn → expired', async () => {
  const f = mockFetch({ delayMs: 0 });
  const e = await waitExplanation('nope', { fetchImpl: f, apiBase: 'https://x', ...fast });
  assert.equal(e.status, 'expired');
});

test('ghi chú lời giải thích theo R7 và llava_uses_image', () => {
  assert.ok(explanationNote(false, true).some(t => /không nhất quán/.test(t)));
  assert.ok(explanationNote(true, false).some(t => /không phân tích trực tiếp/.test(t)));
  const low = present({ final: { verdict: 'REAL', fake_probability: 0.2, decision_threshold: 0.46 }, reliability: { level: 'low' }, provenance: {} });
  assert.ok(low.notes[0].includes('Độ tin cậy thấp'));
});

test('URL API gọi đúng đường dẫn', async () => {
  const seen = [];
  const f = async (url, init) => { seen.push([url, init?.method]); return new Response(JSON.stringify({ status: 'pending' }), { status: 200 }); };
  await analyzeImage(blob(5), { fetchImpl: f, apiBase: 'https://h/gpu-api' }).catch(() => {});
  assert.deepEqual(seen[0], ['https://h/gpu-api/api/v1/analyze/image', 'POST']);
});
