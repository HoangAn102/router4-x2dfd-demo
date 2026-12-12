// node --test: Umeyama 2D (JS) = tham chiếu Python (tools/v6/tier1_device_ref.py); dstPoints; calibrate = np.interp.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { umeyama, dstPoints, calibrate } from '../tier1/tier1.js';

const ref = JSON.parse(fs.readFileSync(new URL('./fixtures/umeyama_ref.json', import.meta.url)));

test('dstPoints = Python', () => {
  const d = dstPoints();
  for (let i = 0; i < 5; i++) for (let j = 0; j < 2; j++) assert.ok(Math.abs(d[i][j] - ref.dst[i][j]) < 1e-9);
});

test('umeyama = Python trên 200 trường hợp (có phản xạ)', () => {
  let worst = 0;
  for (const c of ref.cases) {
    const [a, b, cc, d, e, f] = umeyama(c.src, ref.dst);
    const T = c.T, js = [[a, cc, e], [b, d, f]];
    const scale = Math.max(1, ...T.flat().map(Math.abs));
    for (let i = 0; i < 2; i++) for (let j = 0; j < 3; j++) worst = Math.max(worst, Math.abs(js[i][j] - T[i][j]) / scale);
  }
  assert.ok(worst < 1e-9, `max rel Δ ${worst}`);
});

test('calibrate = np.interp (clip ngoài biên)', () => {
  const cal = { x: [0.1, 0.5, 0.9], y: [0.2, 0.6, 0.7] };
  assert.equal(calibrate(0, cal), 0.2);
  assert.equal(calibrate(1, cal), 0.7);
  assert.ok(Math.abs(calibrate(0.3, cal) - 0.4) < 1e-12);
  assert.ok(Math.abs(calibrate(0.7, cal) - 0.65) < 1e-12);
});
