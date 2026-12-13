import test from 'node:test';
import assert from 'node:assert/strict';
import { label3Of, Tier1, calibrate } from '../tier1/tier1.js';

test('ba nhãn trên máy: ≥ t_high giả, < t_low thật, giữa = không chắc; thiếu t_low ⇒ hai nhãn như bản cũ', () => {
  assert.equal(label3Of(0.9, 0.3, 0.68), 'fake');
  assert.equal(label3Of(0.68, 0.3, 0.68), 'fake');
  assert.equal(label3Of(0.5, 0.3, 0.68), 'uncertain');
  assert.equal(label3Of(0.3, 0.3, 0.68), 'uncertain');
  assert.equal(label3Of(0.29, 0.3, 0.68), 'real');
  assert.equal(label3Of(0.5, null, 0.68), 'real');
  const agg = Tier1.aggregate([{ face: true, B: 0.5 }, { face: true, B: 0.6 }, { face: false }], 0.68, 0.3);
  assert.equal(agg.label3, 'uncertain'); assert.equal(agg.alert, false); assert.equal(agg.n, 2);
});

test('không có calibrator (học trò C3) ⇒ điểm giữ nguyên', () => {
  assert.equal(calibrate(0.37, null), 0.37);
  assert.equal(calibrate(0.5, { x: [0, 1], y: [0.2, 0.4] }), 0.30000000000000004);
});
