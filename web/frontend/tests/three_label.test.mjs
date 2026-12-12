import assert from 'node:assert/strict';
import { threeLabelView } from '../src/threeLabel.js';

const t = { t_low: 0.11757214, t_high: 0.8976953 };
assert.equal(threeLabelView({ verdict: 'FAKE' }), null);
assert.equal(threeLabelView(null), null);
const u = threeLabelView({ verdict: 'REAL', verdict_3: 'UNCERTAIN', three_label_thresholds: t });
assert.equal(u.kind, 'uncertain'); assert.equal(u.title, 'KHÔNG CHẮC');
assert.equal(u.note, 'Hãy gọi điện xác minh trực tiếp với người thân');
assert.equal(u.thresholdText, 'Thật < 11.8% ≤ Không chắc < 89.8% ≤ Giả');
const r = threeLabelView({ verdict_3: 'REAL', three_label_thresholds: t });
assert.equal(r.title, 'THẬT'); assert.equal(r.note, 'Không có hệ thống nào đúng 100%');
const f = threeLabelView({ verdict_3: 'FAKE', three_label_thresholds: t });
assert.equal(f.title, 'GIẢ'); assert.equal(f.note, null); assert.equal(f.kind, 'fake');
console.log('three label PASS: off → null, UNCERTAIN yellow + call-to-verify, REAL + disclaimer, FAKE');
