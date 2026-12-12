// So decodeYunet (JS, onnxruntime-web wasm trong node) với cv2.FaceDetectorYN trên CÙNG tensor letterbox.
// node tests/yunet_parity.mjs YUNET_ONNX DIR   (DIR có x.f32 [n,3,640,640] BGR và ref.json do Python tạo)
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { decodeYunet } from '../tier1/tier1.js';
const require = createRequire(new URL('../../onnx_bench/package.json', import.meta.url));
const ort = require('onnxruntime-web');
const [MODEL, DIR] = process.argv.slice(2);
ort.env.wasm.numThreads = 1;
const s = await ort.InferenceSession.create(fs.readFileSync(MODEL).buffer, { executionProviders: ['wasm'] });
const ref = JSON.parse(fs.readFileSync(path.join(DIR, 'ref.json')));
const X = new Float32Array(fs.readFileSync(path.join(DIR, 'x.f32')).buffer.slice(0));
const N = 3 * 640 * 640;
let countSame = 0, worstBox = 0, worstKps = 0, worstScore = 0;
for (let i = 0; i < ref.n; i++) {
  const out = await s.run({ input: new ort.Tensor('float32', X.slice(i * N, (i + 1) * N), [1, 3, 640, 640]) });
  const js = decodeYunet(out), py = ref.faces[i];
  if (js.length === py.length) countSame++;
  // so mặt lớn nhất
  if (js.length && py.length) {
    const a = js.reduce((p, q) => (q.box[2] * q.box[3] > p.box[2] * p.box[3] ? q : p));
    const b = py.reduce((p, q) => (q[2] * q[3] > p[2] * p[3] ? q : p));
    for (let k = 0; k < 4; k++) worstBox = Math.max(worstBox, Math.abs(a.box[k] - b[k]));
    for (let k = 0; k < 10; k++) worstKps = Math.max(worstKps, Math.abs(a.kps[k >> 1][k & 1] - b[4 + k]));
    worstScore = Math.max(worstScore, Math.abs(a.score - b[14]));
  }
}
const res = { n: ref.n, same_face_count: countSame, max_abs_box_px: worstBox, max_abs_kps_px: worstKps, max_abs_score: worstScore };
console.log(JSON.stringify(res));
if (countSame !== ref.n || worstKps > 0.05) process.exit(1);
