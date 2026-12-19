// Điểm tầng 1 (B) của hai gói addon trên cùng các ảnh (Chromium, onnxruntime-web wasm 1 luồng, đúng tier1.js + config +
// mô hình của từng gói). Dùng cho 0.4.0: phải giống 0.3.0 (student_cam.onnx = student.onnx + đầu ra cam).
//   node tests/tier1_parity.mjs PKG_A MODELS_A PKG_B MODELS_B IMG_DIR OUT_JSON
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
const require = createRequire(process.env.PLAYWRIGHT_DIR ? process.env.PLAYWRIGHT_DIR + '/package.json' : new URL('../../onnx_bench/package.json', import.meta.url));
const { chromium } = require('playwright-core');

const [PA, MA, PB, MB, IMG, OUT] = process.argv.slice(2);
const imgs = fs.readdirSync(IMG).filter(f => /\.(jpe?g|png)$/i.test(f)).sort();
const types = { '.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };
const roots = { a: [PA, MA], b: [PB, MB] };
const PAGE = `<!doctype html><meta charset="utf-8"><script type="module">
window.run = async (k, names) => {
  const ort = await import('/' + k + '/pkg/ort/ort.wasm.min.mjs');
  ort.env.wasm.wasmPaths = location.origin + '/' + k + '/pkg/ort/'; ort.env.wasm.numThreads = 1;
  const { Tier1 } = await import('/' + k + '/pkg/tier1/tier1.js');
  const t = await Tier1.create(ort, '/' + k + '/pkg/tier1', { loadModel: async (s) => new Uint8Array(await (await fetch('/' + k + '/models/' + s.file)).arrayBuffer()) });
  const out = {};
  for (const n of names) {
    const bmp = await createImageBitmap(await (await fetch('/img/' + n)).blob());
    const r = await t.analyze(bmp, bmp.width, bmp.height, { detail: true });
    out[n] = { face: r.face, B: r.B ?? null, label3: r.label3 ?? null, cam: !!r.cam, ms: r.ms?.total ?? null };
    if (window.DUMP && r.crop) { const c = document.createElement('canvas'); c.width = r.crop.width; c.height = r.crop.height; c.getContext('2d').drawImage(r.crop, 0, 0); out[n].png = c.toDataURL('image/png'); }
  }
  return { version: t.cfg.version, model: t.cfg.models.blending.file, out };
};
</script>`;
const srv = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  let f = null;
  const m = u.match(/^\/(a|b)\/(pkg|models)\/(.+)$/);
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end(PAGE); }
  if (m) f = path.join(roots[m[1]][m[2] === 'pkg' ? 0 : 1], m[3]);
  else if (u.startsWith('/img/')) f = path.join(IMG, path.basename(u));
  if (!f) { res.writeHead(404); return res.end(); }
  fs.readFile(f, (e, d) => { if (e) { res.writeHead(404); return res.end(); } res.writeHead(200, { 'Content-Type': types[path.extname(f)] || 'application/octet-stream' }); res.end(d); });
});
await new Promise(r => srv.listen(0, '127.0.0.1', r));
const exe = process.env.CHROME_EXE || path.join(os.homedir(), '.cache/ms-playwright/chromium-1243/chrome-linux64/chrome');
const browser = await chromium.launch({ executablePath: exe, headless: true, env: { ...process.env, LD_LIBRARY_PATH: process.env.BROWSER_LIBS || '' } });
const page = await browser.newPage();
await page.goto(`http://127.0.0.1:${srv.address().port}/`);
await page.waitForFunction(() => typeof window.run === 'function');
if (process.env.DUMP_CROPS) await page.evaluate(() => { window.DUMP = true; });
const A = await page.evaluate(([n]) => window.run('a', n), [imgs]);
const B = await page.evaluate(([n]) => window.run('b', n), [imgs]);
if (process.env.DUMP_CROPS) {
  fs.mkdirSync(process.env.DUMP_CROPS, { recursive: true });
  for (const [k, v] of Object.entries(B.out)) if (v.png) { fs.writeFileSync(path.join(process.env.DUMP_CROPS, k.replace(/\.\w+$/, '.png')), Buffer.from(v.png.split(',')[1], 'base64')); delete v.png; }
  for (const v of Object.values(A.out)) delete v.png;
}
let maxd = 0, lab = 0, face = 0, n = 0;
for (const k of imgs) {
  const a = A.out[k], b = B.out[k];
  if (a.face !== b.face) continue;
  face++;
  if (!a.face) continue;
  n++; maxd = Math.max(maxd, Math.abs(a.B - b.B)); if (a.label3 === b.label3) lab++;
}
const res = { images: imgs.length, a: { version: A.version, model: A.model }, b: { version: B.version, model: B.model },
  face_same: face, with_face: n, label3_same: lab, max_abs_dB: maxd, cam_in_b: Object.values(B.out).filter(x => x.cam).length, per_image: { a: A.out, b: B.out } };
fs.writeFileSync(OUT, JSON.stringify(res, null, 1));
console.log(JSON.stringify({ ...res, per_image: undefined }));
await browser.close(); srv.close();
process.exit(face === imgs.length && lab === n && maxd < 1e-6 ? 0 : 1);
