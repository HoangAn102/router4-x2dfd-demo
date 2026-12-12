// V7 A2 gate: run the real FE prepareUpload() in headless Chromium on the gate images, save what the browser would upload.
// node tools/v7/fe_prepare_run.mjs SRC_GATE_DIR OUT_DIR [MAX_SIDE]
//   every subdirectory of SRC_DIR (e.g. orig/ x4/ exif/, or 1mp/ 12mp/) is processed; OUT_DIR gets the same layout + prepare_timing.csv
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
// playwright-core is installed in extension/onnx_bench/node_modules of the main checkout (not in worktrees).
const require = createRequire(path.join(process.env.PLAYWRIGHT_DIR || path.join(process.env.HOME, 'hoangan/projects/router4-x2dfd-demo/extension/onnx_bench'), 'package.json'));
const { chromium } = require('playwright-core');

const [SRC, OUT, MAX = '1600'] = process.argv.slice(2);
const FE = new URL('../../web/frontend/src/', import.meta.url).pathname;
const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  let f = null;
  if (u === '/') { res.writeHead(200, { 'content-type': 'text/html' }); return res.end('<!doctype html><title>p</title>'); }
  if (u.startsWith('/src/')) f = path.join(FE, u.slice(5));
  if (u.startsWith('/img/')) f = path.join(SRC, u.slice(5));
  if (!f || !fs.existsSync(f)) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { 'content-type': f.endsWith('.js') ? 'text/javascript' : 'image/jpeg' });
  fs.createReadStream(f).pipe(res);
}).listen(0, '127.0.0.1');
await new Promise((r) => server.once('listening', r));
const base = `http://127.0.0.1:${server.address().port}`;
const exe = path.join(process.env.HOME, '.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell');
const browser = await chromium.launch({ executablePath: exe, headless: true, env: { ...process.env, LD_LIBRARY_PATH: process.env.BROWSER_LIBS || '' } });
const page = await browser.newPage();
await page.goto(base + '/');
const rows = ['variant,name,resized,from_w,from_h,to_w,to_h,bytes_in,bytes_out,prepare_ms'];
for (const variant of fs.readdirSync(SRC).filter((d) => fs.statSync(path.join(SRC, d)).isDirectory()).sort()) {
  const dir = path.join(SRC, variant);
  if (!fs.existsSync(dir)) continue;
  fs.mkdirSync(path.join(OUT, variant), { recursive: true });
  for (const name of fs.readdirSync(dir).filter((n) => n.endsWith('.jpg')).sort()) {
    const r = await page.evaluate(async ({ url, name, max }) => {
      const { prepareUpload } = await import('/src/prepareUpload.js');
      const blob = await (await fetch(url)).blob();
      const f = new File([blob], name, { type: 'image/jpeg' });
      const t0 = performance.now();
      const { file, info } = await prepareUpload(f, { maxSide: max });
      const buf = new Uint8Array(await file.arrayBuffer());
      const ms = performance.now() - t0;
      let s = ''; for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode(...buf.subarray(i, i + 0x8000));
      return { b64: btoa(s), info, ms, inBytes: blob.size };
    }, { url: `/img/${variant}/${name}`, name, max: Number(MAX) });
    const out = Buffer.from(r.b64, 'base64');
    fs.writeFileSync(path.join(OUT, variant, name), out);
    rows.push([variant, name, r.info.resized, ...(r.info.from || ['', '']), ...(r.info.to || ['', '']), r.inBytes, out.length, r.ms.toFixed(1)].join(','));
  }
}
fs.writeFileSync(path.join(OUT, 'prepare_timing.csv'), rows.join('\n') + '\n');
await browser.close(); server.close();
console.log('ok', rows.length - 1);
