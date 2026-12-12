// V6 Task 4: chạy bench.html trong Chromium headless (playwright-core), phục vụ model/ảnh qua HTTP cục bộ.
// node serve_and_run.mjs ONNX_DIR OUT_JSON
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright-core';

const [ONNX_DIR, OUT] = process.argv.slice(2);
const HERE = path.dirname(new URL(import.meta.url).pathname);
const ref = JSON.parse(fs.readFileSync(path.join(ONNX_DIR, 'ref.json')));
const types = { '.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm',
  '.json': 'application/json', '.png': 'image/png', '.onnx': 'application/octet-stream', '.f32': 'application/octet-stream' };
const srv = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  let f;
  if (u.startsWith('/models/')) f = path.join(ONNX_DIR, path.basename(u));
  else if (u.startsWith('/img/')) f = ref.images[parseInt(path.basename(u), 10)];
  else if (u.startsWith('/ort/')) f = path.join(HERE, 'node_modules/onnxruntime-web/dist', path.basename(u));
  else f = path.join(HERE, path.basename(u) || 'bench.html');
  fs.readFile(f, (e, d) => {
    if (e) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, { 'Content-Type': types[path.extname(f)] || 'application/octet-stream',
      'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' });
    res.end(d);
  });
});
await new Promise(r => srv.listen(0, '127.0.0.1', r));
const port = srv.address().port;
const exe = process.env.BROWSER_EXE || path.join(process.env.HOME, '.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell');
const browser = await chromium.launch({ executablePath: exe, headless: true, env: { ...process.env, LD_LIBRARY_PATH: process.env.BROWSER_LIBS || '' } });
const page = await browser.newPage();
page.on('console', m => console.log('[page]', m.text()));
await page.goto(`http://127.0.0.1:${port}/bench.html`);
const result = await page.evaluate(() => window.runBench(), { timeout: 0 });
result.userAgent = await page.evaluate(() => navigator.userAgent);
result.hardwareConcurrency = await page.evaluate(() => navigator.hardwareConcurrency);
fs.writeFileSync(OUT, JSON.stringify(result, null, 1));
console.log(JSON.stringify(result.summary, null, 1));
await browser.close();
srv.close();
