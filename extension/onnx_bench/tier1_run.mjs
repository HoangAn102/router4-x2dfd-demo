// Chạy tier1_bench.html (Chromium headless, playwright-core). Ảnh từ DIR/scores.csv (pipeline tham chiếu Python).
// node tier1_run.mjs TIER1_BUILD_DIR SCORES_CSV OUT_JSON THREADS STEP
// TIER1_BUILD_DIR chứa tier1.js, config.json, yunet.onnx, blending.onnx. CPU: đo /proc/<pid>/stat của mọi tiến trình trình duyệt.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';
import { chromium } from 'playwright-core';

const [T1, CSV, OUT, THREADS = '1', STEP = '6'] = process.argv.slice(2);
const HERE = path.dirname(new URL(import.meta.url).pathname);
const lines = fs.readFileSync(CSV, 'utf8').trim().split('\n');
const head = lines[0].split(',');
const pi = head.indexOf('path'), ii = head.indexOf('i');
const rows = lines.slice(1).map(l => l.split(','));   // path không có dấu phẩy
const paths = Object.fromEntries(rows.map(r => [r[ii], r[pi]]));
const ids = rows.map(r => r[ii]).filter((_, k) => k % parseInt(STEP, 10) === 0);
const types = { '.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };
const srv = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  let f;
  if (u.startsWith('/tier1/')) f = path.join(T1, path.basename(u));
  else if (u.startsWith('/img/')) f = paths[path.basename(u)];
  else if (u.startsWith('/ort/')) f = path.join(HERE, 'node_modules/onnxruntime-web/dist', path.basename(u));
  else f = path.join(HERE, 'tier1_bench.html');
  fs.readFile(f, (e, d) => {
    if (e) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, { 'Content-Type': types[path.extname(f)] || 'application/octet-stream',
      'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' });
    res.end(d);
  });
});
await new Promise(r => srv.listen(0, '127.0.0.1', r));
const exe = process.env.BROWSER_EXE || path.join(process.env.HOME, '.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell');
const browser = await chromium.launch({ executablePath: exe, headless: true, env: { ...process.env, LD_LIBRARY_PATH: process.env.BROWSER_LIBS || '' } });
const page = await browser.newPage();
page.on('console', m => console.log('[page]', m.text()));
await page.goto(`http://127.0.0.1:${srv.address().port}/tier1_bench.html?threads=${THREADS}`);
const tick = parseInt(execSync('getconf CLK_TCK').toString(), 10);
const cpu = () => {   // tổng utime+stime (giây) của mọi tiến trình con cháu của node này (trình duyệt + renderer + GPU proc)
  const par = {};
  for (const d of fs.readdirSync('/proc')) {
    if (!/^\d+$/.test(d)) continue;
    try { const st = fs.readFileSync(`/proc/${d}/stat`, 'utf8').split(') ')[1].split(' '); par[d] = { pp: st[1], t: (+st[11] + +st[12]) / tick }; } catch {}
  }
  const isDesc = p => { for (let k = 0; k < 50 && p && par[p]; k++) { p = par[p].pp; if (p === String(process.pid)) return true; } return false; };
  let s = 0;
  for (const p in par) if (isDesc(p)) s += par[p].t;
  return s;
};
const c0 = cpu(), w0 = Date.now();
const result = await page.evaluate(ids => window.runBench(ids), ids);
result.cpu_s = cpu() - c0; result.wall_s = (Date.now() - w0) / 1000; result.n = ids.length;
result.userAgent = await page.evaluate(() => navigator.userAgent);
result.hardwareConcurrency = await page.evaluate(() => navigator.hardwareConcurrency);
fs.writeFileSync(OUT, JSON.stringify(result, null, 1));
console.log(JSON.stringify({ n: result.n, loadMs: result.loadMs, wall_s: result.wall_s, cpu_s: result.cpu_s, threads: result.threads }));
await browser.close();
srv.close();
