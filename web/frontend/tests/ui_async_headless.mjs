// V5 option C: kiểm giao diện bản build (dist/) với /gpu-api giả: kết luận hiện trước, lời giải thích sau.
// BROWSER_LIBS=... PLAYWRIGHT_CORE=/path/to/playwright-core node tests/ui_async_headless.mjs IMAGE OUT_DIR
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
const { chromium } = await import(process.env.PLAYWRIGHT_CORE);
const [IMG, OUT] = process.argv.slice(2);
const DIST = path.resolve('dist');
let asked = 0;
const json = (r, o, s = 200) => { r.writeHead(s, { 'Content-Type': 'application/json' }); r.end(JSON.stringify(o)); };
const srv = http.createServer((q, r) => {
  const u = q.url.split('?')[0];
  if (u === '/gpu-api/api/v1/health') return json(r, { status: 'alive', run_mode: 'live' });
  if (u === '/gpu-api/api/v1/ready') return json(r, { all_ready: true });
  if (u === '/gpu-api/api/v1/analyze/image') {
    q.resume(); q.on('end', () => json(r, {
      request_id: 'req-123', status: 'ok', media_type: 'image',
      router: { selected_expert: 'blending', selected_alias: 'Blending', router_confidence: 0.7, margin: 0.4 },
      expert: { name: 'blending', raw_score: 0.9, calibrated_score: 0.85, score_direction: 'fake_probability' },
      final: { verdict: 'FAKE', fake_probability: 0.83, real_probability: 0.17, continuous_score: 0.83, decision_threshold: 0.4610168,
        on_template: true, explanation: null, explanation_consistent: null,
        // V7 B2: VERDICT3=REAL|UNCERTAIN|FAKE adds the three-label display fields
        ...(process.env.VERDICT3 ? { verdict_3: process.env.VERDICT3, three_label_thresholds: { t_low: 0.11757214, t_high: 0.8976953 } } : {}) },
      reliability: { level: 'normal', reasons: [] }, timing_ms: { routing: 0.1, expert_inference: 150, x2dfd_inference: 300, total: 460 },
      provenance: { mode: 'live_server', llava_uses_image: 'true', explanation_status: 'pending' } }));
    return;
  }
  if (u === '/gpu-api/api/v1/analyze/explanation/req-123') {
    asked += 1;
    const STREAM = process.env.STREAM === '1';
    if (asked < 3) return json(r, { request_id: 'req-123', status: 'pending', verdict: 'FAKE', explanation: null, explanation_consistent: null });
    if (STREAM && asked < 8) return json(r, { request_id: 'req-123', status: 'streaming', verdict: 'FAKE', explanation: null,
      explanation_consistent: null, partial: 'This image is fake. The face'.slice(0, 6 + 4 * (asked - 3)) });
    return json(r, { request_id: 'req-123', status: 'ready', verdict: 'FAKE', explanation: 'This image is fake. The face boundary shows blending artifacts.', explanation_consistent: true });
  }
  const f = path.join(DIST, u === '/' ? 'index.html' : u);
  if (!f.startsWith(DIST) || !fs.existsSync(f)) { r.writeHead(404); r.end(); return; }
  r.writeHead(200, { 'Content-Type': { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml' }[path.extname(f)] || 'application/octet-stream' });
  r.end(fs.readFileSync(f));
});
await new Promise(res => srv.listen(0, '127.0.0.1', res));
const exe = path.join(process.env.HOME, '.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell');
const browser = await chromium.launch({ executablePath: exe, env: { ...process.env, LD_LIBRARY_PATH: process.env.BROWSER_LIBS || '' } });
const page = await browser.newPage({ viewport: { width: 1200, height: 1400 } });
const errs = []; page.on('pageerror', e => errs.push(e.message));
await page.goto(`http://127.0.0.1:${srv.address().port}/`);
await page.setInputFiles('input[type=file]', IMG);
await page.click('button.btn-primary');
await page.waitForSelector('.verdict-banner', { timeout: 15000 });
const pendingShown = await page.getByText('Đang tạo lời giải thích').count();
await page.screenshot({ path: path.join(OUT, 'fe_async_pending.png'), fullPage: true });
let streamingShown = false;
if (process.env.STREAM === '1') {
  await page.waitForSelector('.streaming-text', { timeout: 15000 });
  streamingShown = true;
  await page.screenshot({ path: path.join(OUT, 'fe_stream_partial.png'), fullPage: true });
}
await page.waitForSelector('.explanation-body:not(.streaming-text)', { timeout: 20000 });
const thr = await page.getByText('46.1%').count();
await page.screenshot({ path: path.join(OUT, 'fe_async_ready.png'), fullPage: true });
const res = { streaming_shown: streamingShown, verdict_banner_first: true, pending_placeholder: pendingShown > 0, explanation_after_polls: asked, threshold_shown_46_1: thr > 0, page_errors: errs };
console.log(JSON.stringify(res));
await browser.close(); srv.close();
process.exit((process.env.STREAM !== '1' || streamingShown) && res.pending_placeholder && asked >= 3 && thr > 0 && !errs.length ? 0 : 1);
