// E2E 0.3.0 (C4/C5): nạp gói 0.3.0 vào Chromium đầy đủ (--headless=new); máy chủ giả = messenger.com:PORT (cùng phục vụ
// trang test, /api/v1/models/<tệp> từ MODEL_DIR và /api/v1/analyze/image trả REAL). apiBase đặt về máy chủ giả.
//   node tests/e2e_v030.mjs EXT_DIR SITE_DIR MODEL_DIR OUT_DIR
// SITE_DIR: fake.jpg (B ≥ t_high), real.jpg (t_low ≤ B < t_high ⇒ KHÔNG CHẮC), real_low.jpg (B < t_low ⇒ không hiện), noface.png, fake.webm.
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
const require = createRequire(process.env.PLAYWRIGHT_DIR ? process.env.PLAYWRIGHT_DIR + '/package.json' : new URL('../../onnx_bench/package.json', import.meta.url));
const { chromium } = require('playwright-core');

const [EXT, SITE, MODELS, OUT] = process.argv.slice(2);
let posts = 0;
fs.mkdirSync(OUT, { recursive: true });
const types = { '.html': 'text/html', '.jpg': 'image/jpeg', '.png': 'image/png', '.webm': 'video/webm' };
const PAGE = `<!doctype html><html><head><meta charset="utf-8"><title>test</title></head><body style="margin:0">
<div style="display:flex;flex-wrap:wrap;gap:12px;padding:12px">
<img id="fake" src="/fake.jpg" style="width:480px"><img id="real" src="/real.jpg" style="width:480px">
<img id="reallow" src="/real_low.jpg" style="width:400px"><img id="noface" src="/noface.png" style="width:300px"><img id="tiny" src="/fake.jpg" style="width:60px">
<video id="vid" src="/fake.webm" muted autoplay loop playsinline style="width:480px"></video></div></body></html>`;
const log = [];
const srv = http.createServer((req, res) => {
  const u = req.url.split('?')[0];
  log.push(`${req.headers.host} ${u}`);
  if (u === '/' || u === '/test.html') { res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end(PAGE); }
  if (u.startsWith('/api/v1/models/')) {
    const f = path.join(MODELS, path.basename(u));
    if (!fs.existsSync(f)) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': fs.statSync(f).size, 'Access-Control-Allow-Origin': '*' });
    return fs.createReadStream(f).pipe(res);
  }
  if (u === '/api/v1/analyze/image' && req.method === 'POST') {
    posts += 1; req.resume();
    return req.on('end', () => { res.writeHead(200, { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*' });
      res.end(JSON.stringify({ request_id: 'e2e', final: { verdict: 'REAL', verdict_3: 'REAL', continuous_score: 0.05 } })); });
  }
  fs.readFile(path.join(SITE, path.basename(u)), (e, d) => {
    if (e) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { 'Content-Type': types[path.extname(u)] || 'application/octet-stream' });
    res.end(d);
  });
});
await new Promise(r => srv.listen(0, '127.0.0.1', r));
const port = srv.address().port;
const exe = process.env.CHROME_EXE || path.join(os.homedir(), '.cache/ms-playwright/chromium-1243/chrome-linux64/chrome');
const user = fs.mkdtempSync(path.join(os.tmpdir(), 'sv-e2e-'));
const ctx = await chromium.launchPersistentContext(user, {
  executablePath: exe, headless: false, viewport: { width: 1400, height: 1000 },
  env: { ...process.env, LD_LIBRARY_PATH: process.env.BROWSER_LIBS || '' },
  args: ['--headless=new', `--disable-extensions-except=${EXT}`, `--load-extension=${EXT}`,
    '--host-resolver-rules=MAP messenger.com 127.0.0.1, MAP example.org 127.0.0.1'],
});
const res = { checks: {} };
const ok = (k, v, info) => { res.checks[k] = { pass: !!v, info }; console.log(v ? 'PASS' : 'FAIL', k, info ?? ''); };
try {
  let [sw] = ctx.serviceWorkers();
  sw ||= await ctx.waitForEvent('serviceworker', { timeout: 30000 });
  for (let k = 0; k < 60; k++) {   // service worker vừa khởi động có thể chưa có API chrome.* ⇒ chờ
    const ready = await sw.evaluate(() => typeof chrome === 'object' && !!chrome.storage).catch(() => false);
    if (ready) break;
    await new Promise(r => setTimeout(r, 500));
    sw = ctx.serviceWorkers().find(w => w.url().endsWith('/background.js')) || sw;
  }
  await sw.evaluate((b) => chrome.storage.sync.set({ mock: true, apiBase: b }), `http://messenger.com:${port}`);
  await new Promise(r => setTimeout(r, 1500));
  const reg = await sw.evaluate(() => chrome.scripting.getRegisteredContentScripts());
  res.registered = reg;
  ok('content script đăng ký cho 3 trang mặc định', reg.length === 1 && ['messenger.com', 'facebook.com', 'chat.zalo.me'].every(s => reg[0].matches.some(m => m.includes(s))), reg[0]?.matches);
  ok('không đăng ký cho example.org', !reg.some(r => r.matches.some(m => m.includes('example.org'))));

  const page = await ctx.newPage();
  const t0 = Date.now();
  await page.goto(`http://messenger.com:${port}/test.html`);
  await page.waitForSelector('#fake[data-safevision="fake"]', { timeout: 300000 }).catch(() => {});
  res.ms_to_first_alert = Date.now() - t0;   // gồm tải mô hình lần đầu (mô hình tầng 1 qua localhost)
  await page.waitForTimeout(12000);
  const ids = ['fake', 'real', 'reallow', 'noface', 'tiny', 'vid'];
  const st = await page.evaluate((ids) => Object.fromEntries(ids.map(id => [id, document.getElementById(id).dataset.safevision || null])), ids);
  const badges = await page.locator('.safevision-badge').count();
  const yellow = await page.locator('.safevision-badge').allTextContents();
  await page.screenshot({ path: path.join(OUT, 'messenger_on.png') });
  res.state_on = st; res.badges = yellow;
  const modelFile = JSON.parse(fs.readFileSync(path.join(EXT, 'tier1', 'config.json'))).models.blending.file;
  const dl = () => log.filter(l => l.endsWith(`/api/v1/models/${modelFile}`)).length;
  ok('mô hình tải lần đầu từ máy chủ (1 lần)', dl() === 1, dl());
  const ms = await sw.evaluate(() => chrome.storage.local.get('modelStatus'));
  ok('trạng thái mô hình = sẵn sàng', JSON.stringify(ms).includes('ready'), JSON.stringify(ms).slice(0, 200));
  ok('ảnh giả: viền đỏ', st.fake === 'fake', `${res.ms_to_first_alert} ms`);
  ok('ảnh t_low ≤ B < t_high: nhãn vàng KHÔNG CHẮC', st.real === 'uncertain' && yellow.some(t => t.includes('KHÔNG CHẮC')), st.real);
  ok('ảnh thật B < t_low: không hiện gì', st.reallow === null, st.reallow);
  ok('ảnh không có mặt / < 96 px: bỏ qua', st.noface === null && st.tiny === null);
  ok('video giả: viền đỏ', st.vid === 'fake');
  ok('số nhãn = số phần tử được đánh dấu', badges === Object.values(st).filter(v => v).length, badges);
  ok('mặc định không gửi ảnh nào lên máy chủ', posts === 0, posts);

  // tải lại trang ⇒ mô hình lấy từ bộ nhớ đệm, không tải lại
  await page.reload(); await page.waitForTimeout(15000);
  ok('mở lại: mô hình từ bộ nhớ đệm (không tải lại)', dl() === 1, dl());

  // bật "gửi ảnh không chắc" ⇒ chỉ ảnh không chắc được gửi; máy chủ (giả) trả THẬT ⇒ bỏ nhãn vàng
  await sw.evaluate(() => chrome.storage.sync.set({ sendUncertain: true, mock: false }));
  const p3 = await ctx.newPage();
  await p3.goto(`http://messenger.com:${port}/test.html`);
  await p3.waitForTimeout(20000);
  const st3 = await p3.evaluate((ids) => Object.fromEntries(ids.map(id => [id, document.getElementById(id).dataset.safevision || null])), ids);
  res.state_send = st3; res.posts = posts;
  ok('bật gửi: chỉ ảnh không chắc được gửi; máy chủ THẬT ⇒ không nhãn', posts >= 1 && posts <= 2 && st3.real === null && st3.fake === 'fake', { posts, st3 });
  await sw.evaluate(() => chrome.storage.sync.set({ sendUncertain: false, mock: true }));
  await p3.close();

  // 4. "Vì sao?" ⇒ cửa sổ result.html (chế độ thử, không gửi ảnh)
  const popupP = ctx.waitForEvent('page', { timeout: 15000 }).catch(() => null);
  await page.locator('.safevision-badge button', { hasText: 'Vì sao?' }).first().click();
  let pop = await popupP;
  if (pop) await pop.waitForURL(/result\.html/, { timeout: 10000 }).catch(() => {});   // sự kiện 'page' đến khi URL còn rỗng
  if (!pop) {   // một số bản headless không phát sự kiện 'page' cho cửa sổ popup của extension ⇒ hỏi thẳng chrome.tabs
    const urls = await sw.evaluate(() => chrome.tabs.query({}).then(ts => ts.map(t => t.url || t.pendingUrl)));
    res.tabs_after_why = urls;
    pop = ctx.pages().find(p => p.url().includes('result.html')) || null;
    ok('"Vì sao?" mở result.html', urls.some(u => (u || '').includes('result.html')), urls);
  } else {
    ok('"Vì sao?" mở result.html', pop.url().includes('result.html'), pop.url());
  }
  if (pop) { await pop.waitForTimeout(3000); await pop.screenshot({ path: path.join(OUT, 'why_result.png') }); await pop.close(); }

  // 2. tắt trang ⇒ bỏ viền
  await sw.evaluate(() => chrome.storage.sync.get('sites').then(({ sites }) => chrome.storage.sync.set({ sites: { ...sites, 'messenger.com': false } })));
  await page.waitForTimeout(1500);
  const off = await page.evaluate(() => document.querySelectorAll('[data-safevision]').length + document.querySelectorAll('.safevision-badge').length);
  ok('tắt trang ⇒ viền/nhãn biến mất', off === 0, off);
  const reg2 = await sw.evaluate(() => chrome.scripting.getRegisteredContentScripts());
  ok('tắt trang ⇒ bỏ đăng ký messenger.com', !reg2.some(r => r.matches.some(m => m.includes('messenger.com'))), reg2[0]?.matches);

  // 3. example.org không bật
  const p2 = await ctx.newPage();
  await p2.goto(`http://example.org:${port}/test.html`);
  await p2.waitForTimeout(8000);
  const n2 = await p2.evaluate(() => document.querySelectorAll('[data-safevision], .safevision-badge').length);
  ok('trang không bật: không có gì', n2 === 0, n2);
} catch (e) {
  ok('không lỗi', false, String(e));
} finally {
  res.requests = log;
  res.pass = Object.values(res.checks).every(c => c.pass);
  fs.writeFileSync(path.join(OUT, 'e2e.json'), JSON.stringify(res, null, 1));
  console.log(res.pass ? 'E2E ĐẠT' : 'E2E KHÔNG ĐẠT', `${Object.values(res.checks).filter(c => c.pass).length}/${Object.keys(res.checks).length}`);
  await ctx.close();
  srv.close();
  fs.rmSync(user, { recursive: true, force: true });
  process.exit(res.pass ? 0 : 1);
}
