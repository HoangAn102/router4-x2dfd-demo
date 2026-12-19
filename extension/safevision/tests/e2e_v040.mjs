// E2E 0.4.0: một cú bấm (🛡 / Alt+S), tự quét, đồng ý / từ chối gửi ô mặt, stream lời giải thích, mất mạng, tải lại extension.
// Chromium đầy đủ (--headless=new). Máy chủ giả = messenger.com:PORT (trang test, /api/v1/models/<tệp> từ MODEL_DIR,
// POST /api/v1/analyze/image ghi lại tệp nhận được, GET /api/v1/analyze/explanation/<id> giả lập stream).
//   node tests/e2e_v040.mjs EXT_DIR SITE_DIR MODEL_DIR OUT_DIR [N_SPEED=20]
// SITE_DIR: fake.jpg, real.jpg, real_low.jpg, noface.png (như e2e_v030).
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
const require = createRequire(process.env.PLAYWRIGHT_DIR ? process.env.PLAYWRIGHT_DIR + '/package.json' : new URL('../../onnx_bench/package.json', import.meta.url));
const { chromium } = require('playwright-core');

const [EXT, SITE, MODELS, OUT, NSP = '20'] = process.argv.slice(2);
fs.mkdirSync(OUT, { recursive: true });
const sleep = ms => new Promise(r => setTimeout(r, ms));
const posts = [];               // { bytes, png: {w,h} | null, at }
let explainCalls = 0, failAnalyze = false;
const STREAM = ['The face shows', 'The face shows smooth, waxy skin', 'The face shows smooth, waxy skin and blurred hair edges', 'The face shows smooth, waxy skin and blurred hair edges, typical of blending.'];
const streams = new Map();      // request_id → số lần hỏi
const PAGE = `<!doctype html><html><head><meta charset="utf-8"><title>test</title></head><body style="margin:0">
<div style="display:flex;flex-wrap:wrap;gap:12px;padding:12px">
<a href="#clicked" id="link"><img id="fake" src="/fake.jpg" style="width:420px"></a><img id="real" src="/real.jpg" style="width:420px">
<img id="reallow" src="/real_low.jpg" style="width:360px"><img id="noface" src="/noface.png" style="width:300px"><img id="tiny" src="/fake.jpg?t" style="width:60px">
</div><div id="far" style="margin-top:3000px"><img id="offscreen" src="/real.jpg?far" style="width:300px"></div></body></html>`;
const SPEED = n => `<!doctype html><html><head><meta charset="utf-8"></head><body style="margin:0">` +
  Array.from({ length: n }, (_, k) => `<img id="s${k}" src="/${k % 2 ? 'real' : 'fake'}.jpg?v=${k}" style="width:300px;display:block;margin:8px">`).join('') + '</body></html>';
const types = { '.jpg': 'image/jpeg', '.png': 'image/png' };
const log = [];
function pngDims(buf) {
  const i = buf.indexOf(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));
  return i < 0 ? null : { w: buf.readUInt32BE(i + 16), h: buf.readUInt32BE(i + 20) };
}
const srv = http.createServer((req, res) => {
  const u = req.url.split('?')[0];
  log.push(`${req.method} ${req.headers.host} ${req.url}`);
  const cors = { 'Access-Control-Allow-Origin': '*' };
  if (u === '/' || u === '/test.html') { res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end(PAGE); }
  if (u === '/speed.html') { res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end(SPEED(parseInt(NSP, 10))); }
  if (u.startsWith('/api/v1/models/')) {
    const f = path.join(MODELS, path.basename(u));
    if (!fs.existsSync(f)) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': fs.statSync(f).size, ...cors });
    return fs.createReadStream(f).pipe(res);
  }
  if (u === '/api/v1/analyze/image' && req.method === 'POST') {
    const parts = [];
    req.on('data', d => parts.push(d));
    return req.on('end', () => {
      const b = Buffer.concat(parts);
      posts.push({ bytes: b.length, png: pngDims(b), at: Date.now() });
      if (failAnalyze) { res.writeHead(500, cors); return res.end('{}'); }
      const id = `e2e-${posts.length}`;
      streams.set(id, 0);
      res.writeHead(200, { 'Content-Type': 'application/json', ...cors });
      res.end(JSON.stringify({ request_id: id, final: { verdict: 'FAKE', verdict_3: 'FAKE', explanation: null }, provenance: { explanation_status: 'pending' } }));
    });
  }
  if (u.startsWith('/api/v1/analyze/explanation/')) {
    explainCalls++;
    const id = decodeURIComponent(path.basename(u));
    if (!streams.has(id)) { res.writeHead(404, cors); return res.end(); }
    const k = streams.get(id); streams.set(id, k + 1);
    res.writeHead(200, { 'Content-Type': 'application/json', ...cors });
    if (k === 0) return res.end(JSON.stringify({ status: 'pending' }));
    if (k <= STREAM.length) return res.end(JSON.stringify({ status: 'streaming', partial: STREAM[k - 1] }));
    return res.end(JSON.stringify({ status: 'ready', explanation: STREAM.at(-1), explanation_consistent: true }));
  }
  fs.readFile(path.join(SITE, path.basename(u)), (e, d) => {
    if (e) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { 'Content-Type': types[path.extname(u)] || 'application/octet-stream' });
    res.end(d);
  });
});
await new Promise(r => srv.listen(0, '127.0.0.1', r));
const port = srv.address().port;
const base = `http://messenger.com:${port}`;
const exe = process.env.CHROME_EXE || path.join(os.homedir(), '.cache/ms-playwright/chromium-1243/chrome-linux64/chrome');
const user = fs.mkdtempSync(path.join(os.tmpdir(), 'sv-e2e040-'));
fs.mkdirSync(path.join(user, 'Default'), { recursive: true });
fs.writeFileSync(path.join(user, 'Default', 'Preferences'), JSON.stringify({ extensions: { ui: { developer_mode: true } } }));
const ctx = await chromium.launchPersistentContext(user, {
  executablePath: exe, headless: false, viewport: { width: 1500, height: 1000 },
  env: { ...process.env, LD_LIBRARY_PATH: process.env.BROWSER_LIBS || '' },
  args: ['--headless=new', `--disable-extensions-except=${EXT}`, `--load-extension=${EXT}`,
    '--host-resolver-rules=MAP messenger.com 127.0.0.1, MAP example.org 127.0.0.1, MAP safevision-vhsu.onrender.com ~NOTFOUND'],
});
const res = { checks: {}, speed: {}, notes: [] };
const ok = (k, v, info) => { res.checks[k] = { pass: !!v, info }; console.log(v ? 'PASS' : 'FAIL', k, info === undefined ? '' : JSON.stringify(info).slice(0, 240)); };
const q = (a, p) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.min(s.length - 1, Math.floor(p * (s.length - 1) + 0.5))] : null; };
const stat = a => ({ n: a.length, median: q(a, 0.5), p90: q(a, 0.9), min: q(a, 0), max: q(a, 1) });

async function readySW(prev) {
  for (let k = 0; k < 120; k++) {
    const sw = ctx.serviceWorkers().find(w => w.url().endsWith('/background.js') && w !== prev);
    if (sw && await sw.evaluate(() => typeof chrome === 'object' && !!chrome.storage && !!globalThis.svWarmup).catch(() => false)) return sw;
    await sleep(250);
  }
  throw new Error('service worker không sẵn sàng');
}
async function extPage() {
  const p = ctx.pages().find(x => x.url().startsWith('chrome://extensions')) || await ctx.newPage();
  if (!p.url().startsWith('chrome://extensions')) await p.goto('chrome://extensions');
  await p.waitForFunction(() => !!(window.chrome && chrome.developerPrivate));
  return p;
}
const runtimeErrors = async (id) => (await (await extPage()).evaluate(id => new Promise(r => chrome.developerPrivate.getExtensionInfo(id, r)), id)).runtimeErrors || [];
const LT = () => { window.__lt = []; new PerformanceObserver(l => { for (const e of l.getEntries()) window.__lt.push({ start: e.startTime, dur: e.duration }); }).observe({ type: 'longtask', buffered: true }); };
const card = (page, i = -1) => page.locator('.safevision-card').nth(i);
async function cardData(page) {
  return page.evaluate(() => { const c = [...document.querySelectorAll('.safevision-card')].pop(); return c ? { ...c.dataset, text: c.innerText } : null; });
}
async function closeCards(page) {   // đóng thẻ cũ (thẻ đặt cạnh ảnh có thể che ảnh bên cạnh)
  for (const x of await page.locator('.safevision-card .sv-x').all()) await x.click().catch(() => {});
}
async function clickShield(page, sel) {
  await closeCards(page);
  await page.mouse.move(5, 5); await sleep(150);
  await page.hover(sel);
  const sh = page.locator('.safevision-shield');
  await sh.waitFor({ state: 'visible', timeout: 15000 });
  await sh.click();
}

let sw, id, page;
try {
  ctx.on('page', p => p.addInitScript(LT));
  sw = await readySW();
  id = new URL(sw.url()).host;
  res.version = await sw.evaluate(() => chrome.runtime.getManifest().version);
  const cmds = await sw.evaluate(() => chrome.commands.getAll());
  ok('manifest: phím tắt Alt+S cho "check-hovered"', cmds.some(c => c.name === 'check-hovered' && /Alt\+S/.test(c.shortcut)), cmds);
  await sw.evaluate(b => chrome.storage.sync.set({ mock: false, apiBase: b }), base);
  // nạp sẵn: warmup tải mô hình + tạo phiên ONNX (khi service worker khởi động; ở đây gọi lại sau khi đặt máy chủ giả)
  const tw = Date.now();
  const w = await sw.evaluate(() => globalThis.svWarmup());
  res.speed.warmup_ms = Date.now() - tw;
  const modelFile = JSON.parse(fs.readFileSync(path.join(EXT, 'tier1', 'config.json'))).models.blending.file;
  const dl = () => log.filter(l => l.includes(`/api/v1/models/${modelFile}`)).length;
  ok('nạp sẵn mô hình (warmup) xong trước khi mở trang', w?.ok === true && dl() === 1, { w, downloads: dl(), ms: res.speed.warmup_ms });

  // ---- tự quét ----
  page = await ctx.newPage();
  await page.goto(`${base}/test.html`);
  const tLoad = await page.evaluate(() => performance.now());
  await page.waitForSelector('#fake[data-safevision="fake"]', { timeout: 60000 }).catch(() => {});
  await sleep(4000);
  const st = await page.evaluate(() => Object.fromEntries(['fake', 'real', 'reallow', 'noface', 'tiny', 'offscreen'].map(i => [i, document.getElementById(i).dataset.safevision || null])));
  res.auto = st;
  ok('tự quét: ảnh giả viền đỏ', st.fake === 'fake', st);
  ok('tự quét: ảnh thật / không mặt / < 96 px: không nhãn', st.reallow === null && st.noface === null && st.tiny === null, st);
  const scanned = log.filter(l => l.includes('/real.jpg?far')).length;
  ok('tự quét: ảnh ngoài màn hình không bị quét', st.offscreen === null && scanned === 1, { offscreenFetches: scanned });   // 1 = trang tự tải ảnh
  ok('tự quét: KHÔNG gửi ảnh nào lên máy chủ', posts.length === 0, posts.length);
  const lt = await page.evaluate(t => window.__lt.filter(e => e.start > t), tLoad);
  res.longtasks_autoscan = lt;
  ok('tự quét: không có long task ≥ 50 ms trên luồng chính (sau khi trang tải xong)', lt.every(e => e.dur < 50), lt);

  // ---- nút 🛡: chỉ ảnh có mặt, ≥ 96 px ----
  await closeCards(page);
  await page.hover('#noface'); await sleep(1500);
  const shNo = await page.locator('.safevision-shield').isVisible().catch(() => false);
  await page.hover('#tiny'); await sleep(1000);
  const shTiny = await page.locator('.safevision-shield').isVisible().catch(() => false);
  ok('🛡 không hiện trên ảnh không mặt / < 96 px', !shNo && !shTiny, { shNo, shTiny });

  // ---- lần đầu bấm 🛡: hỏi đồng ý; từ chối ⇒ bản đồ nhiệt, không gửi ----
  await clickShield(page, '#real');
  await card(page).locator('.sv-consent').waitFor({ timeout: 10000 });
  let d = await cardData(page);
  ok('lần đầu bấm 🛡: nhãn ngay + hộp xin phép', /Cho phép gửi ảnh khuôn mặt \(đã cắt\) lên máy chủ để tạo lời giải thích\?/.test(d.text) && /^(real|uncertain|fake)/.test(d.state), d);
  ok('bấm 🛡 không kích hoạt click của trang', !(await page.evaluate(() => location.hash === '#clicked')));
  await card(page).locator('.sv-no').click();
  await card(page).locator('canvas.sv-heatmap').waitFor({ timeout: 5000 });
  await page.waitForFunction(() => [...document.querySelectorAll('.safevision-card')].pop()?.dataset.tHeat, null, { timeout: 5000 });
  d = await cardData(page);
  ok('từ chối ⇒ bản đồ nhiệt + chú thích + link bật', /không phải bằng chứng/.test(d.text) && /Bật lời giải thích/.test(d.text), d.text);
  ok('từ chối ⇒ không gửi ảnh', posts.length === 0, posts.length);
  const consent = await sw.evaluate(() => chrome.storage.sync.get('explainConsent'));
  ok('lưu lựa chọn (explainConsent=false)', consent.explainConsent === false, consent);
  await page.screenshot({ path: path.join(OUT, 'heatmap.png') });
  res.heat_ms_after_consent_click = Number(d.tHeat);

  // ---- bấm 🛡 trên ảnh giả (đã từ chối) ⇒ bản đồ nhiệt ngay, không hỏi lại; click của trang không bị chặn ----
  await clickShield(page, '#fake');
  await page.waitForFunction(() => [...document.querySelectorAll('.safevision-card')].pop()?.dataset.tHeat, null, { timeout: 10000 });
  d = await cardData(page);
  res.heat_card = d;
  ok('đã từ chối: bản đồ nhiệt ngay, không hỏi lại; nhãn GIẢ', d.explain === 'heatmap' && !/Cho phép gửi/.test(d.text) && d.state === 'fake', { state: d.state, explain: d.explain });
  ok('bản đồ nhiệt thêm ≤ 300 ms sau nhãn', Number(d.tHeat) - Number(d.tLabel) <= 300, { tLabel: d.tLabel, tHeat: d.tHeat });
  await page.click('#fake');
  ok('click gốc của trang (link quanh ảnh) vẫn chạy', await page.evaluate(() => location.hash === '#clicked'));

  // ---- "Bật lời giải thích" ⇒ stream, chỉ gửi ô mặt đã cắt ----
  await card(page).locator('.sv-enable').click();
  await page.waitForFunction(() => [...document.querySelectorAll('.safevision-card')].pop()?.dataset.explain === 'done', null, { timeout: 30000 });
  d = await cardData(page);
  ok('bật ⇒ stream lời giải thích ngay dưới nhãn', d.text.includes(STREAM.at(-1)) && /Máy chủ \(mô hình đầy đủ\): GIẢ/.test(d.text), d.text);
  ok('chỉ gửi ô mặt đã cắt (PNG 256×256, không phải ảnh gốc)', posts.length === 1 && posts[0].png?.w === 256 && posts[0].png?.h === 256, posts);

  // ---- đã đồng ý: bấm 🛡 ⇒ nhãn + tự stream, không cần bấm thêm ----
  await clickShield(page, '#real');
  await page.waitForFunction(() => [...document.querySelectorAll('.safevision-card')].pop()?.dataset.explain === 'done', null, { timeout: 30000 });
  d = await cardData(page);
  ok('đã đồng ý: bấm 🛡 ⇒ nhãn + tự stream (không bấm thêm)', d.text.includes(STREAM.at(-1)) && posts.length === 2, { tLabel: d.tLabel, tFirst: d.tFirst, posts: posts.length });

  // ---- Alt+S ----
  await closeCards(page);
  await page.mouse.move(5, 5); await sleep(200);
  await page.hover('#reallow'); await sleep(50);
  const nCards = await page.locator('.safevision-card').count();
  await page.keyboard.press('Alt+S');
  await sleep(2500);
  let viaKey = await page.evaluate(() => [...document.querySelectorAll('.safevision-card')].some(c => c.dataset.via === 'key'));
  res.alt_s_real_key = viaKey;
  if (!viaKey) {
    res.notes.push('Phím Alt+S thật (CDP) không kích chrome.commands trong headless ⇒ gọi đúng handler onCommand của background.');
    await sw.evaluate(async () => { const [t] = await chrome.tabs.query({ active: true, lastFocusedWindow: true }); return globalThis.svOnCheckCommand(t); });
    await sleep(2000);
    viaKey = await page.evaluate(() => [...document.querySelectorAll('.safevision-card')].some(c => c.dataset.via === 'key'));
  }
  await page.waitForFunction(() => [...document.querySelectorAll('.safevision-card')].pop()?.dataset.explain === 'done', null, { timeout: 30000 }).catch(() => {});
  d = await cardData(page);
  ok('Alt+S kiểm tra ảnh đang trỏ chuột (+ stream vì đã đồng ý)', viaKey && d.via === 'key' && d.explain === 'done', { real_key: res.alt_s_real_key, via: d?.via, explain: d?.explain, cardsBefore: nCards });

  // ---- mất mạng / máy chủ lỗi ⇒ vẫn có nhãn trên máy ----
  await sw.evaluate(() => chrome.storage.sync.set({ apiBase: 'http://127.0.0.1:9' }));   // cổng đóng = mất mạng
  await clickShield(page, '#fake');
  await page.waitForFunction(() => [...document.querySelectorAll('.safevision-card')].pop()?.dataset.explain === 'error', null, { timeout: 30000 }).catch(() => {});
  d = await cardData(page);
  ok('mất mạng: vẫn có nhãn trên máy + "Không tải được lời giải thích"', d.state === 'fake' && /Không tải được lời giải thích/.test(d.text), d.text);
  await sw.evaluate(b => chrome.storage.sync.set({ apiBase: b }), base);
  failAnalyze = true;
  await clickShield(page, '#real');
  await page.waitForFunction(() => [...document.querySelectorAll('.safevision-card')].pop()?.dataset.explain === 'error', null, { timeout: 30000 }).catch(() => {});
  d = await cardData(page);
  ok('máy chủ lỗi 500: vẫn có nhãn + "Không tải được lời giải thích"', /Không tải được lời giải thích/.test(d.text) && /^(real|uncertain)/.test(d.state), d.text);
  failAnalyze = false;
  await page.screenshot({ path: path.join(OUT, 'cards.png') });

  // ---- tốc độ: N ảnh khác URL (chưa có trong bộ nhớ đệm) ----
  await sw.evaluate(() => chrome.storage.sync.set({ explainConsent: false }));   // đo nhãn + bản đồ nhiệt, không gửi
  const sp = await ctx.newPage();
  await sp.goto(`${base}/speed.html`);
  await sp.evaluate(() => { window.__lt = []; });
  const N = parseInt(NSP, 10), cold = [], hover = [], warm = [], heat = [];
  for (let k = 0; k < N; k++) {
    const sel = `#s${k}`;
    await sp.locator(sel).scrollIntoViewIfNeeded();
    await sp.mouse.move(1400, 5); await sleep(200);
    if (k % 2 === 0) {
      // lạnh: trỏ rồi Alt+S ngay (chưa chấm trước) ⇒ toàn bộ pipeline trên máy
      await sp.hover(sel);
      await sw.evaluate(async () => { const [t] = await chrome.tabs.query({ active: true, lastFocusedWindow: true }); return globalThis.svOnCheckCommand(t); });
      await sp.waitForFunction(() => [...document.querySelectorAll('.safevision-card')].pop()?.dataset.tLabel, null, { timeout: 30000 });
      const c = await cardData(sp); cold.push(Number(c.tLabel));
      await sp.waitForFunction(() => [...document.querySelectorAll('.safevision-card')].pop()?.dataset.tHeat, null, { timeout: 5000 }).catch(() => {});
      const c2 = await cardData(sp); if (c2.tHeat) heat.push(Number(c2.tHeat) - Number(c2.tLabel));
    } else {
      // thường: trỏ chuột (🛡 hiện khi đã thấy mặt) rồi bấm 🛡
      const t0 = Date.now();
      await sp.hover(sel);
      await sp.locator('.safevision-shield').waitFor({ state: 'visible', timeout: 30000 });
      hover.push(Date.now() - t0);
      await sp.locator('.safevision-shield').click();
      await sp.waitForFunction(() => [...document.querySelectorAll('.safevision-card')].pop()?.dataset.tLabel, null, { timeout: 30000 });
      const c = await cardData(sp); warm.push(Number(c.tLabel));
    }
    await sp.evaluate(() => document.querySelectorAll('.safevision-card').forEach(c => c.remove()));
  }
  res.speed.cold_key_to_label_ms = stat(cold);
  res.speed.hover_to_shield_ms = stat(hover);
  res.speed.shield_click_to_label_ms = stat(warm);
  res.speed.heatmap_extra_ms = stat(heat);
  res.longtasks_speed = await sp.evaluate(() => window.__lt);
  console.log('SPEED', JSON.stringify(res.speed));
  ok('tốc độ: bấm → nhãn (lạnh, Alt+S) median ≤ 500 ms', res.speed.cold_key_to_label_ms.median <= 500, res.speed.cold_key_to_label_ms);
  await sp.close();

  // ---- tải lại extension ⇒ chạy lại bình thường, không lỗi ----
  const ep = await extPage();
  await ep.evaluate(id => new Promise(r => chrome.developerPrivate.reload(id, { failQuietly: true }, r)), id);
  sw = await readySW(sw);
  await sw.evaluate(b => chrome.storage.sync.set({ apiBase: b }), base);
  await page.reload();
  await clickShield(page, '#real');
  await page.waitForFunction(() => [...document.querySelectorAll('.safevision-card')].pop()?.dataset.tHeat, null, { timeout: 30000 }).catch(() => {});
  d = await cardData(page);
  ok('sau khi tải lại extension: 🛡 vẫn chạy (nhãn + bản đồ nhiệt)', /^(real|uncertain)/.test(d?.state || '') && !!d?.tHeat, d);
  const errs = await runtimeErrors(id);
  res.runtimeErrors = errs.map(e => ({ level: e.severity, msg: e.message, line: e.stackTrace?.[0]?.lineNumber }));
  ok('service worker / trang extension: 0 lỗi (bảng Lỗi chrome://extensions)', errs.filter(e => e.severity === 'ERROR').length === 0, res.runtimeErrors);
} catch (e) {
  ok('không lỗi khi chạy kịch bản', false, String(e?.stack || e));
} finally {
  res.posts = posts; res.explainCalls = explainCalls;
  res.pass = Object.values(res.checks).every(c => c.pass);
  fs.writeFileSync(path.join(OUT, 'e2e_v040.json'), JSON.stringify(res, null, 1));
  console.log(res.pass ? 'E2E ĐẠT' : 'E2E KHÔNG ĐẠT', `${Object.values(res.checks).filter(c => c.pass).length}/${Object.keys(res.checks).length}`, `version=${res.version}`);
  await ctx.close().catch(() => {});
  srv.close();
  fs.rmSync(user, { recursive: true, force: true });
  process.exit(res.pass ? 0 : 1);
}
