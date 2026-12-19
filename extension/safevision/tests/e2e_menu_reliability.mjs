// E2E độ tin cậy của "SafeVision: kiểm tra ảnh này" (menu chuột phải) — lỗi người dùng thật 0.3.0: "Failed to fetch" lúc có
// lúc không với CÙNG một ảnh trên Messenger/Facebook. Trang giả lập Messenger (messenger.com:PORT) với ảnh kiểu Facebook:
//   S = cùng nguồn, URL ký hết hạn (oe) ; C = CDN scontent.test.fbcdn.net, có CORS (ACAO *), URL ký hết hạn ;
//   N = CDN không CORS, URL ký hết hạn ; B = ảnh blob: (như ảnh chat Messenger). Mọi URL ký hết hạn 4 s sau khi trang tải.
// Máy chủ giả: "Render" render.test:R/gpu-api (+ /gpu-api/origin → tunnel) và "tunnel" tunnel.test:D; có thể tắt / cho "ngủ".
// Kịch bản: chờ URL hết hạn → 30 lần liên tiếp cùng 1 ảnh (C) + 10 ảnh khác nhau (S,C,N,B) → máy chủ: bình thường, tunnel tắt,
// cả hai tắt, Render ngủ. Đếm thành công (có nhãn) và số lần hiện "Failed to fetch".
//   node tests/e2e_menu_reliability.mjs EXT_DIR SITE_DIR MODEL_DIR OUT_DIR before|after
// before = gói 0.3.x (menu ⇒ cửa sổ result.html tải lại URL rồi gửi cả ảnh); after = 0.4.0 (svOnMenuClick).
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
const require = createRequire(process.env.PLAYWRIGHT_DIR ? process.env.PLAYWRIGHT_DIR + '/package.json' : new URL('../../onnx_bench/package.json', import.meta.url));
const { chromium } = require('playwright-core');

const [EXT, SITE, MODELS, OUT, MODE = 'after'] = process.argv.slice(2);
fs.mkdirSync(OUT, { recursive: true });
const sleep = ms => new Promise(r => setTimeout(r, ms));
const EXP_MS = 4000;
let apiState = { direct: true, render: true, sleepUntil: 0 };
const apiLog = [];
const streams = new Map();
const json = (res, o, st = 200) => { res.writeHead(st, { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*' }); res.end(JSON.stringify(o)); };
let page_t0 = 0;

function imgServer(req, res) {
  const u = new URL(req.url, 'http://x');
  const host = (req.headers.host || '').split(':')[0];
  if (u.pathname === '/' || u.pathname === '/m.html') {
    page_t0 = Date.now();
    const oe = page_t0 + EXP_MS, P = srv.address().port, cdn = `http://scontent.test.fbcdn.net:${P}`;
    const imgs = [
      ['same', `${cdn}/c/fake.jpg?k=same&oe=${oe}`],
      ['d0', `/s/fake.jpg?k=d0&oe=${oe}`], ['d1', `/s/real.jpg?k=d1&oe=${oe}`], ['d2', `/s/real_low.jpg?k=d2&oe=${oe}`],
      ['d3', `${cdn}/c/real.jpg?k=d3&oe=${oe}`], ['d4', `${cdn}/c/real_low.jpg?k=d4&oe=${oe}`], ['d5', `${cdn}/c/fake.jpg?k=d5&oe=${oe}`],
      ['d6', `${cdn}/n/fake.jpg?k=d6&oe=${oe}`], ['d7', `${cdn}/n/real.jpg?k=d7&oe=${oe}`],
    ];
    const html = `<!doctype html><meta charset="utf-8"><body style="margin:0"><div style="display:flex;flex-wrap:wrap;gap:8px;padding:8px">` +
      imgs.map(([id, src]) => `<div style="position:relative"><img id="${id}" src="${src}" style="width:220px;display:block"></div>`).join('') +
      `<img id="d8" style="width:220px"><img id="d9" style="width:220px"></div>
      <script>for (const [id, f] of [['d8','fake'],['d9','real']]) fetch('/s/'+f+'.jpg?k='+id+'&oe=${oe}').then(r=>r.blob()).then(b=>{document.getElementById(id).src=URL.createObjectURL(b);});</script>`;
    res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end(html);
  }
  const m = u.pathname.match(/^\/(s|c|n)\/([a-z_]+\.jpg)$/);
  if (m) {
    const expired = Date.now() > Number(u.searchParams.get('oe') || 0);
    const h = { 'Content-Type': 'image/jpeg', 'Cache-Control': 'max-age=3600' };
    if (m[1] === 'c') h['Access-Control-Allow-Origin'] = '*';
    if (expired) { res.writeHead(403, m[1] === 'c' ? { 'Access-Control-Allow-Origin': '*' } : {}); return res.end('URL signature expired'); }
    return fs.readFile(path.join(SITE, m[2]), (e, d) => { if (e) { res.writeHead(404); return res.end(); } res.writeHead(200, h); res.end(d); });
  }
  if (u.pathname.startsWith('/api/v1/models/')) {   // mô hình tải từ "máy chủ" trang (apiBase lúc warmup)
    const f = path.join(MODELS, path.basename(u.pathname));
    if (!fs.existsSync(f)) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Access-Control-Allow-Origin': '*' });
    return fs.createReadStream(f).pipe(res);
  }
  res.writeHead(404); res.end();
}
const srv = http.createServer(imgServer);

function apiHandler(which) {
  return async (req, res) => {
    const u = new URL(req.url, 'http://x');
    let p = u.pathname;
    apiLog.push({ which, method: req.method, p, at: Date.now() });
    if (which === 'render') {
      if (!p.startsWith('/gpu-api')) { res.writeHead(404); return res.end(); }
      if (Date.now() < apiState.sleepUntil) await sleep(apiState.sleepUntil - Date.now());   // "Render ngủ": chậm rồi mới trả lời
      if (p === '/gpu-api/origin') return json(res, { origin: `http://tunnel.test:${apiD.address().port}` });
      p = p.slice('/gpu-api'.length);
    }
    if (p.startsWith('/api/v1/models/')) {
      const f = path.join(MODELS, path.basename(p));
      if (!fs.existsSync(f)) { res.writeHead(404); return res.end(); }
      res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Access-Control-Allow-Origin': '*' });
      return fs.createReadStream(f).pipe(res);
    }
    if (p === '/api/v1/analyze/image' && req.method === 'POST') {
      req.resume();
      return req.on('end', () => {
        const id = `r${apiLog.length}`; streams.set(id, 0);
        json(res, { request_id: id, final: { verdict: 'FAKE', verdict_3: 'FAKE', fake_probability: 0.9, decision_threshold: 0.46, explanation: null },
          provenance: { explanation_status: 'pending' }, router: { selected_alias: 'Blending' } });
      });
    }
    if (p.startsWith('/api/v1/analyze/explanation/')) {
      const id = decodeURIComponent(path.basename(p));
      if (!streams.has(id)) return json(res, {}, 404);
      const k = streams.get(id); streams.set(id, k + 1);
      return k < 2 ? json(res, { status: 'streaming', partial: 'The face shows'.slice(0, 6 * (k + 1)) })
        : json(res, { status: 'ready', explanation: 'The face shows blending artifacts.', explanation_consistent: true });
    }
    res.writeHead(404); res.end();
  };
}
let apiR = http.createServer(apiHandler('render')), apiD = http.createServer(apiHandler('direct'));
await new Promise(r => srv.listen(0, '127.0.0.1', r));
await new Promise(r => apiR.listen(0, '127.0.0.1', r));
await new Promise(r => apiD.listen(0, '127.0.0.1', r));
const PR = apiR.address().port, PD = apiD.address().port, PP = srv.address().port;
async function setApi(direct, render) {   // tắt = đóng cổng (mất kết nối thật)
  const flip = async (cur, want, which) => {
    if (want && !cur.listening) { const s = http.createServer(apiHandler(which)); await new Promise(r => s.listen(which === 'render' ? PR : PD, '127.0.0.1', r)); return s; }
    if (!want && cur.listening) { cur.closeAllConnections?.(); await new Promise(r => cur.close(r)); }
    return cur;
  };
  apiR = await flip(apiR, render, 'render'); apiD = await flip(apiD, direct, 'direct');
}

const exe = process.env.CHROME_EXE || path.join(os.homedir(), '.cache/ms-playwright/chromium-1243/chrome-linux64/chrome');
const user = fs.mkdtempSync(path.join(os.tmpdir(), 'sv-menu-'));
const ctx = await chromium.launchPersistentContext(user, {
  executablePath: exe, headless: false, viewport: { width: 1300, height: 900 },
  env: { ...process.env, LD_LIBRARY_PATH: process.env.BROWSER_LIBS || '' },
  args: ['--headless=new', `--disable-extensions-except=${EXT}`, `--load-extension=${EXT}`,
    '--host-resolver-rules=MAP messenger.com 127.0.0.1, MAP scontent.test.fbcdn.net 127.0.0.1, MAP render.test 127.0.0.1, MAP tunnel.test 127.0.0.1, MAP safevision-vhsu.onrender.com ~NOTFOUND'],
});
const res = { mode: MODE, ext: EXT, runs: [], summary: {} };
const API = `http://render.test:${PR}/gpu-api`;
let sw;
for (let k = 0; k < 120 && !sw; k++) {
  const w = ctx.serviceWorkers().find(x => x.url().endsWith('/background.js'));
  if (w && await w.evaluate(() => !!chrome.storage).catch(() => false)) sw = w; else await sleep(250);
}
const version = await sw.evaluate(() => chrome.runtime.getManifest().version);
res.version = version;
await sw.evaluate((b) => chrome.storage.sync.set({ mock: false, apiBase: b, explainConsent: true }), API);
if (MODE === 'after') await sw.evaluate(() => globalThis.svWarmup?.()).catch(() => {});

const page = await ctx.newPage();
await page.goto(`http://messenger.com:${PP}/m.html`);
await page.waitForFunction(() => document.getElementById('d9').complete && document.getElementById('d9').naturalWidth > 0, null, { timeout: 15000 });
await sleep(EXP_MS + 1500);   // mọi URL ký đã hết hạn (người dùng đọc tin một lúc rồi mới bấm)
await page.bringToFront();

const srcOf = id => page.evaluate(i => document.getElementById(i).currentSrc || document.getElementById(i).src, id);
async function checkAfter(id) {
  await page.evaluate(() => document.querySelectorAll('.safevision-card').forEach(c => c.remove()));
  const srcUrl = await srcOf(id);
  const box = await page.locator(`#${id}`).boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, clientX: x, clientY: y })),
    [box.x + box.width / 2, box.y + box.height / 2]);
  const t0 = Date.now();
  const how = await sw.evaluate(async (srcUrl) => {
    const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
    return globalThis.svOnMenuClick({ menuItemId: 'safevision-check-image', srcUrl, frameId: 0, pageUrl: tab.url }, tab);
  }, srcUrl);
  await page.waitForFunction(() => { const c = [...document.querySelectorAll('.safevision-card')].pop(); return c && c.dataset.state; }, null, { timeout: 30000 }).catch(() => {});
  await page.waitForFunction(() => { const c = [...document.querySelectorAll('.safevision-card')].pop(); return c && ['done', 'error'].includes(c.dataset.explain); }, null, { timeout: 90000 }).catch(() => {});
  const d = await page.evaluate(() => { const c = [...document.querySelectorAll('.safevision-card')].pop(); return c ? { ...c.dataset, text: c.innerText } : null; });
  const label = !!d && /^(fake|real|uncertain)/.test(d.state || '');
  return { id, how, label, explain: d?.explain ?? null, waking: d?.waking === '1', source: d?.source ?? null, ms_label: d ? Number(d.tLabel) : null,
    ms_total: Date.now() - t0, failedToFetch: /Failed to fetch/i.test(d?.text || ''), text: (d?.text || '').slice(0, 300) };
}
async function checkBefore(id) {   // 0.3.x: menu ⇒ openResult(srcUrl) (cửa sổ result.html tải lại URL rồi gửi cả ảnh)
  const srcUrl = await srcOf(id);
  const t0 = Date.now();
  const before = new Set(ctx.pages());
  await sw.evaluate(async (srcUrl) => {
    const rid = crypto.randomUUID();
    await chrome.storage.session.set({ [rid]: { srcUrl, pageUrl: '' } });
    await chrome.windows.create({ url: chrome.runtime.getURL(`result.html?id=${rid}`), type: 'popup', width: 420, height: 640 });
  }, srcUrl);
  let w = null;
  for (let k = 0; k < 40 && !w; k++) { w = ctx.pages().find(p => !before.has(p) && p.url().includes('result.html')); if (!w) await sleep(250); }
  let out = { id, label: false, failedToFetch: false, text: 'no window' };
  if (w) {
    await w.waitForFunction(() => !document.getElementById('result').hidden || !/Đang/.test(document.getElementById('status').textContent), null, { timeout: 90000 }).catch(() => {});
    const t = await w.evaluate(() => ({ status: document.getElementById('status').textContent, verdict: document.getElementById('verdict')?.textContent || '', shown: !document.getElementById('result').hidden }));
    out = { id, label: t.shown && !!t.verdict, failedToFetch: /Failed to fetch/i.test(t.status + t.verdict), text: (t.shown ? t.verdict : t.status).slice(0, 200), ms_total: Date.now() - t0 };
    await w.close();
  }
  return out;
}
const check = MODE === 'after' ? checkAfter : checkBefore;
const ONLY = process.env.BLOCKS ? process.env.BLOCKS.split(',') : null;   // chạy riêng vài khối (gỡ lỗi)
async function block(name, ids, apiCfg) {
  if (ONLY && !ONLY.includes(name)) return;
  await setApi(apiCfg.direct, apiCfg.render);
  apiState.sleepUntil = apiCfg.sleepMs ? Date.now() + apiCfg.sleepMs : 0;
  if (MODE === 'after') await page.evaluate(() => { try { localStorage.removeItem('svTunnelOrigin'); } catch {} });
  const rows = [];
  for (const id of ids) { const r = await check(id); r.block = name; rows.push(r); res.runs.push(r); console.log(name, id, r.label ? 'LABEL' : 'NO-LABEL', r.explain ?? '', r.failedToFetch ? 'FAILED-TO-FETCH' : '', r.text.replace(/\n/g, ' | ').slice(0, 120)); }
  const n = rows.length;
  res.summary[name] = { n, label_ok: rows.filter(r => r.label).length, explain_done: rows.filter(r => r.explain === 'done').length,
    explain_error: rows.filter(r => r.explain === 'error').length, failed_to_fetch: rows.filter(r => r.failedToFetch).length,
    waking_shown: rows.filter(r => r.waking).length, sources: rows.reduce((a, r) => ((a[r.source || 'none'] = (a[r.source || 'none'] || 0) + 1), a), {}) };
}
try {
  await block('same_x30', Array(30).fill('same'), { direct: true, render: true });
  await block('diff_x10', ['same', 'd0', 'd1', 'd2', 'd3', 'd4', 'd5', 'd6', 'd7', 'd8', 'd9'].slice(1), { direct: true, render: true });
  await block('tunnel_down_x5', ['same', 'd1', 'd5', 'd8', 'd3'], { direct: false, render: true });
  await block('all_down_x5', ['same', 'd1', 'd5', 'd8', 'd3'], { direct: false, render: false });
  await block('render_sleep_x3', ['same', 'd1', 'd8'], { direct: false, render: true, sleepMs: 8000 });
  // Không có kết quả tự quét trong bộ nhớ đệm: tắt tự quét messenger.com rồi tải lại trang (content script được chèn khi bấm menu)
  await sw.evaluate(() => chrome.storage.sync.get('sites').then(({ sites }) => chrome.storage.sync.set({ sites: { ...(sites || {}), 'messenger.com': false } })));
  await sleep(1500);
  await page.reload();
  await page.waitForFunction(() => document.getElementById('d9').complete && document.getElementById('d9').naturalWidth > 0, null, { timeout: 15000 });
  await sleep(EXP_MS + 1500);
  await block('nocache_same_x10', Array(10).fill('same'), { direct: true, render: true });
  await block('nocache_diff_x10', ['d0', 'd1', 'd2', 'd3', 'd4', 'd5', 'd6', 'd7', 'd8', 'd9'], { direct: true, render: true });
} catch (e) {
  res.error = String(e?.stack || e);
  console.log('ERROR', res.error);
} finally {
  res.apiLog = apiLog;
  fs.writeFileSync(path.join(OUT, `menu_${MODE}.json`), JSON.stringify(res, null, 1));
  console.log('SUMMARY', JSON.stringify(res.summary));
  await ctx.close().catch(() => {});
  for (const s of [srv, apiR, apiD]) if (s.listening) { s.closeAllConnections?.(); s.close(); }
  fs.rmSync(user, { recursive: true, force: true });
  process.exit(0);
}
