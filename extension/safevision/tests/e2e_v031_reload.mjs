// E2E 0.3.1 — lỗi "Duplicate script ID 'sv-tier1'" (người dùng thật, Chrome Windows, 0.3.0).
// Chromium đầy đủ (--headless=new), chế độ nhà phát triển BẬT từ trước khi cài ⇒ Chrome ghi mọi lỗi của service worker
// vào bảng "Lỗi" của chrome://extensions (chrome.developerPrivate.getExtensionInfo(id).runtimeErrors) — đúng chỗ
// người dùng thấy lỗi. Kịch bản: cài → tải lại extension → đổi danh sách trang 2 lần (bấm trong trang Tuỳ chọn) →
// 2 lần ghi nhanh liên tiếp → khởi động lại trình duyệt (onStartup). Đạt ⇔ 0 lỗi mức ERROR, 0 cảnh báo đồng bộ,
// đăng ký content script đúng ở mỗi bước.
//   node tests/e2e_v031_reload.mjs EXT_DIR OUT_DIR
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
const require = createRequire(process.env.PLAYWRIGHT_DIR ? process.env.PLAYWRIGHT_DIR + '/package.json' : new URL('../../onnx_bench/package.json', import.meta.url));
const { chromium } = require('playwright-core');

const [EXT, OUT] = process.argv.slice(2);
fs.mkdirSync(OUT, { recursive: true });
const exe = process.env.CHROME_EXE || path.join(os.homedir(), '.cache/ms-playwright/chromium-1243/chrome-linux64/chrome');
const user = fs.mkdtempSync(path.join(os.tmpdir(), 'sv-e2e031-'));
fs.mkdirSync(path.join(user, 'Default'), { recursive: true });
fs.writeFileSync(path.join(user, 'Default', 'Preferences'), JSON.stringify({ extensions: { ui: { developer_mode: true } } }));
const DEFAULTS = ['messenger.com', 'facebook.com', 'chat.zalo.me'];
const sleep = ms => new Promise(r => setTimeout(r, ms));
const res = { ext: EXT, checks: {}, errors: {}, registered: {} };
const ok = (k, v, info) => { res.checks[k] = { pass: !!v, info }; console.log(v ? 'PASS' : 'FAIL', k, info === undefined ? '' : JSON.stringify(info).slice(0, 300)); };

const launch = () => chromium.launchPersistentContext(user, {
  executablePath: exe, headless: false, viewport: { width: 1200, height: 900 },
  env: { ...process.env, LD_LIBRARY_PATH: process.env.BROWSER_LIBS || '' },
  args: ['--headless=new', `--disable-extensions-except=${EXT}`, `--load-extension=${EXT}`, '--host-resolver-rules=MAP safevision-vhsu.onrender.com ~NOTFOUND'],
});

async function readySW(ctx, prev) {
  for (let k = 0; k < 120; k++) {
    const sw = ctx.serviceWorkers().find(w => w.url().endsWith('/background.js') && w !== prev);
    if (sw && await sw.evaluate(() => typeof chrome === 'object' && !!chrome.storage && !!chrome.scripting).catch(() => false)) return sw;
    await sleep(250);
  }
  throw new Error('service worker không sẵn sàng');
}
async function extPage(ctx) {
  const p = ctx.pages().find(x => x.url().startsWith('chrome://extensions')) || await ctx.newPage();
  if (!p.url().startsWith('chrome://extensions')) await p.goto('chrome://extensions');
  await p.waitForFunction(() => !!(window.chrome && chrome.developerPrivate));
  return p;
}
async function info(ctx, id) {
  const p = await extPage(ctx);
  return p.evaluate(id => new Promise(r => chrome.developerPrivate.getExtensionInfo(id, r)), id);
}
const seen = new Map();
async function collect(ctx, id, phase) {
  const i = await info(ctx, id);
  const errs = (i.runtimeErrors || []).map(e => ({ level: e.severity, msg: e.message, src: e.source, line: e.stackTrace?.[0]?.lineNumber }));
  const fresh = errs.filter(e => { const k = `${e.level}|${e.msg}|${e.src}|${e.line}`; if (seen.has(k)) return false; seen.set(k, phase); return true; });
  res.errors[phase] = fresh;
  return { all: errs, fresh, manifestErrors: i.manifestErrors || [] };
}
const reg = sw => sw.evaluate(() => chrome.scripting.getRegisteredContentScripts());
const sitesOf = r => DEFAULTS.filter(s => r.length === 1 && r[0].matches.some(m => m.includes(s)));

let ctx;
try {
  // 1. cài
  ctx = await launch();
  let sw = await readySW(ctx);
  const id = new URL(sw.url()).host;
  res.version = await sw.evaluate(() => chrome.runtime.getManifest().version);
  await sleep(4000);
  let r = await reg(sw); res.registered.install = r;
  ok('cài: đăng ký 1 content script cho 3 trang mặc định', sitesOf(r).length === 3, r.map(x => x.matches));
  await collect(ctx, id, 'install');

  // 2. tải lại extension (như nút ⟳ trong chrome://extensions)
  const ep = await extPage(ctx);
  await ep.evaluate(id => new Promise(r => chrome.developerPrivate.reload(id, { failQuietly: true }, r)), id);
  sw = await readySW(ctx, sw);
  await sleep(4000);
  r = await reg(sw); res.registered.reload = r;
  ok('tải lại: vẫn đúng 1 đăng ký, 3 trang', sitesOf(r).length === 3, r.map(x => x.matches));
  await collect(ctx, id, 'reload');

  // 3. đổi danh sách trang 2 lần trong trang Tuỳ chọn (bấm như người dùng: tắt messenger.com rồi bật lại)
  const op = await ctx.newPage();
  await op.goto(`chrome-extension://${id}/options.html`);
  const cb = op.locator('#sites label', { hasText: 'messenger.com' }).locator('input[type=checkbox]');
  await cb.waitFor({ timeout: 10000 });
  await cb.click(); await sleep(2500);
  r = await reg(sw); res.registered.change1 = r;
  ok('đổi lần 1 (tắt messenger.com): bỏ messenger, còn 2 trang', r.length === 1 && !r[0].matches.some(m => m.includes('messenger.com')) && sitesOf([{ matches: r[0].matches }]).length === 2, r.map(x => x.matches));
  await cb.click(); await sleep(2500);
  r = await reg(sw); res.registered.change2 = r;
  ok('đổi lần 2 (bật lại messenger.com): đủ 3 trang', sitesOf(r).length === 3, r.map(x => x.matches));
  await collect(ctx, id, 'change_list');

  // 4. ghi nhanh 2 lần liên tiếp (các lần đồng bộ chồng nhau)
  await sw.evaluate(async () => {
    const { sites } = await chrome.storage.sync.get('sites');
    chrome.storage.sync.set({ sites: { ...sites, 'facebook.com': false } });
    chrome.storage.sync.set({ sites: { ...sites, 'facebook.com': true } });
  });
  await sleep(3000);
  r = await reg(sw); res.registered.rapid = r;
  ok('ghi nhanh 2 lần: trạng thái cuối đúng (3 trang)', sitesOf(r).length === 3, r.map(x => x.matches));
  await collect(ctx, id, 'rapid');

  // 5. khởi động lại trình duyệt (onStartup; đăng ký persistAcrossSessions còn đó)
  await ctx.close();
  ctx = await launch();
  sw = await readySW(ctx);
  await sleep(4000);
  r = await reg(sw); res.registered.restart = r;
  ok('khởi động lại trình duyệt: vẫn đúng 1 đăng ký, 3 trang', sitesOf(r).length === 3, r.map(x => x.matches));
  const last = await collect(ctx, id, 'restart');

  const all = Object.values(res.errors).flat();
  const errs = all.filter(e => e.level === 'ERROR');
  const dup = all.filter(e => /Duplicate script ID/i.test(e.msg));
  const syncWarn = all.filter(e => /đồng bộ content script lỗi/.test(e.msg));
  ok('không lỗi "Duplicate script ID"', dup.length === 0, dup);
  ok('service worker: 0 lỗi mức ERROR (bảng Lỗi chrome://extensions)', errs.length === 0, errs);
  ok('không cảnh báo đồng bộ content script', syncWarn.length === 0, syncWarn);
  ok('không lỗi manifest', last.manifestErrors.length === 0, last.manifestErrors);
} catch (e) {
  ok('không lỗi khi chạy kịch bản', false, String(e?.stack || e));
} finally {
  res.pass = Object.values(res.checks).every(c => c.pass);
  fs.writeFileSync(path.join(OUT, 'e2e_v031_reload.json'), JSON.stringify(res, null, 1));
  console.log(res.pass ? 'E2E ĐẠT' : 'E2E KHÔNG ĐẠT', `${Object.values(res.checks).filter(c => c.pass).length}/${Object.keys(res.checks).length}`, `version=${res.version}`);
  await ctx?.close().catch(() => {});
  fs.rmSync(user, { recursive: true, force: true });
  process.exit(res.pass ? 0 : 1);
}
