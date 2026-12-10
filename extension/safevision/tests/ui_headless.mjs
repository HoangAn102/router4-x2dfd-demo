// Kiểm giao diện result.html (chế độ thử, chrome.* giả lập) trong Chromium headless; chụp màn hình.
// BROWSER_LIBS=... node tests/ui_headless.mjs OUT_DIR
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
const require = createRequire(path.resolve('../onnx_bench/package.json'));
const { chromium } = require('playwright-core');

const OUT = process.argv[2];
const ROOT = path.resolve('.');
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.png': 'image/png' };
const srv = http.createServer((q, r) => {
  const f = path.join(ROOT, decodeURIComponent(q.url.split('?')[0]));
  if (!f.startsWith(ROOT) || !fs.existsSync(f)) { r.writeHead(404); r.end(); return; }
  r.writeHead(200, { 'Content-Type': types[path.extname(f)] || 'application/octet-stream' }); r.end(fs.readFileSync(f));
});
await new Promise(r => srv.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${srv.address().port}`;
const exe = path.join(process.env.HOME, '.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell');
const browser = await chromium.launch({ executablePath: exe, env: { ...process.env, LD_LIBRARY_PATH: process.env.BROWSER_LIBS || '' } });
const fails = [];
const check = (c, m) => { if (!c) fails.push(m); console.log(c ? 'OK  ' : 'FAIL', m); };

for (const [name, size] of [['fake', 1001], ['real', 1000], ['noface', 10]]) {
  const page = await browser.newPage({ viewport: { width: 420, height: 640 } });
  page.on('pageerror', e => fails.push(`${name}: pageerror ${e.message}`));
  // ảnh data: có đúng `size` byte (PNG 1x1 + đệm) để mock chọn nhánh
  const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==', 'base64');
  const buf = Buffer.concat([png, Buffer.alloc(Math.max(0, size - png.length))]).subarray(0, size);
  const src = `data:image/png;base64,${buf.toString('base64')}`;
  await page.addInitScript(({ src }) => {
    const sess = { t1: { srcUrl: src, pageUrl: 'https://example.org' } };
    window.chrome = {
      storage: { session: { get: async k => ({ [k]: sess[k] }) }, sync: { get: async d => ({ ...d, mock: true }) } },
      permissions: { contains: async () => true, request: async () => true },
      runtime: { getURL: p => p },
    };
  }, { src });
  await page.goto(`${base}/result.html?id=t1`);
  if (name === 'noface') {
    await page.waitForFunction(() => /khuôn mặt/.test(document.getElementById('status').textContent), null, { timeout: 10000 });
    check(true, 'noface: thông báo không thấy khuôn mặt');
  } else {
    await page.waitForSelector('#result:not([hidden])', { timeout: 10000 });
    const verdict = await page.textContent('#verdict');
    check(name === 'fake' ? /GIẢ MẠO/.test(verdict) : /Không thấy/.test(verdict), `${name}: kết luận hiện trước "${verdict}"`);
    check(await page.isHidden('#explain'), `${name}: lời giải thích ẩn cho tới khi bấm "Vì sao?"`);
    await page.click('#why');
    await page.waitForFunction(() => /^This image is/.test(document.getElementById('explainText').textContent), null, { timeout: 10000 });
    check(true, `${name}: "Vì sao?" hiện lời giải thích sau khi sẵn sàng`);
  }
  await page.screenshot({ path: path.join(OUT, `ui_${name}.png`), fullPage: true });
  await page.close();
}
await browser.close(); srv.close();
console.log(fails.length ? `FAILED ${fails.length}` : 'ALL OK');
process.exit(fails.length ? 1 : 0);
