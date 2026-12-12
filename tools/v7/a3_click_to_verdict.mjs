// V7 A3: real click→verdict in headless Chromium on the live site (Render), per image, N times.
// node tools/v7/a3_click_to_verdict.mjs URL IMG_DIR OUT_CSV [N=10] [QUERY=""]   (QUERY "?direct=0" forces the Render hop)
// Between runs: wait for the explanation to finish (async mode queues the next request behind it), then reload.
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
const require = createRequire(path.join(process.env.PLAYWRIGHT_DIR || path.join(process.env.HOME, 'hoangan/projects/router4-x2dfd-demo/extension/onnx_bench'), 'package.json'));
const { chromium } = require('playwright-core');
const [URL0, DIR, OUT, N = '10', Q = ''] = process.argv.slice(2);
const exe = path.join(process.env.HOME, '.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell');
const browser = await chromium.launch({ executablePath: exe, env: { ...process.env, LD_LIBRARY_PATH: process.env.BROWSER_LIBS || '' } });
const page = await browser.newPage({ viewport: { width: 1200, height: 1400 } });
const rows = ['image,run,route,click_to_verdict_ms,fe_to_verdict_ms,upload_ms,wait_ms,server_timing,error'];
const imgs = fs.readdirSync(DIR).filter((n) => /\.(jpe?g|png)$/i.test(n)).sort();
for (const name of imgs) {
  for (let k = 0; k < Number(N); k++) {
    let err = '';
    let t = null;
    try {
      await page.goto(URL0 + Q, { waitUntil: 'networkidle', timeout: 60000 });
      await page.waitForTimeout(500);  // let the direct-base probe (≤ 3 s budget) start as on a real visit
      await page.setInputFiles('input[type=file]', path.join(DIR, name));
      const t0 = Date.now();
      await page.click('button.btn-primary');
      await page.waitForSelector('.verdict-banner', { timeout: 60000 });
      const ms = Date.now() - t0;
      t = await page.evaluate(() => (window.__svTimings || []).slice(-1)[0] || null);
      rows.push([name, k, t?.route ?? '', ms, t?.to_verdict_ms ?? '', t?.upload_ms ?? '', t?.wait_ms ?? '', JSON.stringify(t?.server ?? '').replaceAll(',', ';'), ''].join(','));
      await page.waitForSelector('.explanation-body:not(.streaming-text)', { timeout: 90000 }).catch(() => {});
    } catch (e) {
      err = String(e.message || e).split('\n')[0].replaceAll(',', ';');
      rows.push([name, k, '', '', '', '', '', '', err].join(','));
    }
  }
}
fs.writeFileSync(OUT, rows.join('\n') + '\n');
await browser.close();
console.log('ok', rows.length - 1);
