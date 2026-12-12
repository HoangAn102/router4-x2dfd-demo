// node --test: kiểm tĩnh — tầng 1 không gửi ảnh lên máy chủ; chỉ luồng "Vì sao?" (result.js) gọi API.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
const read = f => fs.readFileSync(new URL(`../${f}`, import.meta.url), 'utf8');

test('chỉ result.js ("Vì sao?") và background (ảnh không chắc, khi đã bật) import api.js', () => {
  for (const f of ['content.js', 'offscreen.js', 'popup.js', 'sites.js', 'tier1/tier1.js', 'tier1/modelStore.js', 'defaults.js'])
    assert.ok(!/from '\.\/api\.js'|from '\.\.\/api\.js'/.test(read(f)), f);
  assert.ok(/from '\.\/api\.js'/.test(read('result.js')));
  // background: analyzeImage chỉ được gọi trong serverCheck, sau khi kiểm sendUncertain (mặc định false)
  const bg = read('background.js');
  assert.equal([...bg.matchAll(/analyzeImage\(/g)].length, 1);
  const fn = bg.slice(bg.indexOf('async function serverCheck'), bg.indexOf('let creating'));
  assert.ok(/sendUncertain: false/.test(fn) && /if \(!sendUncertain\) return \{ skipped: 'off' \}/.test(fn));
  assert.ok(fn.indexOf("if (!sendUncertain)") < fn.indexOf('analyzeImage('));
  assert.ok(fn.indexOf("if (mock) return { skipped: 'mock' }") > 0 && fn.indexOf("if (mock)") < fn.indexOf('analyzeImage('));  // chế độ thử không gửi
});

test('trang ẩn chỉ fetch đúng URL ảnh của trang, không kèm cookie', () => {
  const s = read('offscreen.js');
  const calls = [...s.matchAll(/fetch\(([^)]*)\)/g)].map(m => m[1]);
  assert.deepEqual(calls, ["url, { credentials: 'omit' }"]);
});

test('0.3.0: tải mô hình chỉ gọi /api/v1/models/<tệp> (GET, không cookie, không gửi dữ liệu người dùng)', () => {
  const off = read('offscreen.js');
  assert.ok(/`\$\{apiBase\}\/api\/v1\/models\/\$\{encodeURIComponent\(spec\.file\)\}`/.test(off));
  const ms = read('tier1/modelStore.js');
  const calls = [...ms.matchAll(/fetchImpl\(([^)]*)\)/g)].map(m => m[1]);
  assert.deepEqual(calls, ["url, { credentials: 'omit', cache: 'no-store' }"]);
  assert.ok(!/method:|body:/.test(ms));
});

test('content script không gọi fetch/XHR', () => {
  const s = read('content.js');
  assert.ok(!/\bfetch\(|XMLHttpRequest|sendBeacon|WebSocket/.test(s));
});

test('tier1.js chỉ fetch tài nguyên trong gói (config)', () => {
  const s = read('tier1/tier1.js');
  const calls = [...s.matchAll(/fetch\(([^)]*)\)/g)].map(m => m[1]);
  assert.deepEqual(calls, ['`${base}/config.json`']);
});

test('content script: một hàm decide duy nhất; đỏ chỉ khi r.alert, vàng/hỏi máy chủ chỉ khi label3 = uncertain', () => {
  const s = read('content.js');
  assert.equal([...s.matchAll(/await decide\(el, r, /g)].length, 2);   // ảnh + video
  const fn = s.slice(s.indexOf('async function decide'), s.indexOf('const TEXT'));
  assert.equal([...s.matchAll(/(?<!function )\bmark\(el/g)].length, 3);  // chỉ 3 lời gọi, đều trong decide
  assert.equal([...fn.matchAll(/mark\(el/g)].length, 3);
  assert.ok(fn.indexOf("if (r.alert) return mark(el, whySrc, 'fake')") >= 0);
  assert.ok(fn.indexOf("if (r.label3 !== 'uncertain') return;") < fn.indexOf('sv-server-check'));
  assert.ok(/if \(sendUncertain\) \{/.test(fn));
});
