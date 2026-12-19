// node --test: kiểm tĩnh — tầng 1 không gửi ảnh lên máy chủ; chỉ luồng "Vì sao?" (result.js) gọi API.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
const read = f => fs.readFileSync(new URL(`../${f}`, import.meta.url), 'utf8');

test('0.4.0: không mã chạy nào import api.js; background không gọi API; cửa sổ kết quả chỉ gửi ô mặt sau khi đồng ý', () => {
  for (const f of ['content.js', 'offscreen.js', 'popup.js', 'sites.js', 'tier1/tier1.js', 'tier1/modelStore.js', 'defaults.js', 'background.js', 'result.js'])
    assert.ok(!/from '\.\/api\.js'|from '\.\.\/api\.js'/.test(read(f)), f);
  const bg = read('background.js');
  assert.ok(!/analyzeImage|sendUncertain|sv-server-check|\bfetch\(/.test(bg));
  const r = read('result.js');
  assert.equal([...r.matchAll(/callServer\(/g)].length, 1);
  const ex = r.slice(r.indexOf('async function explain('), r.indexOf('async function main('));
  assert.ok(ex.includes("callServer('/api/v1/analyze/image'") && ex.includes("fd.append('file', blob, 'face.png')"));
  const m = r.slice(r.indexOf('async function main('));
  assert.ok(/if \(s\.explainConsent === true\) return explain\(r, s\);/.test(m));
  assert.ok(m.indexOf("chrome.storage.sync.set({ explainConsent: true }); explain(r, s)") > 0);
  assert.ok(!/\bfetch\(/.test(r));
});

test('0.4.0: lời giải thích chỉ theo cú bấm + đồng ý; tự quét không bao giờ gửi ảnh', () => {
  const c = read('content.js');
  // 'sv-explain' (yêu cầu gửi ô mặt) chỉ xuất hiện trong startExplain; startExplain chỉ được gọi từ luồng cú bấm
  // (runCheck sau khi đọc explainConsent === true, nút "Cho phép", link "Bật lời giải thích").
  assert.equal([...c.matchAll(/type: 'sv-explain'/g)].length, 1);
  const se = c.slice(c.indexOf('async function startExplain'), c.indexOf('function explainEvent'));
  assert.ok(se.includes("type: 'sv-explain'"));
  const calls = [...c.matchAll(/startExplain\(/g)].length;
  assert.equal(calls, 4);   // định nghĩa + 3 chỗ gọi
  assert.ok(/if \(explainConsent === true\) return startExplain\(/.test(c));
  // luồng tự quét (checkImage / checkVideo / decide) không gọi runCheck / startExplain / sv-explain
  const auto = c.slice(c.indexOf('async function checkImage'), c.indexOf('const TEXT'));
  assert.ok(!/runCheck|startExplain|sv-explain|detail: true|user: true/.test(auto));
  // decide chỉ gắn nhãn
  const fn = c.slice(c.indexOf('function decide'), c.indexOf('async function checkVideo'));
  assert.equal([...fn.matchAll(/mark\(el, /g)].length, 2);
  assert.ok(fn.includes("if (r.alert) return mark(el, 'fake');") && fn.includes("if (r.label3 === 'uncertain') return mark(el, 'uncertain');"));
  // background: chuyển yêu cầu giải thích cho trang ẩn CHỈ khi explainConsent === true
  const bg = read('background.js');
  const h = bg.slice(bg.indexOf("msg?.type === 'sv-explain'"), bg.indexOf("msg?.type === 'sv-explain-event'"));
  assert.ok(h.indexOf('explainAllowed()') > 0 && h.indexOf('explainAllowed()') < h.indexOf("type: 'explain'"));
  assert.ok(/explainConsent === true/.test(bg.slice(bg.indexOf('async function explainAllowed'), bg.indexOf('export async function onCheckCommand'))));
});

test('0.4.0: trang ẩn chỉ gửi ô mặt đã cắt (crop 256 PNG), không gửi ảnh gốc', () => {
  const off = read('offscreen.js');
  const ex = off.slice(off.indexOf('async function explain('), off.indexOf('chrome.runtime.onMessage'));
  assert.ok(ex.includes("dataURLToBlob(encode(c.crop, 'image/png'))") && ex.includes("fd.append('file', png, 'face.png')"));
  assert.equal([...off.matchAll(/method: 'POST'/g)].length, 1);
  assert.ok(off.indexOf("method: 'POST'") > off.indexOf('async function explain('));
});

test('trang ẩn: fetch trực tiếp chỉ ảnh của trang (không cookie); máy chủ chỉ qua server.js trong explain()', () => {
  const s = read('offscreen.js');
  const calls = [...s.matchAll(/\bfetch\(([^)]*)\)/g)].map(m => m[1]);
  assert.deepEqual(calls, ["url, { credentials: 'omit' }"]);
  const ex = s.slice(s.indexOf('async function explain('), s.indexOf('chrome.runtime.onMessage'));
  assert.equal([...s.matchAll(/callServer\(/g)].length, 1);
  assert.ok(ex.includes("callServer('/api/v1/analyze/image'"));
  assert.equal([...s.matchAll(/fetchWithTimeout\(/g)].length, 1);
  assert.ok(ex.includes('fetchWithTimeout(`${base}/api/v1/analyze/explanation/'));
  const sv = read('server.js');
  assert.ok(/credentials: 'omit'/.test(sv));
});

test('0.3.0: tải mô hình chỉ gọi /api/v1/models/<tệp> (GET, không cookie, không gửi dữ liệu người dùng)', () => {
  const off = read('offscreen.js');
  assert.ok(/`\$\{b\}\/api\/v1\/models\/\$\{encodeURIComponent\(spec\.file\)\}`/.test(off));
  const ms = read('tier1/modelStore.js');
  const calls = [...ms.matchAll(/fetchImpl\(([^)]*)\)/g)].map(m => m[1]);
  assert.deepEqual(calls, ["url, { credentials: 'omit', cache: 'no-store' }"]);
  assert.ok(!/method:|body:/.test(ms));
});

test('content script: fetch duy nhất = GET chính URL ảnh đang hiển thị (khi người dùng bấm); không XHR/beacon/socket', () => {
  const s = read('content.js');
  const calls = [...s.matchAll(/\bfetch\(([^)]*)\)/g)].map(m => m[1]);
  assert.deepEqual(calls, ["src, { credentials: cred }"]);
  const fp = s.slice(s.indexOf('async function fromPage'), s.indexOf('async function fromScreen'));
  assert.ok(fp.includes("fetch(src, { credentials: cred })") && fp.includes("for (const cred of ['omit', 'include'])"));
  assert.ok(!/XMLHttpRequest|sendBeacon|WebSocket/.test(s));
  // fromPage chỉ được dùng trong nhánh opts.user (không trong tự quét)
  const an = s.slice(s.indexOf('async function analyzeEl'), s.indexOf('// ---------------- (a) tự quét'));
  assert.ok(an.indexOf('fromPage(el)') > an.indexOf('if (opts.user) {') && an.indexOf('fromPage(el)') < an.indexOf('} else {'));
});

test('tier1.js chỉ fetch tài nguyên trong gói (config)', () => {
  const s = read('tier1/tier1.js');
  const calls = [...s.matchAll(/fetch\(([^)]*)\)/g)].map(m => m[1]);
  assert.deepEqual(calls, ['`${base}/config.json`']);
});
