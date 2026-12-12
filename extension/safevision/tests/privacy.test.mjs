// node --test: kiểm tĩnh — tầng 1 không gửi ảnh lên máy chủ; chỉ luồng "Vì sao?" (result.js) gọi API.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
const read = f => fs.readFileSync(new URL(`../${f}`, import.meta.url), 'utf8');

test('chỉ result.js import api.js (gọi máy chủ)', () => {
  for (const f of ['background.js', 'content.js', 'offscreen.js', 'popup.js', 'sites.js', 'tier1/tier1.js', 'tier1/modelStore.js', 'defaults.js'])
    assert.ok(!/from '\.\/api\.js'|from '\.\.\/api\.js'/.test(read(f)), f);
  assert.ok(/from '\.\/api\.js'/.test(read('result.js')));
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

test('content script chỉ cảnh báo khi r.alert (không hiện vùng lưng chừng)', () => {
  const s = read('content.js');
  const marks = [...s.matchAll(/if \(enabled && r\?\.alert\) mark\(/g)].length;
  assert.equal(marks, 2);   // ảnh + video
  assert.equal([...s.matchAll(/[^n] mark\(el/g)].length, 2);   // không có lời gọi mark nào khác ngoài 2 chỗ trên
});
