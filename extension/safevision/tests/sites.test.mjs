// node --test: sites.js (chuẩn hoá tên miền, khớp host, giới hạn tần suất) + hằng số content.js trùng TIER1.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { DEFAULT_SITES, TIER1, normalizeSite, hostMatches, siteFor, pagePatterns, enabledSites, RateLimiter } from '../sites.js';

test('mặc định đúng 3 trang', () => assert.deepEqual(DEFAULT_SITES, ['messenger.com', 'chat.zalo.me', 'facebook.com']));

test('normalizeSite', () => {
  assert.equal(normalizeSite('https://www.Facebook.com/abc?x=1'), 'facebook.com');
  assert.equal(normalizeSite('chat.zalo.me'), 'chat.zalo.me');
  assert.equal(normalizeSite('localhost'), null);
  assert.equal(normalizeSite('not a host'), null);
  assert.equal(normalizeSite('http://instagram.com:8080/'), 'instagram.com');
});

test('hostMatches / siteFor', () => {
  assert.ok(hostMatches('www.facebook.com', 'facebook.com'));
  assert.ok(hostMatches('facebook.com', 'facebook.com'));
  assert.ok(!hostMatches('evilfacebook.com', 'facebook.com'));
  assert.ok(!hostMatches('zalo.me', 'chat.zalo.me'));
  const s = { 'facebook.com': true, 'm.facebook.com': false };
  assert.equal(siteFor('m.facebook.com', s), 'm.facebook.com');
  assert.equal(siteFor('www.facebook.com', s), 'facebook.com');
  assert.equal(siteFor('example.com', s), null);
});

test('pagePatterns / enabledSites', () => {
  assert.deepEqual(pagePatterns('messenger.com'), ['*://messenger.com/*', '*://*.messenger.com/*']);
  assert.deepEqual(enabledSites({ b: true, a: true, c: false }), ['a', 'b']);
});

test('RateLimiter: tối đa N trong 60 s', () => {
  let t = 0;
  const r = new RateLimiter(3, () => t);
  assert.deepEqual([r.allow(), r.allow(), r.allow(), r.allow()], [true, true, true, false]);
  t = 60001;
  assert.ok(r.allow());
});

test('content.js dùng đúng hằng số TIER1', () => {
  const src = fs.readFileSync(new URL('../content.js', import.meta.url), 'utf8');
  const get = k => Number(src.match(new RegExp(`${k} = (\\d+)`))[1]);
  assert.equal(get('MIN_SIDE'), TIER1.minSidePx);
  assert.equal(get('VIDEO_FRAMES'), TIER1.videoFrames);
  assert.equal(get('VIDEO_INTERVAL_MS'), TIER1.videoIntervalMs);
  assert.equal(get('VISIBLE_MS'), TIER1.visibleMs);
});

// 0.3.0: tầng 1 = học trò C3(i); ngưỡng từ eval_runs/v7/c3_two_tier/student/result.json (DEV-máy, PREREG_V7_ADDON §3).
test('config.json tầng 1 khớp TIER1 và ngưỡng học trò (C3)', () => {
  const cfg = JSON.parse(fs.readFileSync(new URL('../tier1/config.json', import.meta.url)));
  assert.equal(cfg.min_side_px, TIER1.minSidePx);
  assert.equal(cfg.video.frames, TIER1.videoFrames);
  assert.equal(cfg.max_per_minute, TIER1.maxPerMinute);
  assert.equal(cfg.threshold_B, 0.7195072770118714);
  assert.equal(cfg.t_low, 0.1187899336218833);
  assert.equal(cfg.input_size, 224);
  assert.equal(cfg.calibrator, null);
  assert.equal(cfg.models.blending.file, 'student_cam.onnx');   // 0.4.0: = student.onnx + đầu ra cam (logits giống hệt)
  assert.ok(cfg.models.blending.size < 30 * 2 ** 20);
});
