import assert from 'node:assert/strict';
import { parseServerTiming, postFormWithTiming, summarizeTiming } from '../src/uploadTiming.js';

const st = parseServerTiming('save;dur=1.5, face;dur=320.0, server;dur=600.2, edge;desc="SIN", proxy_upstream;dur=900');
assert.deepEqual(st, { save: 1.5, face: 320, server: 600.2, edge: 'SIN', proxy_upstream: 900 });
assert.deepEqual(parseServerTiming(null), {});

let clock = 0;
const now = () => clock;
class FakeXHR {
  constructor() { this.upload = {}; this.headers = { 'Server-Timing': 'server;dur=500' }; }
  open(m, u) { this.method = m; this.url = u; }
  getResponseHeader(h) { return this.headers[h] ?? null; }
  send(body) {
    this.body = body;
    clock = 100; this.upload.onload();
    clock = 700; this.status = 200; this.responseText = '{"final":{"verdict":"FAKE"}}'; this.onload();
  }
}
const res = await postFormWithTiming('/gpu-api/api/v1/analyze/image', 'BODY', { XHR: FakeXHR, now });
assert.equal(res.ok, true);
assert.equal(res.data.final.verdict, 'FAKE');
assert.deepEqual(res.marks, { start: 0, uploaded: 100, response: 700 });
const t = summarizeTiming(-20, 0, res);
assert.deepEqual(t, { prepare_ms: 20, upload_ms: 100, wait_ms: 600, to_verdict_ms: 720, server: { server: 500 } });

class ErrXHR extends FakeXHR { send() { this.onerror(); } }
await assert.rejects(postFormWithTiming('/x', 'B', { XHR: ErrXHR, now }), /network/);
class BadJson extends FakeXHR { send() { this.status = 500; this.responseText = '<html>'; this.onload(); } }
const bad = await postFormWithTiming('/x', 'B', { XHR: BadJson, now });
assert.equal(bad.ok, false); assert.equal(bad.data, null);
console.log('upload timing PASS: Server-Timing parse, marks, summary, network error, non-JSON error');
