import assert from 'node:assert/strict';
import { loadModel, sha256Hex } from '../tier1/modelStore.js';

const data = new TextEncoder().encode('fake-onnx-bytes-0123456789');
const spec = { file: 'm.onnx', sha256: await sha256Hex(data), size: data.length };
class MemCache { constructor() { this.m = new Map(); } async match(k) { return this.m.get(k)?.clone(); } async put(k, r) { this.m.set(k, r); } async delete(k) { this.m.delete(k); } }
const store = new MemCache();
const cachesImpl = { open: async () => store };
let calls = 0;
const ok = async () => { calls += 1; return new Response(data, { headers: { 'content-length': String(data.length) } }); };
const ev = [];
let b = await loadModel(spec, ['https://x/m.onnx'], { fetchImpl: ok, cachesImpl, onProgress: (e) => ev.push(e.state) });
assert.deepEqual([...b], [...data]); assert.equal(calls, 1);
assert.ok(ev.includes('downloading') && ev.at(-1) === 'ready');
// second load: from cache, no network
b = await loadModel(spec, ['https://x/m.onnx'], { fetchImpl: ok, cachesImpl }); assert.equal(calls, 1);
// wrong hash from first URL → falls back to second URL
const bad = async (u) => (u.includes('bad') ? new Response(new Uint8Array([1, 2, 3])) : ok());
const store2 = new MemCache();
b = await loadModel(spec, ['https://bad/m', 'https://good/m'], { fetchImpl: bad, cachesImpl: { open: async () => store2 } });
assert.deepEqual([...b], [...data]);
// all fail → throws, error event
const ev2 = [];
await assert.rejects(loadModel(spec, ['https://bad/m'], { fetchImpl: bad, cachesImpl: { open: async () => new MemCache() }, onProgress: (e) => ev2.push(e.state) }), /SHA-256/);
assert.equal(ev2.at(-1), 'error');
// corrupted cache entry → re-download
const store3 = new MemCache(); await store3.put(`https://safevision.local/models/${spec.sha256}/m.onnx`, new Response(new Uint8Array([9])));
calls = 0; b = await loadModel(spec, ['https://x/m.onnx'], { fetchImpl: ok, cachesImpl: { open: async () => store3 } }); assert.equal(calls, 1);
console.log('model store PASS: download+verify+cache, cache hit, bad hash fallback, all-fail error, corrupted cache re-download');
