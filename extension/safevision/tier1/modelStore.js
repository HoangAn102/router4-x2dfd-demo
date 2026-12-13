// SafeVision 0.3.0 (C1): mô hình nặng KHÔNG nằm trong gói. Lần đầu tải từ máy chủ SafeVision, kiểm SHA-256,
// lưu vào Cache Storage của extension; các lần sau đọc từ cache (vẫn kiểm SHA-256). Không gửi dữ liệu người dùng.

const CACHE = 'sv-models-v1';

export async function sha256Hex(buf) {
  const d = await crypto.subtle.digest('SHA-256', buf);
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

// spec = { file, sha256, size } ; urls = danh sách URL thử lần lượt
export async function loadModel(spec, urls, {
  onProgress = () => {}, fetchImpl = globalThis.fetch, cachesImpl = globalThis.caches,
} = {}) {
  const key = `https://safevision.local/models/${spec.sha256}/${spec.file}`;
  const cache = cachesImpl ? await cachesImpl.open(CACHE) : null;
  if (cache) {
    const hit = await cache.match(key);
    if (hit) {
      const buf = await hit.arrayBuffer();
      if ((await sha256Hex(buf)) === spec.sha256) { onProgress({ state: 'ready', source: 'cache', file: spec.file }); return new Uint8Array(buf); }
      await cache.delete(key);  // hỏng ⇒ tải lại
    }
  }
  let lastErr = null;
  for (const url of urls) {
    try {
      const r = await fetchImpl(url, { credentials: 'omit', cache: 'no-store' });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const total = Number(r.headers.get('content-length')) || spec.size || 0;
      let buf;
      if (r.body && r.body.getReader) {
        const reader = r.body.getReader(); const parts = []; let got = 0;
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          parts.push(value); got += value.length;
          onProgress({ state: 'downloading', file: spec.file, got, total, pct: total ? Math.min(100, Math.round((100 * got) / total)) : null });
        }
        buf = new Uint8Array(got); let o = 0;
        for (const p of parts) { buf.set(p, o); o += p.length; }
      } else {
        buf = new Uint8Array(await r.arrayBuffer());
      }
      const h = await sha256Hex(buf);
      if (h !== spec.sha256) throw new Error(`SHA-256 sai (${h.slice(0, 12)}…)`);
      if (cache) await cache.put(key, new Response(buf, { headers: { 'content-type': 'application/octet-stream' } }));
      onProgress({ state: 'ready', source: 'network', file: spec.file });
      return buf;
    } catch (e) {
      lastErr = e;
    }
  }
  onProgress({ state: 'error', file: spec.file, message: String(lastErr?.message || lastErr) });
  throw lastErr || new Error('no url');
}
