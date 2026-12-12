/**
 * V7 A1: upload with client-side timing marks.
 *
 * fetch() cannot report when the request body has finished uploading, so the
 * image upload uses XMLHttpRequest (upload.onload). Marks (ms, performance.now):
 *   start    – request sent
 *   uploaded – request body fully sent
 *   response – response fully received (verdict available)
 * The Server-Timing header (exposed by the API via CORS) is parsed alongside.
 */

export function parseServerTiming(header) {
  const out = {};
  if (!header) return out;
  for (const part of header.split(',')) {
    const [name, ...params] = part.split(';').map((s) => s.trim());
    if (!name) continue;
    const entry = {};
    for (const p of params) {
      const i = p.indexOf('=');
      if (i > 0) entry[p.slice(0, i)] = p.slice(i + 1).replace(/^"|"$/g, '');
    }
    out[name] = entry.dur !== undefined ? Number(entry.dur) : (entry.desc ?? true);
  }
  return out;
}

export function postFormWithTiming(url, body, {
  XHR = globalThis.XMLHttpRequest,
  now = () => globalThis.performance.now(),
  timeoutMs = 0,
} = {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XHR();
    const marks = { start: 0, uploaded: null, response: null };
    xhr.open('POST', url, true);
    xhr.responseType = 'text';
    if (timeoutMs > 0) xhr.timeout = timeoutMs;
    if (xhr.upload) xhr.upload.onload = () => { marks.uploaded = now(); };
    xhr.onload = () => {
      marks.response = now();
      if (marks.uploaded === null) marks.uploaded = marks.response;
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch (_) { data = null; }
      resolve({
        status: xhr.status,
        ok: xhr.status >= 200 && xhr.status < 300,
        data,
        marks,
        serverTiming: parseServerTiming(xhr.getResponseHeader('Server-Timing')),
      });
    };
    const fail = (kind) => () => reject(Object.assign(new Error(kind), { kind }));
    xhr.onerror = fail('network');
    xhr.ontimeout = fail('timeout');
    xhr.onabort = fail('abort');
    marks.start = now();
    xhr.send(body);
  });
}

export function summarizeTiming(tClick, tSend, res) {
  const m = res.marks;
  return {
    prepare_ms: round(tSend - tClick),
    upload_ms: round(m.uploaded - m.start),
    wait_ms: round(m.response - m.uploaded),
    to_verdict_ms: round(m.response - tClick),
    server: res.serverTiming,
  };
}

function round(x) { return Math.round(x * 10) / 10; }
