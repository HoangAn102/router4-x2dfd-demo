// Time-to-first-word của lời giải thích 0.4.0: POST ô mặt 256×256 PNG (đúng thứ addon gửi) → verdict → poll
// /api/v1/analyze/explanation/{rid} (250 ms khi streaming, 400 ms khi pending, như offscreen.js) tới chữ đầu tiên và tới xong.
//   node tools/v7/ttfw_probe.mjs BASE CROPS_DIR N OUT_CSV
import fs from 'node:fs';
import path from 'node:path';
const [BASE, DIR, N = '10', OUT] = process.argv.slice(2);
const files = fs.readdirSync(DIR).filter(f => f.endsWith('.png')).sort().slice(0, Number(N));
const sleep = ms => new Promise(r => setTimeout(r, ms));
const rows = ['image,base,verdict_ms,first_word_ms,done_ms,status,server_verdict,explanation_chars,error'];
for (const f of files) {
  const t0 = performance.now();
  let row = { verdict: '', first: '', done: '', status: '', sv: '', chars: '', err: '' };
  try {
    const fd = new FormData();
    fd.append('file', new Blob([fs.readFileSync(path.join(DIR, f))], { type: 'image/png' }), 'face.png');
    const r = await fetch(`${BASE}/api/v1/analyze/image`, { method: 'POST', body: fd, signal: AbortSignal.timeout(60000) });
    const j = await r.json();
    row.verdict = (performance.now() - t0).toFixed(0);
    if (!r.ok) throw new Error(`HTTP ${r.status} ${j?.error?.code || ''}`);
    row.sv = j.final?.verdict_3 || j.final?.verdict || '';
    if (j.final?.explanation && j.provenance?.explanation_status !== 'pending') { row.first = row.done = row.verdict; row.status = 'inline'; row.chars = j.final.explanation.length; }
    else {
      for (const end = performance.now() + 180000; performance.now() < end;) {
        const q = await fetch(`${BASE}/api/v1/analyze/explanation/${encodeURIComponent(j.request_id)}`, { signal: AbortSignal.timeout(20000) });
        const s = q.ok ? await q.json() : { status: `http${q.status}` };
        if (!row.first && ((s.status === 'streaming' && s.partial?.trim()) || (s.status === 'ready' && s.explanation))) row.first = (performance.now() - t0).toFixed(0);
        if (s.status === 'ready') { row.done = (performance.now() - t0).toFixed(0); row.status = 'ready'; row.chars = (s.explanation || '').length; break; }
        if (['failed', 'cancelled'].includes(s.status) || q.status === 404) { row.status = s.status; break; }
        await sleep(s.status === 'streaming' ? 250 : 400);
      }
    }
  } catch (e) { row.err = String(e?.message || e).replace(/,/g, ';'); }
  rows.push([f, BASE, row.verdict, row.first, row.done, row.status, row.sv, row.chars, row.err].join(','));
  console.log(rows.at(-1));
}
fs.writeFileSync(OUT, rows.join('\n') + '\n');
