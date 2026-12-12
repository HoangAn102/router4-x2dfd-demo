// Dữ liệu giả cho chế độ thử (không gọi máy chủ). Kết luận phụ thuộc kích thước ảnh để thử cả hai nhánh.
export function mockFetch({ async = true, delayMs = 300 } = {}) {
  const store = new Map();
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const json = (obj, status = 200) => new Response(JSON.stringify(obj), { status, headers: { 'Content-Type': 'application/json' } });
  return async (url, init = {}) => {
    await sleep(delayMs);
    if (url.endsWith('/api/v1/analyze/image')) {
      const file = init.body.get('file');
      if (file.size < 100) return json({ status: 'error', error: { code: 'NO_FACE_DETECTED', message: 'no face' } }, 400);
      const fake = file.size % 2 === 1;
      const id = `mock-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
      const explanation = fake
        ? 'This image is fake. The blending boundary around the jaw shows inconsistent lighting and texture.'
        : 'This image is real. Skin texture, lighting and facial boundaries look natural.';
      store.set(id, { t: Date.now(), verdict: fake ? 'FAKE' : 'REAL', explanation });
      return json({
        request_id: id, status: 'ok', media_type: 'image',
        router: { selected_expert: 'blending', selected_alias: 'Blending', router_confidence: 0.62, margin: 0.3 },
        expert: { name: 'blending', raw_score: 0.5, calibrated_score: 0.5, score_direction: 'fake_probability' },
        final: { verdict: fake ? 'FAKE' : 'REAL', fake_probability: fake ? 0.87 : 0.12, real_probability: fake ? 0.13 : 0.88,
          continuous_score: fake ? 0.87 : 0.12, decision_threshold: 0.4610168, on_template: true,
          explanation: async ? null : explanation, explanation_consistent: async ? null : true },
        reliability: { level: 'normal', reasons: [] }, timing_ms: { total: 500 },
        provenance: { mode: 'mock', llava_uses_image: 'true', ...(async ? { explanation_status: 'pending' } : {}) },
      });
    }
    const m = url.match(/\/api\/v1\/analyze\/explanation\/([^/]+)$/);
    if (m) {
      const it = store.get(decodeURIComponent(m[1]));
      if (!it) return json({ status: 'error', error: { code: 'EXPLANATION_NOT_FOUND' } }, 404);
      const ready = Date.now() - it.t > 1500;
      return json({ request_id: m[1], status: ready ? 'ready' : 'pending', verdict: it.verdict,
        explanation: ready ? it.explanation : null, explanation_consistent: ready ? true : null });
    }
    return json({ error: { code: 'NOT_FOUND' } }, 404);
  };
}
