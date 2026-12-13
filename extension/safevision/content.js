// SafeVision Kiểu 3 — content script, chỉ được đăng ký trên các trang người dùng bật.
// Ảnh/video đang hiện (≥ 96 px, hiện ≥ 50% trong 0,5 s) → tầng 1 TRÊN MÁY (qua service worker → trang ẩn).
// 0.3.0: ba nhãn trên máy (ngưỡng chọn trên DEV). Giả (≥ ngưỡng FPR_DEV 5%) ⇒ viền đỏ + nhãn; Thật ⇒ không hiện gì;
// Không chắc ⇒ nhãn vàng "KHÔNG CHẮC", HOẶC nếu người dùng đã bật "gửi ảnh không chắc lên máy chủ" thì hỏi máy chủ.
// Ngoài trường hợp đó, ảnh chỉ được gửi lên máy chủ khi người dùng bấm "Vì sao?".
(() => {
  if (window.__safevisionTier1) return;
  window.__safevisionTier1 = true;
  // Phải trùng TIER1 trong sites.js (test kiểm).
  const MIN_SIDE = 96, VIDEO_FRAMES = 4, VIDEO_INTERVAL_MS = 1000, VISIBLE_MS = 500;
  const done = new WeakMap();      // phần tử → khoá đã xử lý (src)
  const alerts = new Map();        // phần tử → { badge, outline, outlineOffset }
  let enabled = false, io = null, mo = null, raf = 0, sendUncertain = false;

  const host = location.hostname.toLowerCase();
  const matches = (site) => host === site || host.endsWith('.' + site);

  const send = (msg) => new Promise(res => {
    try { chrome.runtime.sendMessage(msg, r => res(chrome.runtime.lastError ? { error: 'runtime' } : r)); }
    catch { res({ error: 'runtime' }); }
  });

  function capture(el, maxSide = 1280) {    // vẽ phần tử vào canvas; ném lỗi nếu canvas bị "taint"
    const w = el.videoWidth || el.naturalWidth, h = el.videoHeight || el.naturalHeight;
    if (!w || !h) return null;
    const s = Math.min(1, maxSide / Math.max(w, h));
    const c = document.createElement('canvas');
    c.width = Math.round(w * s); c.height = Math.round(h * s);
    c.getContext('2d').drawImage(el, 0, 0, c.width, c.height);
    return c.toDataURL('image/jpeg', 0.92);
  }

  const bigEnough = el => {
    const r = el.getBoundingClientRect();
    const nw = el.videoWidth || el.naturalWidth || 0, nh = el.videoHeight || el.naturalHeight || 0;
    return r.width >= MIN_SIDE && r.height >= MIN_SIDE && nw >= MIN_SIDE && nh >= MIN_SIDE;
  };

  async function checkImage(el) {
    const src = el.currentSrc || el.src;
    if (!src || done.get(el) === src || !bigEnough(el)) return;
    done.set(el, src);
    let url = src, local = null;
    if (!/^https?:/.test(src)) { try { local = capture(el); } catch { return; } if (!local) return; url = local; }
    let r = await send({ type: 'sv-analyze', item: { kind: 'image', url } });
    if (r?.error === 'fetch' && !local) {           // không có quyền tải từ CDN ⇒ thử vẽ trực tiếp (được nếu không taint)
      try { local = capture(el); } catch { return; }
      if (!local) return;
      r = await send({ type: 'sv-analyze', item: { kind: 'image', url: local } });
    }
    await decide(el, r, /^https?:/.test(src) ? src : local);
  }

  // Một chỗ duy nhất quyết định hiện gì (test tĩnh kiểm): Giả ⇒ đỏ; Không chắc ⇒ vàng hoặc hỏi máy chủ (chỉ khi đã bật).
  async function decide(el, r, whySrc) {
    if (!enabled || !r || r.error || r.skipped) return;
    if (r.alert) return mark(el, whySrc, 'fake');
    if (r.label3 !== 'uncertain') return;
    if (sendUncertain) {
      const s = await send({ type: 'sv-server-check', srcUrl: whySrc });
      if (!enabled) return;
      if (s?.verdict3 === 'FAKE') return mark(el, whySrc, 'fake-server');
      if (s?.verdict3 === 'REAL') return;
    }
    return mark(el, whySrc, 'uncertain');
  }

  async function checkVideo(el) {
    const key = el.currentSrc || el.src || 'video';
    if (done.get(el) === key || el.paused || el.readyState < 2 || !bigEnough(el)) return;
    done.set(el, key);
    const frames = [];
    for (let k = 0; k < VIDEO_FRAMES && enabled; k++) {
      if (k) await new Promise(r => setTimeout(r, VIDEO_INTERVAL_MS));
      try { const f = capture(el); if (f) frames.push(f); } catch { return; }   // video khác nguồn ⇒ bỏ qua
    }
    if (!frames.length) return;
    const r = await send({ type: 'sv-analyze', item: { kind: 'frames', frames } });
    await decide(el, r, frames[Math.max(0, r.bestFrame)]);
  }

  const TEXT = {
    fake: '⚠ SafeVision: có dấu hiệu bị làm giả',
    'fake-server': '⚠ SafeVision (máy chủ): có dấu hiệu bị làm giả',
    uncertain: 'SafeVision: KHÔNG CHẮC — hãy gọi điện xác minh trực tiếp với người thân',
  };
  function mark(el, whySrc, kind) {
    if (alerts.has(el)) return;
    const badge = document.createElement('div');
    badge.className = 'safevision-badge' + (kind === 'uncertain' ? ' safevision-uncertain' : '');
    badge.setAttribute('role', kind === 'uncertain' ? 'status' : 'alert');
    const t = document.createElement('span');
    t.textContent = TEXT[kind];
    const why = document.createElement('button');
    why.type = 'button'; why.textContent = 'Vì sao?';
    why.title = 'Gửi ảnh này lên máy chủ SafeVision để phân tích kỹ và giải thích';
    why.onclick = (e) => { e.preventDefault(); e.stopPropagation(); send({ type: 'sv-why', srcUrl: whySrc, pageUrl: location.href }); };
    const x = document.createElement('button');
    x.type = 'button'; x.textContent = '×'; x.className = 'safevision-close'; x.setAttribute('aria-label', 'Ẩn cảnh báo');
    x.onclick = (e) => { e.preventDefault(); e.stopPropagation(); unmark(el); };
    badge.append(t, why, x);
    document.body.appendChild(badge);
    alerts.set(el, { badge, outline: el.style.outline, outlineOffset: el.style.outlineOffset });
    el.style.outline = kind === 'uncertain' ? '3px dashed #b88600' : '3px solid #d1242f';
    el.style.outlineOffset = '-3px';
    el.dataset.safevision = kind;
    place();
  }

  function unmark(el) {
    const a = alerts.get(el);
    if (!a) return;
    a.badge.remove();
    el.style.outline = a.outline; el.style.outlineOffset = a.outlineOffset;
    delete el.dataset.safevision;
    alerts.delete(el);
  }

  function place() {
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(() => {
      for (const [el, a] of alerts) {
        if (!el.isConnected) { unmark(el); continue; }
        const r = el.getBoundingClientRect();
        a.badge.style.top = `${Math.max(0, r.top) + 4}px`;
        a.badge.style.left = `${Math.max(0, r.left) + 4}px`;
        a.badge.hidden = r.bottom < 0 || r.top > innerHeight || r.width === 0;
      }
    });
  }

  const timers = new WeakMap();
  function onIntersect(entries) {
    for (const e of entries) {
      const el = e.target;
      clearTimeout(timers.get(el));
      if (!e.isIntersecting) continue;
      timers.set(el, setTimeout(() => {
        if (!enabled) return;
        (el.tagName === 'VIDEO' ? checkVideo(el) : checkImage(el)).catch(() => {});
      }, VISIBLE_MS));
    }
  }

  function watch(root) {
    const els = root.matches?.('img,video') ? [root] : root.querySelectorAll?.('img,video') || [];
    for (const el of els) {
      io.observe(el);
      if (el.tagName === 'VIDEO' && !el.__svPlay) {
        el.__svPlay = true;
        el.addEventListener('playing', () => { if (enabled) checkVideo(el).catch(() => {}); });
      }
    }
  }

  function start() {
    if (enabled) return;
    enabled = true;
    io = new IntersectionObserver(onIntersect, { threshold: 0.5 });
    mo = new MutationObserver(ms => { for (const m of ms) for (const n of m.addedNodes) if (n.nodeType === 1) watch(n); });
    watch(document);
    mo.observe(document.documentElement, { childList: true, subtree: true });
    addEventListener('scroll', place, true);
    addEventListener('resize', place);
  }

  function stop() {
    enabled = false;
    io?.disconnect(); mo?.disconnect();
    for (const el of [...alerts.keys()]) unmark(el);
    removeEventListener('scroll', place, true);
    removeEventListener('resize', place);
  }

  async function refresh() {
    const { sites, sendUncertain: su } = await chrome.storage.sync.get({ sites: null, sendUncertain: false });
    sendUncertain = !!su;
    const on = !!sites && Object.entries(sites).some(([s, v]) => v && matches(s));
    on ? start() : stop();
  }

  chrome.storage.onChanged.addListener((ch, area) => { if (area === 'sync' && (ch.sites || ch.sendUncertain)) refresh(); });
  refresh();
})();
