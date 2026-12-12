// SafeVision Kiểu 3 — content script, chỉ được đăng ký trên các trang người dùng bật.
// Ảnh/video đang hiện (≥ 96 px, hiện ≥ 50% trong 0,5 s) → tầng 1 TRÊN MÁY (qua service worker → trang ẩn).
// CHỈ khi điểm ≥ ngưỡng FPR_DEV 5% mới hiện viền đỏ + nhãn; vùng lưng chừng và ảnh "thật" không hiện gì.
// Không gửi ảnh lên máy chủ trừ khi người dùng bấm "Vì sao?".
(() => {
  if (window.__safevisionTier1) return;
  window.__safevisionTier1 = true;
  // Phải trùng TIER1 trong sites.js (test kiểm).
  const MIN_SIDE = 96, VIDEO_FRAMES = 4, VIDEO_INTERVAL_MS = 1000, VISIBLE_MS = 500;
  const done = new WeakMap();      // phần tử → khoá đã xử lý (src)
  const alerts = new Map();        // phần tử → { badge, outline, outlineOffset }
  let enabled = false, io = null, mo = null, raf = 0;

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
    if (enabled && r?.alert) mark(el, /^https?:/.test(src) ? src : local);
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
    if (enabled && r?.alert) mark(el, frames[Math.max(0, r.bestFrame)]);
  }

  function mark(el, whySrc) {
    if (alerts.has(el)) return;
    const badge = document.createElement('div');
    badge.className = 'safevision-badge';
    badge.setAttribute('role', 'alert');
    const t = document.createElement('span');
    t.textContent = '⚠ SafeVision: có dấu hiệu bị làm giả';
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
    el.style.outline = '3px solid #d1242f';
    el.style.outlineOffset = '-3px';
    el.dataset.safevision = 'alert';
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
    const { sites } = await chrome.storage.sync.get({ sites: null });
    const on = !!sites && Object.entries(sites).some(([s, v]) => v && matches(s));
    on ? start() : stop();
  }

  chrome.storage.onChanged.addListener((ch, area) => { if (area === 'sync' && ch.sites) refresh(); });
  refresh();
})();
