// SafeVision — content script.
// (a) Tự quét (chỉ trên các trang người dùng bật): ảnh/video đang hiện (≥ 96 px, hiện ≥ 50% trong 0,5 s, IntersectionObserver,
//     không quét ảnh ngoài màn hình, giới hạn tần suất ở background) → tầng 1 TRÊN MÁY → gắn nhãn lên ảnh (giả: viền đỏ;
//     không chắc: nhãn vàng; thật: không hiện gì). Tự quét KHÔNG BAO GIỜ gửi ảnh lên máy chủ.
// (b) 0.4.0 — một cú bấm: trỏ chuột vào ảnh có mặt (≥ 96 px) ⇒ nút 🛡 ở góc; bấm 🛡 hoặc Alt+S ⇒ thẻ kết quả cạnh ảnh.
//     Đã đồng ý ⇒ stream lời giải thích (chỉ gửi ô mặt đã cắt); chưa/không đồng ý ⇒ bản đồ nhiệt trên máy.
//     Nút 🛡 là phần tử riêng của SafeVision; không chặn/sửa sự kiện click của trang.
(() => {
  if (window.__safevisionTier1) return;
  window.__safevisionTier1 = true;
  // Phải trùng TIER1 trong sites.js (test kiểm).
  const MIN_SIDE = 96, VIDEO_FRAMES = 4, VIDEO_INTERVAL_MS = 1000, VISIBLE_MS = 500;
  const done = new WeakMap();      // phần tử → khoá đã tự quét (src)
  const results = new WeakMap();   // phần tử → { key, r } kết quả tầng 1 gần nhất (tự quét hoặc trỏ chuột)
  const alerts = new Map();        // phần tử → { badge, outline, outlineOffset }
  const cards = new Map();         // phần tử → thẻ kết quả
  let enabled = false, io = null, mo = null, raf = 0;

  const host = location.hostname.toLowerCase();
  const matches = (site) => host === site || host.endsWith('.' + site);

  const send = (msg) => new Promise(res => {
    try { chrome.runtime.sendMessage(msg, r => res(chrome.runtime.lastError ? { error: 'runtime' } : r)); }
    catch { res({ error: 'runtime' }); }
  });

  // Vẽ phần tử vào OffscreenCanvas rồi mã hoá JPEG BẤT ĐỒNG BỘ (không chặn luồng chính lâu); lỗi nếu canvas bị "taint".
  async function capture(el, maxSide = 1280) {
    const w = el.videoWidth || el.naturalWidth, h = el.videoHeight || el.naturalHeight;
    if (!w || !h) return null;
    const s = Math.min(1, maxSide / Math.max(w, h));
    const c = new OffscreenCanvas(Math.round(w * s), Math.round(h * s));
    c.getContext('2d').drawImage(el, 0, 0, c.width, c.height);
    const b = await c.convertToBlob({ type: 'image/jpeg', quality: 0.92 });
    return new Promise((res, rej) => { const f = new FileReader(); f.onload = () => res(f.result); f.onerror = rej; f.readAsDataURL(b); });
  }

  const bigEnough = el => {
    const r = el.getBoundingClientRect();
    const nw = el.videoWidth || el.naturalWidth || 0, nh = el.videoHeight || el.naturalHeight || 0;
    return r.width >= MIN_SIDE && r.height >= MIN_SIDE && nw >= MIN_SIDE && nh >= MIN_SIDE;
  };
  const keyOf = el => (el.tagName === 'VIDEO' ? `${el.currentSrc || el.src || 'video'}#${Math.floor(el.currentTime || 0)}` : el.currentSrc || el.src);

  const blobToDataURL = (b) => new Promise((res, rej) => { const f = new FileReader(); f.onload = () => res(f.result); f.onerror = rej; f.readAsDataURL(b); });
  async function shrink(blob, maxSide = 1280) {   // ảnh tải được (có thể rất lớn) → JPEG ≤ 1280 px, mã hoá bất đồng bộ
    const bmp = await createImageBitmap(blob);
    const s = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
    const c = new OffscreenCanvas(Math.round(bmp.width * s), Math.round(bmp.height * s));
    c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height); bmp.close();
    return blobToDataURL(await c.convertToBlob({ type: 'image/jpeg', quality: 0.92 }));
  }
  // 0.4.0 (lỗi "Failed to fetch"): khi NGƯỜI DÙNG yêu cầu, lấy ảnh từ chính phần tử đang hiển thị trên trang thay vì để
  // extension tải lại URL (URL ký của CDN có thể đã hết hạn; ảnh blob: không tải lại được từ nơi khác).
  async function fromPage(el) {
    try { const d = await capture(el); if (d) return { url: d, via: 'canvas' }; } catch { /* canvas bị taint (ảnh khác nguồn) */ }
    const src = el.currentSrc || el.src;
    if (el.tagName !== 'VIDEO' && /^(https?|blob):/.test(src || '')) {
      // cùng URL trang đang hiển thị (thường lấy từ bộ nhớ đệm của trình duyệt): không cookie trước (CDN trả ACAO *),
      // rồi kèm cookie của trang
      for (const cred of ['omit', 'include']) {
        try {
          const r = await fetch(src, { credentials: cred });
          if (r.ok) { const b = await r.blob(); if (/^image\//.test(b.type)) return { url: await shrink(b), via: 'page-fetch' }; }
        } catch { /* CORS chặn */ }
      }
    }
    return null;
  }
  // Cuối cùng: chụp đúng vùng ảnh đang hiện trên tab (ẩn tạm nút/thẻ SafeVision để không lẫn vào ảnh).
  async function fromScreen(el, opts) {
    const overlays = [shield, ...cards.values(), ...[...alerts.values()].map(a => a.badge)];
    const vis = overlays.map(o => o.style.visibility);
    overlays.forEach(o => { o.style.visibility = 'hidden'; });
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    const b = el.getBoundingClientRect();
    const rect = { x: Math.max(0, b.left), y: Math.max(0, b.top), w: Math.min(innerWidth, b.right) - Math.max(0, b.left), h: Math.min(innerHeight, b.bottom) - Math.max(0, b.top) };
    const r = await send({ type: 'sv-capture-tab', rect, dpr: devicePixelRatio || 1, detail: !!opts.detail });
    overlays.forEach((o, i) => { o.style.visibility = vis[i]; });
    return r;
  }

  // Một ảnh (hoặc khung hiện tại của video) → tầng 1 trên máy. opts.user: cú bấm/trỏ của người dùng (không giới hạn tần suất);
  // opts.detail: kèm ô mặt đã căn + CAM (cho thẻ kết quả); opts.screen: được phép chụp vùng tab (menu chuột phải / Alt+S).
  async function analyzeEl(el, opts = {}) {
    const src = keyOf(el);
    const ask = (url, nocache) => send({ type: 'sv-analyze', item: { kind: 'image', url, nocache }, user: !!opts.user, detail: !!opts.detail });
    const okR = r => r && !r.error && !r.skipped;
    let r = null, via = null;
    if (opts.user) {
      const p = await fromPage(el);
      if (p) { r = await ask(p.url, true); via = p.via; }
      if (!okR(r) && /^https?:/.test(src || '') && el.tagName !== 'VIDEO') { r = await ask(src); via = 'url'; }
      if (!okR(r) && opts.screen) { r = await fromScreen(el, opts); via = 'screen'; }
    } else {
      let url = el.tagName === 'VIDEO' ? null : src, local = null;
      if (!url || !/^https?:/.test(url)) {
        try { local = await capture(el); } catch { return { error: 'taint' }; }
        if (!local) return { error: 'empty' };
        url = local;
      }
      r = await ask(url); via = local ? 'canvas' : 'url';
      if (r?.error === 'fetch' && !local) {           // không có quyền tải từ CDN ⇒ thử vẽ trực tiếp (được nếu không taint)
        try { local = await capture(el); } catch { return { error: 'taint' }; }
        if (!local) return { error: 'empty' };
        r = await ask(local); via = 'canvas';
      }
    }
    if (okR(r)) { r.via = via; results.set(el, { key: src, r }); }
    return r || { error: 'fetch' };
  }

  // ---------------- (a) tự quét: chỉ gắn nhãn, không gửi gì lên máy chủ ----------------
  async function checkImage(el) {
    const src = el.currentSrc || el.src;
    if (!src || done.get(el) === src || !bigEnough(el)) return;
    done.set(el, src);
    const r = await analyzeEl(el);
    decide(el, r);
  }

  // Một chỗ duy nhất quyết định nhãn tự quét (test tĩnh kiểm): Giả ⇒ đỏ; Không chắc ⇒ vàng; Thật ⇒ không hiện gì.
  function decide(el, r) {
    if (!enabled || !r || r.error || r.skipped) return;
    if (r.alert) return mark(el, 'fake');
    if (r.label3 === 'uncertain') return mark(el, 'uncertain');
  }

  async function checkVideo(el) {
    const key = el.currentSrc || el.src || 'video';
    if (done.get(el) === key || el.paused || el.readyState < 2 || !bigEnough(el)) return;
    done.set(el, key);
    const frames = [];
    for (let k = 0; k < VIDEO_FRAMES && enabled; k++) {
      if (k) await new Promise(r => setTimeout(r, VIDEO_INTERVAL_MS));
      try { const f = await capture(el); if (f) frames.push(f); } catch { return; }   // video khác nguồn ⇒ bỏ qua
    }
    if (!frames.length) return;
    const r = await send({ type: 'sv-analyze', item: { kind: 'frames', frames } });
    decide(el, r);
  }

  const TEXT = {
    fake: '⚠ SafeVision: có dấu hiệu bị làm giả',
    uncertain: 'SafeVision: KHÔNG CHẮC — hãy gọi điện xác minh trực tiếp với người thân',
  };
  function mark(el, kind) {
    if (alerts.has(el)) return;
    const badge = document.createElement('div');
    badge.className = 'safevision-badge' + (kind === 'uncertain' ? ' safevision-uncertain' : '');
    badge.setAttribute('role', kind === 'uncertain' ? 'status' : 'alert');
    const t = document.createElement('span');
    t.textContent = TEXT[kind];
    const why = document.createElement('button');
    why.type = 'button'; why.textContent = 'Vì sao?';
    why.title = 'Mở thẻ SafeVision cho ảnh này (như bấm 🛡)';
    why.onclick = (e) => { e.preventDefault(); e.stopPropagation(); runCheck(el, 'badge'); };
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

  // ---------------- (b) một cú bấm: nút 🛡, Alt+S, thẻ kết quả ----------------
  let hovered = null, shieldFor = null, hideTimer = 0, hoverTimer = 0;
  const shield = document.createElement('button');
  shield.type = 'button'; shield.className = 'safevision-shield'; shield.textContent = '🛡';
  shield.title = 'SafeVision: kiểm tra ảnh này (Alt+S)'; shield.setAttribute('aria-label', 'SafeVision: kiểm tra ảnh này');
  shield.hidden = true;
  // Chỉ chặn lan truyền sự kiện của CHÍNH nút 🛡 (để trang không hiểu nhầm là bấm vào nền); không đụng phần tử của trang.
  for (const t of ['pointerdown', 'mousedown', 'mouseup', 'pointerup']) shield.addEventListener(t, e => e.stopPropagation());
  shield.addEventListener('click', (e) => { e.preventDefault(); e.stopPropagation(); if (shieldFor) runCheck(shieldFor, 'shield'); });
  shield.addEventListener('pointerleave', (e) => { if (e.relatedTarget !== shieldFor) scheduleHide(); });
  shield.addEventListener('pointerenter', () => clearTimeout(hideTimer));

  const isMedia = el => el instanceof HTMLImageElement || el instanceof HTMLVideoElement;
  function showShield(el) {
    if (!el.isConnected) return;
    if (!shield.isConnected) document.documentElement.appendChild(shield);
    shieldFor = el; shield.hidden = false; clearTimeout(hideTimer);
    const r = el.getBoundingClientRect();
    shield.style.top = `${Math.max(0, r.top) + 6}px`;
    shield.style.left = `${Math.min(innerWidth, r.right) - 34}px`;
  }
  function scheduleHide() { clearTimeout(hideTimer); hideTimer = setTimeout(() => { shield.hidden = true; shieldFor = null; }, 400); }

  function onOver(e) {
    const el = e.target;
    if (!isMedia(el) || !bigEnough(el)) return;
    hovered = el;
    const known = results.get(el);
    if (known && known.key === keyOf(el)) { if (known.r.face) showShield(el); return; }
    clearTimeout(hoverTimer);
    hoverTimer = setTimeout(async () => {            // trỏ ≥ 120 ms ⇒ chấm trước trên máy (để cú bấm ra nhãn ngay)
      const r = await analyzeEl(el, { user: true });
      if (r?.face && hovered === el) showShield(el);
    }, 120);
  }
  function onOut(e) {
    if (!isMedia(e.target)) return;
    if (e.target === hovered && e.relatedTarget !== shield) { hovered = null; clearTimeout(hoverTimer); }
    if (e.target === shieldFor && e.relatedTarget !== shield) scheduleHide();
  }
  // Nghe ở pha capture, passive: chỉ đọc vị trí chuột, không bao giờ preventDefault/stopPropagation sự kiện của trang.
  let lastCtx = null;   // menu chuột phải: phần tử ảnh dưới con trỏ (chỉ đọc, không chặn menu của trang)
  document.addEventListener('contextmenu', (e) => { lastCtx = { x: e.clientX, y: e.clientY, t: Date.now() }; }, { capture: true, passive: true });
  function menuTarget(srcUrl) {
    if (lastCtx && Date.now() - lastCtx.t < 15000) {
      const el = document.elementsFromPoint(lastCtx.x, lastCtx.y).find(isMedia);
      if (el) return el;
    }
    return [...document.querySelectorAll('img, video')].find(e => e.currentSrc === srcUrl || e.src === srcUrl) || null;
  }
  document.addEventListener('pointerover', onOver, { capture: true, passive: true });
  document.addEventListener('pointerout', onOut, { capture: true, passive: true });

  const LABEL = {
    fake: ['sv-fake', '⚠ Có dấu hiệu bị làm giả'],
    uncertain: ['sv-uncertain', 'KHÔNG CHẮC — hãy gọi điện xác minh trực tiếp với người thân'],
    real: ['sv-real', 'Không thấy dấu hiệu giả mạo'],
  };
  const el$ = (tag, cls, text) => Object.assign(document.createElement(tag), cls ? { className: cls } : {}, text != null ? { textContent: text } : {});

  function openCard(el) {
    cards.get(el)?.remove();
    const card = el$('div', 'safevision-card');
    card.setAttribute('role', 'dialog'); card.setAttribute('aria-label', 'SafeVision');
    const head = el$('div', 'sv-head sv-wait');
    const title = el$('span', 'sv-title', 'SafeVision: đang kiểm tra trên máy…');
    const x = el$('button', 'sv-x', '×'); x.type = 'button'; x.setAttribute('aria-label', 'Đóng');
    x.addEventListener('click', (e) => { e.preventDefault(); e.stopPropagation(); card.remove(); cards.delete(el); });
    head.append(title, x);
    const score = el$('div', 'sv-score'), body = el$('div', 'sv-body');
    card.append(head, score, body);
    for (const t of ['pointerdown', 'mousedown', 'click']) card.addEventListener(t, e => e.stopPropagation());
    document.documentElement.appendChild(card);
    cards.set(el, card);
    place();
    return { card, head, title, score, body };
  }

  // Cú bấm 🛡 / Alt+S / "Vì sao?": nhãn trên máy ngay, rồi lời giải thích (đã đồng ý) hoặc bản đồ nhiệt (chưa đồng ý).
  async function runCheck(el, via) {
    const t0 = performance.now();
    const ui = openCard(el);
    ui.card.dataset.via = via;
    const r = await analyzeEl(el, { user: true, detail: true, screen: via === 'menu' || via === 'key' });
    ui.card.dataset.tLabel = String(Math.round(performance.now() - t0));
    ui.card.dataset.cached = String(!!r?.cached);
    if (r?.tOff != null) ui.card.dataset.tOff = String(r.tOff);
    if (r?.via) ui.card.dataset.source = r.via;
    if (!r || r.error) {
      ui.head.className = 'sv-head sv-none';
      ui.title.textContent = via === 'menu' || via === 'key'
        ? 'Không đọc được ảnh này (trang không cho đọc ảnh). Hãy mở ảnh ở kích thước đầy đủ rồi thử lại.'
        : 'Không đọc được ảnh này — thử chuột phải → "SafeVision: kiểm tra ảnh này" hoặc Alt+S';
      ui.card.dataset.state = 'error';
      return;
    }
    if (!r.face) {
      ui.head.className = 'sv-head sv-none'; ui.title.textContent = 'Không tìm thấy khuôn mặt trong ảnh';
      ui.card.dataset.state = 'noface';
      return;
    }
    const [cls, text] = LABEL[r.label3 || (r.alert ? 'fake' : 'real')] || LABEL.real;
    ui.head.className = `sv-head ${cls}`; ui.title.textContent = text;
    ui.score.textContent = `Điểm nghi giả (trên máy): ${Math.round(100 * r.B)}%`;
    ui.card.dataset.state = r.label3 || (r.alert ? 'fake' : 'real');
    const { explainConsent } = await chrome.storage.sync.get({ explainConsent: null });
    if (explainConsent === true) return startExplain(ui, r, t0);
    if (explainConsent === false) return showHeatmap(ui, r, t0);
    askConsent(ui, r, t0);
  }

  function askConsent(ui, r, t0) {
    const box = el$('div', 'sv-consent');
    box.append(el$('p', null, 'Cho phép gửi ảnh khuôn mặt (đã cắt) lên máy chủ để tạo lời giải thích?'),
      el$('p', 'sv-muted', 'Chỉ ô mặt đã cắt, chỉ khi bạn bấm 🛡 hoặc Alt+S. Tự quét không bao giờ gửi ảnh. Đổi được trong Tuỳ chọn.'));
    const yes = el$('button', 'sv-btn sv-yes', 'Cho phép'), no = el$('button', 'sv-btn sv-no', 'Không');
    yes.type = no.type = 'button';
    yes.onclick = async () => { await chrome.storage.sync.set({ explainConsent: true }); box.remove(); startExplain(ui, r, performance.now()); };
    no.onclick = async () => { await chrome.storage.sync.set({ explainConsent: false }); box.remove(); showHeatmap(ui, r, performance.now()); };
    box.append(yes, no);
    ui.body.replaceChildren(box);
    ui.card.dataset.state += ' consent';
  }

  const explainUi = new Map();   // token → ui
  async function startExplain(ui, r, t0) {
    const box = el$('div', 'sv-explain');
    const verdict = el$('div', 'sv-server'), text = el$('div', 'sv-text', 'Đang tạo lời giải thích…'), note = el$('div', 'sv-muted', '');
    box.append(verdict, text, note);
    ui.body.replaceChildren(box);
    ui.card.dataset.explain = 'pending';
    explainUi.set(r.token, { ui, verdict, text, note, t0 });
    const a = await send({ type: 'sv-explain', token: r.token });
    if (!a || a.error) explainEvent(r.token, { kind: 'error', reason: a?.error || 'runtime' });
  }

  function explainEvent(token, ev) {
    const x = explainUi.get(token);
    if (!x || !x.ui.card.isConnected) return;
    const ms = Math.round(performance.now() - x.t0);
    if (ev.kind === 'status' && !x.ui.card.dataset.tFirst) { x.text.textContent = ev.text; x.ui.card.dataset.waking = '1'; }
    if (ev.kind === 'verdict' && ev.serverVerdict) {
      x.verdict.textContent = `Máy chủ (mô hình đầy đủ): ${ev.serverVerdict === 'FAKE' ? 'GIẢ' : ev.serverVerdict === 'REAL' ? 'THẬT' : 'KHÔNG CHẮC'}`;
    }
    if (ev.kind === 'partial' || ev.kind === 'done') {
      if (!x.ui.card.dataset.tFirst) x.ui.card.dataset.tFirst = String(ms);
      x.text.textContent = ev.text;
      x.ui.card.dataset.explain = ev.kind === 'done' ? 'done' : 'streaming';
      if (ev.kind === 'done') {
        x.ui.card.dataset.tDone = String(ms);
        x.note.textContent = (ev.consistent === false ? 'Lời giải thích không nhất quán với kết luận. ' : '')
          + 'Lời giải thích do mô hình sinh ra (tiếng Anh), có thể không chính xác.';
        explainUi.delete(token);
      }
    }
    if (ev.kind === 'error') {
      x.text.textContent = 'Không tải được lời giải thích';
      x.note.textContent = `${ev.text ? ev.text + ' ' : ''}Nhãn ở trên vẫn là kết quả tính trên máy của bạn.`;
      x.ui.card.dataset.errReason = ev.reason || '';
      x.ui.card.dataset.explain = 'error';
      explainUi.delete(token);
    }
  }

  // Bản đồ nhiệt CAM của học trò trên ô mặt đã căn (cùng một lần chạy mô hình ⇒ gần như không tốn thêm thời gian).
  function showHeatmap(ui, r, t0) {
    const wrap = el$('div', 'sv-heat');
    const S = 160, cv = el$('canvas', 'sv-heatmap'); cv.width = cv.height = S;
    const ctx = cv.getContext('2d');
    const img = new Image();
    img.onload = () => {
      ctx.drawImage(img, 0, 0, S, S);
      if (r.cam) {
        const { data, w, h } = r.cam;
        let lo = Infinity, hi = -Infinity;
        for (const v of data) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
        const small = new OffscreenCanvas(w, h), sx = small.getContext('2d'), id = sx.createImageData(w, h);
        for (let i = 0; i < data.length; i++) {
          const t = hi > lo ? (data[i] - lo) / (hi - lo) : 0;          // 0 = xanh, 1 = đỏ
          id.data[4 * i] = Math.round(255 * Math.min(1, 2 * t)); id.data[4 * i + 1] = Math.round(255 * (1 - Math.abs(2 * t - 1)));
          id.data[4 * i + 2] = Math.round(255 * Math.min(1, 2 * (1 - t))); id.data[4 * i + 3] = Math.round(70 + 110 * t);
        }
        sx.putImageData(id, 0, 0);
        ctx.imageSmoothingEnabled = true; ctx.drawImage(small, 0, 0, S, S);
      }
      ui.card.dataset.tHeat = String(Math.round(performance.now() - t0));
    };
    img.src = r.cropUrl;
    const cap = el$('div', 'sv-muted', 'Vùng mô hình chú ý (đỏ: nghiêng về giả), không phải bằng chứng.');
    const link = el$('a', 'sv-enable', 'Bật lời giải thích'); link.href = '#';
    link.onclick = async (e) => { e.preventDefault(); await chrome.storage.sync.set({ explainConsent: true }); startExplain(ui, r, performance.now()); };
    wrap.append(cv, cap, link);
    ui.body.replaceChildren(wrap);
    ui.card.dataset.explain = 'heatmap';
  }

  chrome.runtime.onMessage.addListener((msg, _s, reply) => {
    if (msg?.type === 'sv-explain-event') { explainEvent(msg.token, msg.ev); return false; }
    if (msg?.type === 'sv-menu-check') {             // menu chuột phải "SafeVision: kiểm tra ảnh này"
      const el = menuTarget(msg.srcUrl);
      if (!el) { reply({ none: true }); return false; }
      runCheck(el, 'menu');
      reply({ ok: true });
      return false;
    }
    if (msg?.type === 'sv-cmd-check') {               // Alt+S
      const el = (hovered && hovered.isConnected) ? hovered
        : [...document.querySelectorAll('img:hover, video:hover')].pop();
      if (!el || !bigEnough(el)) { reply({ none: true }); return false; }
      runCheck(el, 'key');
      reply({ ok: true });
      return false;
    }
    return false;
  });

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
      for (const [el, card] of cards) {
        if (!el.isConnected) { card.remove(); cards.delete(el); continue; }
        const r = el.getBoundingClientRect(), W = 300;
        const left = r.right + 8 + W <= innerWidth ? r.right + 8 : Math.max(4, r.left - 8 - W >= 0 ? r.left - 8 - W : r.left + 4);
        card.style.left = `${left}px`;
        card.style.top = `${Math.min(Math.max(4, r.top), Math.max(4, innerHeight - 120))}px`;
      }
      if (shieldFor) showShield(shieldFor);
    });
  }
  addEventListener('scroll', place, { capture: true, passive: true });
  addEventListener('resize', place, { passive: true });

  const timers = new WeakMap();
  function onIntersect(entries) {
    for (const e of entries) {
      const el = e.target;
      clearTimeout(timers.get(el));
      if (!e.isIntersecting) continue;          // ngoài màn hình ⇒ không quét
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
  }

  function stop() {
    enabled = false;
    io?.disconnect(); mo?.disconnect();
    for (const el of [...alerts.keys()]) unmark(el);
  }

  async function refresh() {
    const { sites } = await chrome.storage.sync.get({ sites: null });
    const on = !!sites && Object.entries(sites).some(([s, v]) => v && matches(s));
    on ? start() : stop();
  }

  chrome.storage.onChanged.addListener((ch, area) => { if (area === 'sync' && ch.sites) refresh(); });
  refresh();
})();
