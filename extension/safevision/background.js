// SafeVision — service worker.
// Kiểu 1: menu chuột phải trên ảnh → cửa sổ kết quả (gửi ảnh lên máy chủ khi người dùng chọn).
// Kiểu 3: trên các trang người dùng bật, content script gửi ảnh/khung video có mặt cho trang ẩn (offscreen) chấm tầng 1
// TRÊN MÁY. Tự quét KHÔNG BAO GIỜ gửi ảnh lên máy chủ.
// 0.4.0: nút 🛡 khi trỏ chuột vào ảnh / phím Alt+S ⇒ thẻ kết quả ngay cạnh ảnh; chỉ khi người dùng đã đồng ý, cú bấm đó
// mới gửi Ô MẶT ĐÃ CẮT lên máy chủ để stream lời giải thích (sv-explain); chưa đồng ý ⇒ bản đồ nhiệt trên máy.
import { DEFAULT_SITES, CDN, TIER1, pagePatterns, enabledSites, RateLimiter } from './sites.js';
import { DEFAULT_API } from './defaults.js';

const MENU_ID = 'safevision-check-image';
const CS_ID = 'sv-tier1';
const limiter = new RateLimiter(TIER1.maxPerMinute);

async function openResult(srcUrl, pageUrl) {
  const id = crypto.randomUUID();
  await chrome.storage.session.set({ [id]: { srcUrl, pageUrl: pageUrl || '' } });
  await chrome.windows.create({ url: chrome.runtime.getURL(`result.html?id=${id}`), type: 'popup', width: 420, height: 640 });
}

async function getSites() {
  const { sites } = await chrome.storage.sync.get({ sites: null });
  return sites || Object.fromEntries(DEFAULT_SITES.map(s => [s, true]));
}

const csSpec = (matches) => ({ id: CS_ID, matches, js: ['content.js'], css: ['content.css'],
  runAt: 'document_idle', allFrames: false, persistAcrossSessions: true });

// Đặt đăng ký về đúng `matches` (rỗng ⇒ bỏ đăng ký). Đã có ⇒ updateContentScripts; chưa có ⇒ register;
// register vẫn báo trùng ID (đăng ký cũ còn sót, vd. sau khi tải lại extension) ⇒ bỏ đăng ký rồi đăng ký lại.
async function applyContentScripts(matches) {
  const reg = await chrome.scripting.getRegisteredContentScripts({ ids: [CS_ID] });
  if (!matches.length) {
    if (reg.length) await chrome.scripting.unregisterContentScripts({ ids: [CS_ID] });
    return;
  }
  if (reg.length) return chrome.scripting.updateContentScripts([csSpec(matches)]);
  try {
    await chrome.scripting.registerContentScripts([csSpec(matches)]);
  } catch (e) {
    if (!/duplicate/i.test(String(e?.message || e))) throw e;
    await chrome.scripting.unregisterContentScripts({ ids: [CS_ID] }).catch(() => {});
    await chrome.scripting.registerContentScripts([csSpec(matches)]);
  }
}

async function computeMatches() {
  const sites = await getSites();
  const matches = [];
  for (const s of enabledSites(sites)) {
    const pats = pagePatterns(s);
    if (await chrome.permissions.contains({ origins: pats })) matches.push(...pats);
  }
  return matches;
}

// 0.3.1: onInstalled / onStartup / storage.onChanged / permissions.onAdded|onRemoved có thể gọi gần như cùng lúc
// (bật một trang = cấp quyền + ghi danh sách; cài lần đầu = ghi danh sách mặc định trong onInstalled). Trước đây hai lần
// chạy song song cùng thấy "chưa đăng ký" rồi cùng register ⇒ "Duplicate script ID 'sv-tier1'". Nay các lần đồng bộ
// chạy NỐI TIẾP (mỗi lần đọc trạng thái mới nhất) và không bao giờ để lọt lỗi ra ngoài (không còn "Uncaught (in promise)").
let syncChain = Promise.resolve();
export function syncContentScripts() {
  const run = syncChain.then(async () => {
    const matches = await computeMatches();
    await applyContentScripts(matches);
    return matches;
  }).catch((e) => {
    console.warn('SafeVision: đồng bộ content script lỗi:', e?.message || e);
    return null;
  });
  syncChain = run;
  return run;
}

function createMenu() {
  // Tải lại / cập nhật extension: xoá mục cũ trước để không lỗi trùng ID menu.
  chrome.contextMenus.removeAll(() => {
    void chrome.runtime.lastError;
    chrome.contextMenus.create({ id: MENU_ID, title: 'SafeVision: kiểm tra ảnh này', contexts: ['image'] },
      () => void chrome.runtime.lastError);
  });
}

chrome.runtime.onInstalled.addListener(() => {
  createMenu();
  (async () => {
    const { sites } = await chrome.storage.sync.get({ sites: null });
    if (!sites) await chrome.storage.sync.set({ sites: Object.fromEntries(DEFAULT_SITES.map(s => [s, true])) });
  })().catch(e => console.warn('SafeVision: onInstalled:', e?.message || e)).finally(() => syncContentScripts());
});
chrome.runtime.onStartup.addListener(() => { syncContentScripts(); });
chrome.storage.onChanged.addListener((ch, area) => { if (area === 'sync' && ch.sites) syncContentScripts(); });
chrome.permissions.onAdded.addListener(() => { syncContentScripts(); });
chrome.permissions.onRemoved.addListener(() => { syncContentScripts(); });

// 0.4.0: menu chuột phải = cùng luồng với 🛡 — thẻ kết quả ngay cạnh ảnh, ảnh lấy từ chính trang (không tải lại URL).
// Trang chưa có content script ⇒ activeTab (do người dùng bấm menu) cho phép chèn vào đúng khung. Không làm được ⇒ cửa sổ cũ.
export async function onMenuClick(info, tab) {
  if (info.menuItemId !== MENU_ID || !info.srcUrl) return { skipped: true };
  const frameId = info.frameId ?? 0;
  const ask = () => chrome.tabs.sendMessage(tab.id, { type: 'sv-menu-check', srcUrl: info.srcUrl }, { frameId });
  let r = null;
  if (tab?.id >= 0) {
    try { r = await ask(); } catch {
      try {
        await chrome.scripting.insertCSS({ target: { tabId: tab.id, frameIds: [frameId] }, files: ['content.css'] });
        await chrome.scripting.executeScript({ target: { tabId: tab.id, frameIds: [frameId] }, files: ['content.js'] });
        r = await ask();
      } catch { r = null; }
    }
  }
  if (r?.ok) return { inPage: true };
  await openResult(info.srcUrl, info.pageUrl);
  return { window: true };
}
chrome.contextMenus.onClicked.addListener((info, tab) => { onMenuClick(info, tab).catch(() => openResult(info.srcUrl, info.pageUrl)); });
globalThis.svOnMenuClick = onMenuClick;   // test e2e

async function apiBase() {
  const { apiBase: b } = await chrome.storage.sync.get({ apiBase: DEFAULT_API });
  return b;
}

let creating = null;
async function ensureOffscreen() {
  if (await chrome.offscreen.hasDocument()) return;
  creating ||= chrome.offscreen.createDocument({ url: 'offscreen.html', reasons: ['WORKERS'],
    justification: 'Chạy mô hình phát hiện mặt và mô hình tầng 1 (onnxruntime-web, WebAssembly) ngay trên máy.' })
    .finally(() => { creating = null; });
  await creating;
}

// 0.4.0: nạp sẵn mô hình (YuNet + học trò) và phiên ONNX ngay khi service worker khởi động (mỗi lần thức dậy chỉ là
// kiểm tra nhanh: trang ẩn giữ phiên suốt đời).
async function warmup() {
  await ensureOffscreen();
  return chrome.runtime.sendMessage({ target: 'offscreen', type: 'warmup', apiBase: await apiBase() });
}
warmup().catch(() => {});
globalThis.svWarmup = warmup;   // test e2e

async function explainAllowed() {
  const { explainConsent } = await chrome.storage.sync.get({ explainConsent: null });
  return explainConsent === true;
}

// Alt+S (chrome.commands): kiểm tra ảnh đang trỏ chuột. Trang chưa có content script (trang chưa bật) ⇒ activeTab cho phép
// chèn content.js một lần vào tab này.
export async function onCheckCommand(tab) {
  if (!tab?.id) return { error: 'tab' };
  const ask = () => chrome.tabs.sendMessage(tab.id, { type: 'sv-cmd-check' });
  try { return await ask(); } catch { /* chưa có content script */ }
  try {
    await chrome.scripting.insertCSS({ target: { tabId: tab.id }, files: ['content.css'] });
    await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ['content.js'] });
    return await ask();
  } catch (e) {
    return { error: String(e?.message || e) };
  }
}
chrome.commands.onCommand.addListener((cmd, tab) => { if (cmd === 'check-hovered') onCheckCommand(tab).catch(() => {}); });
globalThis.svOnCheckCommand = onCheckCommand;   // test e2e: gọi đúng handler (phím tắt thật không bắn trong headless)

chrome.runtime.onMessage.addListener((msg, sender, reply) => {
  if (msg?.type === 'sv-analyze') {
    (async () => {
      if (!msg.user && !limiter.allow()) return reply({ skipped: 'rate' });   // cú bấm của người dùng không bị giới hạn
      await ensureOffscreen();
      reply(await chrome.runtime.sendMessage({ target: 'offscreen', type: 'analyze', item: msg.item, detail: !!msg.detail, apiBase: await apiBase() }));
    })().catch(e => reply({ error: String(e?.message || e) }));
    return true;
  }
  if (msg?.type === 'sv-capture-tab') {        // cú bấm của người dùng: chụp vùng ảnh đang hiện (cần activeTab: menu / Alt+S)
    (async () => {
      const shot = await chrome.tabs.captureVisibleTab(sender.tab.windowId, { format: 'png' });
      const k = msg.dpr || 1, c = msg.rect;
      await ensureOffscreen();
      reply(await chrome.runtime.sendMessage({ target: 'offscreen', type: 'analyze', detail: !!msg.detail, apiBase: await apiBase(),
        item: { kind: 'image', url: shot, nocache: true, crop: { x: c.x * k, y: c.y * k, w: c.w * k, h: c.h * k } } }));
    })().catch(e => reply({ error: 'capture', detail: String(e?.message || e) }));
    return true;
  }
  if (msg?.type === 'sv-crop-png') {          // cửa sổ kết quả (trang extension) xin ô mặt PNG để gửi đi giải thích
    (async () => { await ensureOffscreen(); reply(await chrome.runtime.sendMessage({ target: 'offscreen', type: 'crop-png', token: msg.token })); })()
      .catch(e => reply({ error: String(e?.message || e) }));
    return true;
  }
  if (msg?.type === 'sv-model-progress') {   // từ trang ẩn: lưu cho popup
    chrome.storage.local.set({ modelStatus: { ...msg, type: undefined, at: Date.now() } });
    return false;
  }
  if (msg?.type === 'sv-warmup') {           // popup/khi bật trang: tải mô hình trước
    warmup().then(reply, e => reply({ error: String(e?.message || e) }));
    return true;
  }
  if (msg?.type === 'sv-explain') {           // CHỈ từ cú bấm 🛡 / Alt+S, và chỉ khi người dùng đã đồng ý
    (async () => {
      if (!sender.tab?.id) return reply({ error: 'tab' });
      if (!(await explainAllowed())) return reply({ error: 'consent' });
      await ensureOffscreen();
      const { mock } = await chrome.storage.sync.get({ mock: false });
      chrome.runtime.sendMessage({ target: 'offscreen', type: 'explain', token: msg.token, apiBase: await apiBase(), mock: !!mock,
        tabId: sender.tab.id, frameId: sender.frameId ?? 0 }).catch(() => {});
      reply({ ok: true });
    })().catch(e => reply({ error: String(e?.message || e) }));
    return true;
  }
  if (msg?.type === 'sv-explain-event') {     // từ trang ẩn ⇒ chuyển tới đúng khung của tab đã bấm
    chrome.tabs.sendMessage(msg.tabId, { type: 'sv-explain-event', token: msg.token, ev: msg.ev }, { frameId: msg.frameId }).catch(() => {});
    return false;
  }
  if (msg?.type === 'sv-open-options') { chrome.runtime.openOptionsPage(); return false; }
  if (msg?.type === 'sv-why') {
    openResult(msg.srcUrl, msg.pageUrl || sender.tab?.url).then(() => reply({ ok: true }));
    return true;
  }
  return false;
});

export { CDN };
