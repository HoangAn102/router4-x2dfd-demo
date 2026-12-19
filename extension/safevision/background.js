// SafeVision — service worker.
// Kiểu 1: menu chuột phải trên ảnh → cửa sổ kết quả (gửi ảnh lên máy chủ khi người dùng chọn).
// Kiểu 3: trên các trang người dùng bật, content script gửi ảnh/khung video có mặt cho trang ẩn (offscreen) chấm tầng 1
// TRÊN MÁY; chỉ khi người dùng bấm "Vì sao?" mới mở cửa sổ kết quả (gửi lên máy chủ).
import { DEFAULT_SITES, CDN, TIER1, pagePatterns, enabledSites, RateLimiter } from './sites.js';
import { DEFAULT_API } from './defaults.js';
import { analyzeImage } from './api.js';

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

chrome.contextMenus.onClicked.addListener(async (info) => {
  if (info.menuItemId !== MENU_ID || !info.srcUrl) return;
  await openResult(info.srcUrl, info.pageUrl);
});

async function apiBase() {
  const { apiBase: b } = await chrome.storage.sync.get({ apiBase: DEFAULT_API });
  return b;
}

const serverLimiter = new RateLimiter(10);
async function serverCheck(srcUrl) {
  const { sendUncertain, mock } = await chrome.storage.sync.get({ sendUncertain: false, mock: false });
  if (!sendUncertain) return { skipped: 'off' };          // mặc định tắt: không gửi gì
  if (mock) return { skipped: 'mock' };                    // chế độ thử: không gửi ảnh
  if (!serverLimiter.allow()) return { skipped: 'rate' };
  if (!/^(https?:|data:image\/)/.test(srcUrl || '')) return { error: 'src' };
  const r = await fetch(srcUrl, { credentials: 'omit' });
  if (!r.ok) return { error: 'fetch' };
  const resp = await analyzeImage(await r.blob(), { apiBase: await apiBase() });
  const f = resp?.final || {};
  return { verdict3: f.verdict_3 || f.verdict || null };
}

let creating = null;
async function ensureOffscreen() {
  if (await chrome.offscreen.hasDocument()) return;
  creating ||= chrome.offscreen.createDocument({ url: 'offscreen.html', reasons: ['WORKERS'],
    justification: 'Chạy mô hình phát hiện mặt và mô hình tầng 1 (onnxruntime-web, WebAssembly) ngay trên máy.' })
    .finally(() => { creating = null; });
  await creating;
}

chrome.runtime.onMessage.addListener((msg, sender, reply) => {
  if (msg?.type === 'sv-analyze') {
    (async () => {
      if (!limiter.allow()) return reply({ skipped: 'rate' });
      await ensureOffscreen();
      reply(await chrome.runtime.sendMessage({ target: 'offscreen', type: 'analyze', item: msg.item, apiBase: await apiBase() }));
    })().catch(e => reply({ error: String(e?.message || e) }));
    return true;
  }
  if (msg?.type === 'sv-model-progress') {   // từ trang ẩn: lưu cho popup
    chrome.storage.local.set({ modelStatus: { ...msg, type: undefined, at: Date.now() } });
    return false;
  }
  if (msg?.type === 'sv-warmup') {           // popup/khi bật trang: tải mô hình trước
    (async () => { await ensureOffscreen(); reply(await chrome.runtime.sendMessage({ target: 'offscreen', type: 'warmup', apiBase: await apiBase() })); })()
      .catch(e => reply({ error: String(e?.message || e) }));
    return true;
  }
  if (msg?.type === 'sv-server-check') {      // C3ii: ảnh "không chắc" trên máy ⇒ máy chủ, CHỈ khi người dùng đã bật
    serverCheck(msg.srcUrl).then(reply, e => reply({ error: String(e?.message || e) }));
    return true;
  }
  if (msg?.type === 'sv-why') {
    openResult(msg.srcUrl, msg.pageUrl || sender.tab?.url).then(() => reply({ ok: true }));
    return true;
  }
  return false;
});

export { CDN };
