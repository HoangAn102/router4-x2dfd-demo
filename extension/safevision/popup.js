import { DEFAULT_SITES, CDN, normalizeSite, siteFor, pagePatterns, enabledSites } from './sites.js';
const $ = id => document.getElementById(id);
const { sites: stored } = await chrome.storage.sync.get({ sites: null });
const sites = stored || Object.fromEntries(DEFAULT_SITES.map(s => [s, true]));

function renderList() {
  const on = enabledSites(sites);
  $('list').replaceChildren(...(on.length ? on : ['(chưa bật trang nào)']).map(s => Object.assign(document.createElement('li'), { textContent: s })));
}

const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
let host = null;
try { host = tab?.url && /^https?:/.test(tab.url) ? new URL(tab.url).hostname : null; } catch {}
const site = host && (siteFor(host, sites) || normalizeSite(host));
if (site) {
  $('here').hidden = false;
  $('site').textContent = site;
  $('toggle').checked = !!sites[site];
  $('toggle').onchange = async (e) => {
    const on = e.target.checked;
    if (on) {
      const origins = [...pagePatterns(site), ...(CDN[site] || [])];
      if (!(await chrome.permissions.request({ origins }))) {   // bấm trong popup = thao tác người dùng
        e.target.checked = false;
        $('perm').hidden = false;
        $('perm').textContent = 'Chưa được cấp quyền cho trang này.';
        return;
      }
    }
    sites[site] = on;
    await chrome.storage.sync.set({ sites });
    renderList();
    if (tab?.id) chrome.tabs.reload(tab.id);
  };
} else {
  $('nosite').hidden = false;
}
renderList();

// 0.3.0: trạng thái mô hình trên máy (tải lần đầu từ máy chủ SafeVision, kiểm SHA-256, lưu trong trình duyệt).
function renderModel(st) {
  const el = $('model');
  if (!st) { el.textContent = 'Mô hình trên máy: chưa tải (sẽ tải một lần khi cần).'; return; }
  if (st.state === 'downloading') {
    const mb = (x) => (x / 1048576).toFixed(0);
    el.textContent = `Đang tải mô hình… ${st.pct ?? '?'}%${st.total ? ` (${mb(st.got)}/${mb(st.total)} MB, chỉ lần đầu)` : ''}`;
  } else if (st.state === 'ready') el.textContent = 'Mô hình trên máy: sẵn sàng.';
  else if (st.state === 'error') el.textContent = `Chưa tải được mô hình (${st.message || 'lỗi mạng'}); sẽ thử lại.`;
}
renderModel((await chrome.storage.local.get({ modelStatus: null })).modelStatus);
chrome.storage.onChanged.addListener((ch, area) => { if (area === 'local' && ch.modelStatus) renderModel(ch.modelStatus.newValue); });
if (enabledSites(sites).length) chrome.runtime.sendMessage({ type: 'sv-warmup' }).catch(() => {});

