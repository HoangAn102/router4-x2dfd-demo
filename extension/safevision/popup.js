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
