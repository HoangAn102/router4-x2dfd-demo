import { DEFAULT_API } from './api.js';
import { DEFAULT_SITES, CDN, normalizeSite, pagePatterns } from './sites.js';
const $ = id => document.getElementById(id);
const s = await chrome.storage.sync.get({ apiBase: DEFAULT_API, mock: false, sites: null, explainConsent: null });
$('apiBase').value = s.apiBase;
$('mock').checked = s.mock;
$('explainConsent').checked = s.explainConsent === true;
const consentNote = (v) => { $('consentNote').textContent = v === true ? 'Đang bật: bấm 🛡 sẽ gửi ô mặt đã cắt và hiện lời giải thích.'
  : v === false ? 'Đang tắt: bấm 🛡 chỉ hiện nhãn + bản đồ nhiệt trên máy, không gửi ảnh.' : 'Chưa chọn: lần đầu bấm 🛡 SafeVision sẽ hỏi bạn.'; };
consentNote(s.explainConsent);
$('explainConsent').onchange = async () => { const v = $('explainConsent').checked; await chrome.storage.sync.set({ explainConsent: v }); consentNote(v); };
$('save').onclick = async () => {
  const apiBase = $('apiBase').value.trim().replace(/\/+$/, '') || DEFAULT_API;
  if (!/^https:\/\//.test(apiBase) && !/^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?/.test(apiBase)) {
    $('saved').textContent = 'Địa chỉ phải là https:// (hoặc http://localhost).';
    return;
  }
  await chrome.storage.sync.set({ apiBase, mock: $('mock').checked });
  $('saved').textContent = 'Đã lưu.';
};

const sites = s.sites || Object.fromEntries(DEFAULT_SITES.map(x => [x, true]));
async function save() { await chrome.storage.sync.set({ sites }); render(); }
function render() {
  $('sites').replaceChildren(...Object.keys(sites).sort().map(site => {
    const li = document.createElement('li');
    const cb = Object.assign(document.createElement('input'), { type: 'checkbox', checked: !!sites[site] });
    cb.onchange = async () => {
      if (cb.checked && !(await chrome.permissions.request({ origins: [...pagePatterns(site), ...(CDN[site] || [])] }))) {
        cb.checked = false; $('siteMsg').textContent = `Chưa được cấp quyền cho ${site}.`; return;
      }
      sites[site] = cb.checked; await save();
    };
    const del = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Xoá' });
    del.onclick = async () => { delete sites[site]; await save(); };
    const lab = document.createElement('label');
    lab.className = 'row';
    lab.append(cb, document.createTextNode(' ' + site));
    li.append(lab, del);
    return li;
  }));
}
$('add').onclick = async () => {
  const site = normalizeSite($('newSite').value);
  if (!site) { $('siteMsg').textContent = 'Tên miền không hợp lệ.'; return; }
  if (!(await chrome.permissions.request({ origins: pagePatterns(site) }))) { $('siteMsg').textContent = 'Chưa được cấp quyền.'; return; }
  sites[site] = true; $('newSite').value = ''; $('siteMsg').textContent = `Đã bật ${site}.`; await save();
};
render();
