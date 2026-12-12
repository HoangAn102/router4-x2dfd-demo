import { DEFAULT_API } from './api.js';
const $ = id => document.getElementById(id);
const s = await chrome.storage.sync.get({ apiBase: DEFAULT_API, mock: false });
$('apiBase').value = s.apiBase;
$('mock').checked = s.mock;
$('save').onclick = async () => {
  const apiBase = $('apiBase').value.trim().replace(/\/+$/, '') || DEFAULT_API;
  if (!/^https:\/\//.test(apiBase) && !/^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?/.test(apiBase)) {
    $('saved').textContent = 'Địa chỉ phải là https:// (hoặc http://localhost).';
    return;
  }
  await chrome.storage.sync.set({ apiBase, mock: $('mock').checked });
  $('saved').textContent = 'Đã lưu.';
};
