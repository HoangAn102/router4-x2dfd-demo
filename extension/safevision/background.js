// SafeVision — service worker: menu chuột phải trên ảnh → mở cửa sổ kết quả.
const MENU_ID = 'safevision-check-image';

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: MENU_ID, title: 'SafeVision: kiểm tra ảnh này', contexts: ['image'] });
});

chrome.contextMenus.onClicked.addListener(async (info) => {
  if (info.menuItemId !== MENU_ID || !info.srcUrl) return;
  const id = crypto.randomUUID();
  await chrome.storage.session.set({ [id]: { srcUrl: info.srcUrl, pageUrl: info.pageUrl || '' } });
  await chrome.windows.create({ url: chrome.runtime.getURL(`result.html?id=${id}`), type: 'popup', width: 420, height: 640 });
});
