// SafeVision Kiểu 3 — danh sách trang bật, mẫu khớp, giới hạn tần suất (thuần JS, test được bằng node).
export const DEFAULT_SITES = ['messenger.com', 'chat.zalo.me', 'facebook.com'];
// CDN ảnh của các trang mặc định (để trang ẩn tải ảnh bằng quyền host, không cần cookie).
export const CDN = {
  'messenger.com': ['*://*.fbcdn.net/*'],
  'facebook.com': ['*://*.fbcdn.net/*'],
  'chat.zalo.me': ['*://*.zadn.vn/*', '*://*.zdn.vn/*'],
};
export const TIER1 = { minSidePx: 96, videoFrames: 4, videoIntervalMs: 1000, maxPerMinute: 20, visibleMs: 500 };

export function normalizeSite(input) {
  let s = String(input || '').trim().toLowerCase();
  s = s.replace(/^[a-z]+:\/\//, '').replace(/[/?#].*$/, '').replace(/:\d+$/, '').replace(/^www\./, '');
  return /^(?=.{3,253}$)([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$/.test(s) ? s : null;
}

export const hostMatches = (host, site) => {
  const h = String(host || '').toLowerCase();
  return h === site || h.endsWith('.' + site);
};

export const pagePatterns = site => [`*://${site}/*`, `*://*.${site}/*`];

export function siteFor(host, sites) {     // trang (khoá trong sites) khớp host, ưu tiên khoá dài nhất
  return Object.keys(sites).filter(s => hostMatches(host, s)).sort((a, b) => b.length - a.length)[0] || null;
}

export function enabledSites(sites) {
  return Object.entries(sites).filter(([, on]) => on).map(([s]) => s).sort();
}

export class RateLimiter {
  constructor(maxPerMinute, now = () => Date.now()) { this.max = maxPerMinute; this.now = now; this.t = []; }
  allow() {
    const n = this.now();
    this.t = this.t.filter(x => n - x < 60000);
    if (this.t.length >= this.max) return false;
    this.t.push(n);
    return true;
  }
}
