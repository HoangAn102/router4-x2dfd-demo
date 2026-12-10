import { DEFAULT_API, analyzeImage, waitExplanation, present, explanationNote } from './api.js';
import { mockFetch } from './mock.js';

const $ = id => document.getElementById(id);
const show = (id, on = true) => { $(id).hidden = !on; };

async function settings() {
  const s = await chrome.storage.sync.get({ apiBase: DEFAULT_API, mock: false });
  return s;
}

async function loadImage(srcUrl) {
  const r = await fetch(srcUrl);
  if (!r.ok) throw Object.assign(new Error(`Không tải được ảnh (HTTP ${r.status}).`), { code: 'FETCH' });
  return r.blob();
}

async function main() {
  const id = new URLSearchParams(location.search).get('id');
  const item = id && (await chrome.storage.session.get(id))[id];
  if (!item) { $('status').textContent = 'Không có ảnh để kiểm tra.'; return; }
  const s = await settings();
  const fetchImpl = s.mock ? mockFetch() : fetch.bind(window);
  $('mode').textContent = s.mock ? '(chế độ thử — không gửi ảnh)' : '';
  $('thumb').src = item.srcUrl;

  let blob;
  try {
    blob = await loadImage(item.srcUrl);
  } catch (e) {
    const origin = new URL(item.srcUrl).origin + '/*';
    if (!item.srcUrl.startsWith('data:') && !(await chrome.permissions.contains({ origins: [origin] }))) {
      $('status').textContent = 'Chưa có quyền tải ảnh.';
      show('perm');
      $('grant').onclick = async () => {
        if (await chrome.permissions.request({ origins: [origin] })) location.reload();
      };
      return;
    }
    $('status').textContent = e.message || 'Không tải được ảnh.';
    return;
  }

  $('status').textContent = 'Đang phân tích… (thường 1–15 giây)';
  let resp;
  try {
    resp = await analyzeImage(blob, { apiBase: s.apiBase, fetchImpl, filename: 'image' + extOf(blob.type) });
  } catch (e) {
    $('status').textContent = e.message;
    return;
  }
  const v = present(resp);
  show('status', false);
  show('result');
  $('verdict').textContent = v.verdict;
  $('verdict').className = `verdict ${v.tone}`;
  $('scoreLabel').textContent = v.scoreLabel + ':';
  $('score').textContent = v.score;
  $('notes').replaceChildren(...v.notes.map(t => Object.assign(document.createElement('li'), { textContent: t })));

  // Lời giải thích: có sẵn (chế độ thường) hoặc chờ nền (EXPLANATION_ASYNC). Kết luận luôn hiện trước.
  let explained = v.explanationPending
    ? waitExplanation(resp.request_id, { apiBase: s.apiBase, fetchImpl })
    : Promise.resolve({ status: v.explanation ? 'ready' : 'none', explanation: v.explanation, explanation_consistent: v.explanationConsistent });
  $('why').onclick = async () => {
    const open = $('explain').hidden;
    show('explain', open);
    $('why').setAttribute('aria-expanded', String(open));
    if (!open) return;
    $('explainText').textContent = 'Đang tạo lời giải thích…';
    const e = await explained;
    if (e.status === 'ready' && e.explanation) {
      $('explainText').textContent = e.explanation;
      $('explainNotes').replaceChildren(...explanationNote(e.explanation_consistent, v.usesImage)
        .map(t => Object.assign(document.createElement('li'), { textContent: t })));
    } else {
      $('explainText').textContent = e.status === 'timeout' ? 'Lời giải thích chưa sẵn sàng, thử lại sau.'
        : 'Không có lời giải thích cho ảnh này.';
      if (e.status === 'timeout') explained = waitExplanation(resp.request_id, { apiBase: s.apiBase, fetchImpl });
    }
  };
}

function extOf(type) {
  return { 'image/png': '.png', 'image/webp': '.webp', 'image/gif': '.gif', 'image/bmp': '.bmp' }[type] || '.jpg';
}

main();
