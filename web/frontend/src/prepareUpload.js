/**
 * V7 A2: shrink large photos in the browser before upload (docs/GATE_V7_SPEED.md).
 *
 * - Longest side > maxSide (default 1600) → resized to maxSide, re-encoded JPEG q=0.92.
 * - EXIF orientation is applied by createImageBitmap({imageOrientation: 'from-image'}),
 *   so the uploaded pixels are upright and carry no orientation tag.
 * - Images within the limit, non-images, or anything the browser cannot decode
 *   are sent unchanged (the server still normalizes them as before).
 */

export const MAX_SIDE = 1600;
export const JPEG_QUALITY = 0.92;

function makeCanvas(w, h) {
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(w, h);
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return c;
}

async function toJpegBlob(canvas, quality) {
  if (canvas.convertToBlob) return canvas.convertToBlob({ type: 'image/jpeg', quality });
  return new Promise((resolve, reject) => canvas.toBlob(
    (b) => (b ? resolve(b) : reject(new Error('toBlob failed'))), 'image/jpeg', quality));
}

export function targetSize(w, h, maxSide = MAX_SIDE) {
  const m = Math.max(w, h);
  if (m <= maxSide) return null;
  const k = maxSide / m;
  return [Math.max(1, Math.round(w * k)), Math.max(1, Math.round(h * k))];
}

export async function prepareUpload(file, {
  maxSide = MAX_SIDE,
  quality = JPEG_QUALITY,
  createBitmap = globalThis.createImageBitmap,
  canvasFactory = makeCanvas,
} = {}) {
  const info = { resized: false, from: null, to: null };
  if (!file || !/^image\//.test(file.type || '') || typeof createBitmap !== 'function') return { file, info };
  let bitmap;
  try {
    bitmap = await createBitmap(file, { imageOrientation: 'from-image' });
  } catch (_) {
    return { file, info };  // e.g. HEIC on browsers that cannot decode it: let the server handle it
  }
  try {
    info.from = [bitmap.width, bitmap.height];
    const size = targetSize(bitmap.width, bitmap.height, maxSide);
    if (!size) return { file, info };
    const canvas = canvasFactory(size[0], size[1]);
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bitmap, 0, 0, size[0], size[1]);
    const blob = await toJpegBlob(canvas, quality);
    const name = (file.name || 'upload').replace(/\.[^.]*$/, '') + '.jpg';
    info.resized = true; info.to = size;
    return { file: new File([blob], name, { type: 'image/jpeg' }), info };
  } catch (_) {
    return { file, info: { resized: false, from: info.from, to: null } };
  } finally {
    bitmap.close?.();
  }
}
