import assert from 'node:assert/strict';
import { prepareUpload, targetSize } from '../src/prepareUpload.js';

assert.equal(targetSize(1600, 900), null);
assert.deepEqual(targetSize(4000, 3000), [1600, 1200]);
assert.deepEqual(targetSize(3000, 4000), [1200, 1600]);
assert.deepEqual(targetSize(5120, 2880, 2048), [2048, 1152]);

const file = (type, name = 'a.png') => new File([new Uint8Array([1, 2, 3])], name, { type });
// small image → unchanged
let bm = async () => ({ width: 800, height: 600, close() {} });
let r = await prepareUpload(file('image/png'), { createBitmap: bm });
assert.equal(r.info.resized, false); assert.equal(r.file.name, 'a.png');
// large image → canvas path, EXIF option passed
let opts = null, drawn = null;
bm = async (_f, o) => { opts = o; return { width: 4000, height: 3000, close() {} }; };
const canvasFactory = (w, h) => ({ w, h, getContext: () => ({ drawImage: (_b, x, y, dw, dh) => { drawn = [dw, dh]; } }),
  convertToBlob: async ({ type, quality }) => new Blob([`${type}|${quality}`]) });
r = await prepareUpload(file('image/jpeg', 'IMG_1.HEIC.jpeg'), { createBitmap: bm, canvasFactory });
assert.equal(opts.imageOrientation, 'from-image');
assert.deepEqual(drawn, [1600, 1200]);
assert.equal(r.info.resized, true); assert.equal(r.file.type, 'image/jpeg'); assert.equal(r.file.name, 'IMG_1.HEIC.jpg');
assert.equal(await r.file.text(), 'image/jpeg|0.92');
// undecodable → unchanged; non-image → unchanged
r = await prepareUpload(file('image/heic', 'x.heic'), { createBitmap: async () => { throw new Error('no'); } });
assert.equal(r.file.name, 'x.heic'); assert.equal(r.info.resized, false);
r = await prepareUpload(file('video/mp4', 'v.mp4'), { createBitmap: bm });
assert.equal(r.file.name, 'v.mp4');
console.log('prepare upload PASS: target size, small unchanged, large resized (EXIF from-image, q0.92), undecodable/non-image unchanged');
