// SafeVision tầng 1 trên máy (Kiểu 3; 0.4.0: + bản đồ CAM của học trò): YuNet → căn mặt DeepfakeBench (5 điểm, scale 1,3, 256×256) → bộ phân loại (0.3.0: học trò C3 224; trước: blending)
// SwinV2-B (onnxruntime-web, wasm) → isotonic V3 = B. Cảnh báo CHỈ khi B ≥ t_B (FPR_DEV 5%).
// Cùng logic với tools/v6/tier1_device_ref.py (tham chiếu Python, đã đo trên DEV).
// Không gửi gì ra mạng: mô hình và cấu hình nằm trong gói extension.

export const DST = [[30.2946, 51.6963], [65.5318, 51.5014], [48.0252, 71.7366], [33.5493, 92.3655], [62.7299, 92.2041]];
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

export function dstPoints(out = 256, scale = 1.3) {
  const m = out * (scale - 1) / 2;
  return DST.map(([x, y]) => [((x + 8) * out / 112 + m) * out / (out + 2 * m), (y * out / 112 + m) * out / (out + 2 * m)]);
}

// Umeyama (như skimage SimilarityTransform.estimate) cho 2D; trả [a, b, c, d, e, f] với x' = a x + c y + e, y' = b x + d y + f
// (thứ tự tham số của CanvasRenderingContext2D.setTransform).
export function umeyama(src, dst) {
  const n = src.length;
  const ms = [0, 0], md = [0, 0];
  for (let i = 0; i < n; i++) { ms[0] += src[i][0] / n; ms[1] += src[i][1] / n; md[0] += dst[i][0] / n; md[1] += dst[i][1] / n; }
  let a00 = 0, a01 = 0, a10 = 0, a11 = 0, varS = 0;
  for (let i = 0; i < n; i++) {
    const sx = src[i][0] - ms[0], sy = src[i][1] - ms[1], dx = dst[i][0] - md[0], dy = dst[i][1] - md[1];
    a00 += dx * sx / n; a01 += dx * sy / n; a10 += dy * sx / n; a11 += dy * sy / n; varS += (sx * sx + sy * sy) / n;
  }
  // SVD 2×2 của A = [[a00, a01], [a10, a11]]: R = U diag(1, sign det) Vᵀ, c = (σ1 + sign·σ2) / var
  const det = a00 * a11 - a01 * a10;
  const E = (a00 + a11) / 2, F = (a00 - a11) / 2, G = (a10 + a01) / 2, H = (a10 - a01) / 2;
  const Q = Math.hypot(E, H), Rr = Math.hypot(F, G);
  const s1 = Q + Rr, s2 = Q - Rr;                 // σ1 ≥ |σ2|; dấu của s2 = dấu det
  const a1 = Math.atan2(G, F), a2 = Math.atan2(H, E);
  const theta = (a2 - a1) / 2, phi = (a2 + a1) / 2;  // A = Rot(phi) diag(s1, s2) Rot(theta)
  // Umeyama với det<0: R = Rot(phi) diag(1,-1) Rot(theta) (phản xạ); tổng σ có dấu = s1 + s2·sign... ta dùng dạng chuẩn:
  const sgn = det < 0 ? -1 : 1;
  const d2 = Math.sign(s2) || 1;                   // diag(s1, s2) = diag(s1, |s2|)·diag(1, d2)
  const D = sgn * d2;                              // R = Rot(phi) diag(1, d2) diag(1, sgn) Rot(theta)
  const cp = Math.cos(phi), sp = Math.sin(phi), ct = Math.cos(theta), st = Math.sin(theta);
  // Rot(phi) diag(1, D) Rot(theta)
  const r00 = cp * ct - D * sp * st, r01 = -cp * st - D * sp * ct, r10 = sp * ct + D * cp * st, r11 = -sp * st + D * cp * ct;
  const c = (s1 + sgn * Math.abs(s2)) / varS;
  const e = md[0] - c * (r00 * ms[0] + r01 * ms[1]), f = md[1] - c * (r10 * ms[0] + r11 * ms[1]);
  return [c * r00, c * r10, c * r01, c * r11, e, f];
}

// Giải mã đầu ra YuNet 2023mar (như cv::FaceDetectorYN::postProcess) + NMS; toạ độ trong ảnh 640×640.
export function decodeYunet(out, { scoreThr = 0.9, nmsThr = 0.3, size = 640 } = {}) {
  const faces = [];
  for (const s of [8, 16, 32]) {
    const cols = size / s, rows = size / s;
    const cls = out[`cls_${s}`].data, obj = out[`obj_${s}`].data, bb = out[`bbox_${s}`].data, kp = out[`kps_${s}`].data;
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const i = r * cols + c;
      const score = Math.sqrt(Math.min(Math.max(cls[i], 0), 1) * Math.min(Math.max(obj[i], 0), 1));
      if (score < scoreThr) continue;
      const cx = (c + bb[4 * i]) * s, cy = (r + bb[4 * i + 1]) * s, w = Math.exp(bb[4 * i + 2]) * s, h = Math.exp(bb[4 * i + 3]) * s;
      const kps = [];
      for (let n = 0; n < 5; n++) kps.push([(kp[10 * i + 2 * n] + c) * s, (kp[10 * i + 2 * n + 1] + r) * s]);
      faces.push({ score, box: [cx - w / 2, cy - h / 2, w, h], kps });
    }
  }
  faces.sort((p, q) => q.score - p.score);
  const keep = [];
  const iou = (p, q) => {   // như cv::dnn::NMSBoxes trên Rect2i
    const [ax, ay, aw, ah] = p.box.map(Math.trunc), [bx, by, bw, bh] = q.box.map(Math.trunc);
    const ix = Math.max(0, Math.min(ax + aw, bx + bw) - Math.max(ax, bx)), iy = Math.max(0, Math.min(ay + ah, by + bh) - Math.max(ay, by));
    const inter = ix * iy;
    return inter / (aw * ah + bw * bh - inter);
  };
  for (const f of faces) if (keep.every(k => iou(k, f) <= nmsThr)) keep.push(f);
  return keep;
}

export function calibrate(p, cal) {   // np.interp (isotonic, out_of_bounds = clip); no calibrator ⇒ identity (C3 student)
  if (!cal) return p;
  const x = cal.x, y = cal.y;
  if (p <= x[0]) return y[0];
  if (p >= x[x.length - 1]) return y[y.length - 1];
  let lo = 0, hi = x.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (x[m] <= p) lo = m; else hi = m; }
  return y[lo] + (y[hi] - y[lo]) * (p - x[lo]) / (x[hi] - x[lo]);
}

const now = () => performance.now();
const canvas = (w, h) => (typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(w, h)
  : Object.assign(document.createElement('canvas'), { width: w, height: h }));

export function label3Of(B, tLow, tHigh) {
  if (B >= tHigh) return 'fake';
  if (tLow !== null && tLow !== undefined && B < tLow) return 'real';
  return tLow === null || tLow === undefined ? 'real' : 'uncertain';  // không có t_low ⇒ hai nhãn như 0.2.0
}

export class Tier1 {
  constructor(ort, base, cfg) { this.ort = ort; this.base = base; this.cfg = cfg; }

  // opts.loadModel(spec) → Uint8Array: models listed in cfg.models are downloaded (0.3.0), others read from the package.
  static async create(ort, base, opts = {}) {
    const cfg = opts.config || await (await fetch(`${base}/config.json`)).json();
    const t = new Tier1(ort, base, cfg);
    const so = { executionProviders: opts.executionProviders || ['wasm'], graphOptimizationLevel: 'all' };
    const src = async (key) => (cfg.models?.[key] && opts.loadModel ? opts.loadModel(cfg.models[key]) : `${base}/${cfg[key]}`);
    const t0 = now();
    t.det = await ort.InferenceSession.create(await src('yunet'), so);
    t.blend = await ort.InferenceSession.create(await src('blending'), so);
    t.loadMs = now() - t0;
    t.threshold = opts.threshold ?? cfg.threshold_B;
    return t;
  }

  // Letterbox 640 (cạnh dài = 640, đệm đen phải/dưới) → tensor BGR 0..255 (blobFromImage không chuẩn hoá).
  async detect(src, w, h) {
    const s = 640 / Math.max(w, h), nw = Math.max(1, Math.round(w * s)), nh = Math.max(1, Math.round(h * s));
    const cv = canvas(640, 640), x = cv.getContext('2d', { willReadFrequently: true });
    x.fillStyle = '#000'; x.fillRect(0, 0, 640, 640);
    x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'medium';
    x.drawImage(src, 0, 0, nw, nh);
    const d = x.getImageData(0, 0, 640, 640).data, N = 640 * 640, t = new Float32Array(3 * N);
    for (let i = 0; i < N; i++) { t[i] = d[4 * i + 2]; t[N + i] = d[4 * i + 1]; t[2 * N + i] = d[4 * i]; }
    const out = await this.det.run({ input: new this.ort.Tensor('float32', t, [1, 3, 640, 640]) });
    const faces = decodeYunet(out);
    if (!faces.length) return null;
    const f = faces.reduce((p, q) => (q.box[2] * q.box[3] > p.box[2] * p.box[3] ? q : p));
    return { score: f.score, box: f.box.map(v => v / s), kps: f.kps.map(([u, v]) => [u / s, v / s]), nFaces: faces.length };
  }

  alignCrop(src, kps) {
    const M = umeyama(kps, dstPoints());
    const cv = canvas(256, 256), x = cv.getContext('2d', { willReadFrequently: true });
    x.fillStyle = '#000'; x.fillRect(0, 0, 256, 256);
    x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'medium';
    x.setTransform(...M);
    x.drawImage(src, 0, 0);
    x.setTransform(1, 0, 0, 1, 0, 0);
    return cv;
  }

  // Tier-1 classifier: blending (256) or the C3 student (cfg.input_size 224: the 256 crop is resized, like PIL bilinear).
  async blending(cv) {
    const S = this.cfg.input_size || 256;
    if (S !== 256) {
      const r = canvas(S, S), rx = r.getContext('2d', { willReadFrequently: true });
      rx.imageSmoothingEnabled = true; rx.imageSmoothingQuality = 'medium';
      rx.drawImage(cv, 0, 0, S, S); cv = r;
    }
    const d = cv.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, S, S).data, N = S * S;
    const t = new Float32Array(3 * N);
    for (let i = 0; i < N; i++) for (let c = 0; c < 3; c++) t[c * N + i] = (d[4 * i + c] / 255 - MEAN[c]) / STD[c];
    const out = await this.blend.run({ input: new this.ort.Tensor('float32', t, [1, 3, S, S]) });
    const lg = out.logits.data;
    // 0.4.0: student_cam.onnx also returns 'cam' [1,1,7,7] (same weights; mean(cam) + bias = logit) ⇒ heatmap at no extra cost.
    this.lastCam = out.cam ? { data: Float32Array.from(out.cam.data), h: out.cam.dims[2], w: out.cam.dims[3] } : null;
    const m = Math.max(lg[0], lg[1]);
    return Math.exp(lg[1] - m) / (Math.exp(lg[0] - m) + Math.exp(lg[1] - m));
  }

  // src: ImageBitmap / HTMLImageElement / HTMLVideoElement / canvas. Trả kết quả + thời gian từng bước (ms).
  // opts.detail (0.4.0, user click): also return the aligned 256 crop canvas and the CAM of the student.
  async analyze(src, w, h, opts = {}) {
    const t0 = now();
    const f = await this.detect(src, w, h);
    const t1 = now();
    if (!f) return { face: false, alert: false, ms: { detect: t1 - t0 } };
    const cv = this.alignCrop(src, f.kps);
    const t2 = now();
    const raw = await this.blending(cv);
    const B = calibrate(raw, this.cfg.calibrator);
    const t3 = now();
    const r = { face: true, raw, B, alert: B >= this.threshold, label3: this.label3(B), det: f, ms: { detect: t1 - t0, crop: t2 - t1, blending: t3 - t2, total: t3 - t0 } };
    if (opts.detail) { r.crop = cv; r.cam = this.lastCam; }
    return r;
  }

  // Video: lấy mẫu k khung (đã có mặt), gộp = trung bình B (như mức video của việc 0); cảnh báo khi trung bình ≥ t.
  static aggregate(results, threshold, tLow = null) {
    const fs = results.filter(r => r.face);
    if (!fs.length) return { face: false, alert: false, n: 0 };
    const B = fs.reduce((s, r) => s + r.B, 0) / fs.length;
    return { face: true, B, alert: B >= threshold, label3: label3Of(B, tLow, threshold), n: fs.length };
  }

  // 0.3.0 (C3ii): ba nhãn trên máy; ngưỡng chọn trên DEV-máy (config t_low, t_high = threshold).
  label3(B) { return label3Of(B, this.cfg.t_low ?? null, this.threshold); }
}
