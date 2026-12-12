"""V6 việc 3 (thăm dò, chỉ DEV): pipeline THAM CHIẾU (Python) của tầng 1 trên máy, đúng logic sẽ viết bằng JS.

  ảnh nguyên khung → letterbox 640×640 (cạnh dài = 640, đệm đen phải/dưới) → YuNet 2023mar (điểm ≥ 0,9, NMS 0,3)
  → mặt lớn nhất → 5 điểm mốc YuNet → align_crop DeepfakeBench (scale 1,3, 256×256; cùng khuôn mẫu với dlib)
  → blending SwinV2-B ONNX fp32 (Resize 256 + ImageNet norm) → softmax[1] → isotonic V3 (calibrator_blending.json) = B.
  Cảnh báo khi B ≥ t_B (FPR_DEV 5%, eval_runs/v6/fpr_op/result.json).

  crop    (env FFPPCrop: cv2 4.13 FaceDetectorYN, skimage)      → crops/*.png, detect.csv
  score   (~/hoangan/.venv-onnx: onnxruntime 1.20.1 CPU)          → scores.csv
  analyse (~/hoangan/.venv-test)                                  → tables.md, result.json

    python tools/v6/tier1_device_ref.py crop|score|analyse --dir ~/hoangan/eval_runs/v6/tier1_dev
"""
import argparse
import csv
import json
import sys
from pathlib import Path

YUNET = "/home/aiotlab/hoangan/models/yunet/face_detection_yunet_2023mar.onnx"
ONNX = Path("/home/aiotlab/hoangan/eval_runs/v6/onnx_tier1")
FPR_OP = Path("/home/aiotlab/hoangan/eval_runs/v6/fpr_op/result.json")
DST = [[30.2946, 51.6963], [65.5318, 51.5014], [48.0252, 71.7366], [33.5493, 92.3655], [62.7299, 92.2041]]


def manifest(d):
    rows = list(csv.DictReader(open(d / "manifest_raw.csv")))
    for r in rows:  # DFF: dùng ảnh gốc raw/*.jpg (frames.csv trỏ tới crop dlib)
        if r["dataset"] == "DFF_val":
            r["path"] = r["crop_ref"].replace("/DeepFakeFace_DFF/crops/", "/DeepFakeFace_DFF/raw/")[:-4] + ".jpg"
    return rows


def dst_points(out=256, scale=1.3):
    import numpy as np
    dst = np.array(DST, dtype=np.float64)
    dst[:, 0] += 8.0
    dst *= out / 112
    m = out * (scale - 1) / 2
    dst += m
    dst *= out / (out + 2 * m)
    return dst


def umeyama(src, dst):
    """Similarity transform src→dst (Umeyama 1991), như skimage SimilarityTransform.estimate; trả ma trận 2×3."""
    import numpy as np
    n = src.shape[0]
    ms, md = src.mean(0), dst.mean(0)
    s0, d0 = src - ms, dst - md
    A = d0.T @ s0 / n
    dsign = np.ones(2)
    if np.linalg.det(A) < 0:
        dsign[1] = -1
    U, S, Vt = np.linalg.svd(A)
    R = U @ np.diag(dsign) @ Vt
    var = (s0 ** 2).sum() / n
    c = (S * dsign).sum() / var
    T = np.zeros((2, 3))
    T[:, :2] = c * R
    T[:, 2] = md - c * R @ ms
    return T


def detect(img, det):
    """Letterbox 640 + YuNet; trả (score, box[4], kps[5,2]) của mặt lớn nhất theo toạ độ ảnh gốc, hoặc None."""
    import cv2
    import numpy as np
    h, w = img.shape[:2]
    s = 640 / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    pad = np.zeros((640, 640, 3), np.uint8)
    pad[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    _, f = det.detect(pad)
    if f is None or len(f) == 0:
        return None
    f = max(f, key=lambda r: r[2] * r[3])
    return float(f[14]), f[:4] / s, f[4:14].reshape(5, 2) / s


def crop(d):
    import cv2
    import numpy as np
    det = cv2.FaceDetectorYN.create(YUNET, "", (640, 640), 0.9, 0.3, 5000)
    dst = dst_points()
    (d / "crops").mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(manifest(d)):
        img = cv2.imread(r["path"])
        res = detect(img, det) if img is not None else None
        row = dict(i=i, dataset=r["dataset"], video=r["video"], label=r["label"], path=r["path"], crop="", face=0)
        if res:
            sc, box, kps = res
            T = umeyama(kps.astype(np.float64), dst)
            c = cv2.warpAffine(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), T, (256, 256))
            q = d / "crops" / f"{i:05d}.png"
            cv2.imwrite(str(q), cv2.cvtColor(c, cv2.COLOR_RGB2BGR))
            row.update(crop=str(q), face=1, det_score=sc, box=json.dumps([round(float(v), 2) for v in box]),
                       kps=json.dumps([round(float(v), 2) for v in kps.ravel()]))
        out.append(row)
    keys = ["i", "dataset", "video", "label", "path", "face", "det_score", "box", "kps", "crop"]
    with open(d / "detect.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    print(len(out), "face", sum(r["face"] for r in out))


def calibrate(p, cal):
    import numpy as np
    return np.interp(p, cal["x"], cal["y"])  # isotonic out_of_bounds=clip ⇔ np.interp


def score(d):
    import numpy as np
    import onnxruntime as ort
    from PIL import Image
    cal = json.loads((ONNX / "calibrator_blending.json").read_text())
    s = ort.InferenceSession(str(ONNX / "blending.onnx"), providers=["CPUExecutionProvider"])
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
    rows = list(csv.DictReader(open(d / "detect.csv")))
    for r in rows:
        if r["face"] == "1":
            x = np.asarray(Image.open(r["crop"]).convert("RGB").resize((256, 256), Image.BILINEAR), np.float32) / 255
            x = ((x - mean) / std).transpose(2, 0, 1)[None]
            lg = s.run(None, {"input": x})[0][0]
            p = float(np.exp(lg - lg.max())[1] / np.exp(lg - lg.max()).sum())
            r["raw"], r["B_dev"] = p, float(calibrate(p, cal))
    with open(d / "scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(list(rows[0]) + ["raw", "B_dev"])))
        w.writeheader()
        w.writerows(rows)
    print("scored", sum(r["face"] == "1" for r in rows))


def analyse(d):
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v5"))
    import step1_analysis as S
    t = json.loads(FPR_OP.read_text())["thresholds"]["frame"]["B"]["fpr5"]
    sc = pd.read_csv(d / "scores.csv")
    man = pd.DataFrame(manifest(d))
    sc["B_server"] = pd.to_numeric(man.B_server, errors="coerce")
    base, _, _ = S.add_methods(S.load())
    base = base.drop_duplicates("image_path").set_index("image_path")
    dff = man.dataset == "DFF_val"
    sc.loc[dff, "B_server"] = man.loc[dff, "crop_ref"].map(base.M1).to_numpy()
    res = dict(threshold_B_fpr5=t, n=len(sc), per={})
    L = ["# Tầng 1 trên máy (tham chiếu Python) so với máy chủ — DEV nguyên khung (THĂM DÒ)", "",
         f"Ngưỡng cảnh báo B ≥ {t!r} (FPR_DEV 5%, việc 0). Máy chủ = dlib DeepfakeBench + blending; máy = YuNet + align_crop + blending.",
         "", "| Tập | n | thấy mặt | |ΔB| trung vị / p95 | cảnh báo trùng | FPR máy / chủ | TPR máy / chủ |", "|---|---|---|---|---|---|---|"]
    for ds in ("FFPP_dev", "DFF_val"):
        g = sc[sc.dataset == ds]
        f = g[g.face == 1]
        dB = (f.B_dev - f.B_server).abs()
        ad, asv = f.B_dev >= t, f.B_server >= t
        y = f.label == 1
        # không thấy mặt ⇒ tầng 1 không cảnh báo (tính như "không báo")
        fpr = lambda col: float(((g[col] >= t) & (g.label == 0)).sum() / (g.label == 0).sum())
        tpr = lambda col: float(((g[col] >= t) & (g.label == 1)).sum() / (g.label == 1).sum())
        g = g.assign(B_dev=g.B_dev.fillna(-1))
        e = dict(n=len(g), face=int(g.face.sum()), dB_median=float(dB.median()), dB_p95=float(dB.quantile(.95)),
                 alert_agree=float((ad == asv).mean()), fpr_dev=fpr("B_dev"), fpr_server=fpr("B_server"),
                 tpr_dev=tpr("B_dev"), tpr_server=tpr("B_server"))
        res["per"][ds] = e
        L.append(f"| {ds} | {e['n']} | {e['face']} | {e['dB_median']:.3f} / {e['dB_p95']:.3f} | {e['alert_agree']*100:.1f}% | "
                 f"{e['fpr_dev']*100:.1f} / {e['fpr_server']*100:.1f} | {e['tpr_dev']*100:.1f} / {e['tpr_server']*100:.1f} |")
    (d / "result.json").write_text(json.dumps(res, indent=1))
    (d / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["crop", "score", "analyse"])
    ap.add_argument("--dir", type=Path, required=True)
    a = ap.parse_args()
    dict(crop=crop, score=score, analyse=analyse)[a.cmd](a.dir)
