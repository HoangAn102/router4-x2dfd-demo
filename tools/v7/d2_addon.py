"""PREREG_V7_SERVER D2 (addon): device pipeline on degraded DEV-máy full frames.

  crop  --list addon_<kind>.csv --out DIR   (FFPPCrop: YuNet + align, same code as tools/v6/tier1_device_ref.py) → DIR/detect.csv, crops
  score --dir DIR --model ONNX [--input 256|224] --col NAME (.venv-onnx) → DIR/scores_<col>.csv (raw, calibrated if blending)
"""
import argparse, csv, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v6"))
import tier1_device_ref as R  # noqa: E402


def crop(a):
    import cv2
    import numpy as np
    det = cv2.FaceDetectorYN.create(R.YUNET, "", (640, 640), 0.9, 0.3, 5000)
    dst = R.dst_points(); out = Path(a.out); (out / "crops").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in csv.DictReader(open(a.list)):
        img = cv2.imread(r["path"])
        res = R.detect(img, det) if img is not None else None
        row = dict(i=r["i"], dataset=r["dataset"], video=r["video"], label=r["label"], path=r["path"], face=0, crop="")
        if res:
            _, _, kps = res
            c = cv2.warpAffine(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), R.umeyama(kps.astype(np.float64), dst), (256, 256))
            q = out / "crops" / f"{int(r['i']):05d}.png"; cv2.imwrite(str(q), cv2.cvtColor(c, cv2.COLOR_RGB2BGR))
            row.update(face=1, crop=str(q))
        rows.append(row)
    with open(out / "detect.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(a.list, len(rows), sum(r["face"] for r in rows))


def score(a):
    import numpy as np
    import onnxruntime as ort
    from PIL import Image
    cal = json.loads((R.ONNX / "calibrator_blending.json").read_text()) if a.calibrate else None
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    s = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
    rows = [r for r in csv.DictReader(open(Path(a.dir) / "detect.csv")) if r["face"] == "1"]
    for r in rows:
        x = np.asarray(Image.open(r["crop"]).convert("RGB").resize((a.input, a.input), Image.BILINEAR), np.float32) / 255
        lg = s.run(None, {"input": ((x - mean) / std).transpose(2, 0, 1)[None]})[0][0]
        p = float(np.exp(lg - lg.max())[1] / np.exp(lg - lg.max()).sum())
        r["raw"] = p; r[a.col] = float(np.interp(p, cal["x"], cal["y"])) if cal else p
    with open(Path(a.dir) / f"scores_{a.col}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("scored", len(rows))


ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
p = sp.add_parser("crop"); p.add_argument("--list", required=True); p.add_argument("--out", required=True)
p = sp.add_parser("score"); p.add_argument("--dir", required=True); p.add_argument("--model", required=True)
p.add_argument("--input", type=int, default=256); p.add_argument("--col", default="B"); p.add_argument("--calibrate", type=int, default=1)
p.add_argument("--threads", type=int, default=8)
a = ap.parse_args(); {"crop": crop, "score": score}[a.cmd](a)
