"""PREREG_V7_ADDON §1b: YuNet bbox (eval_runs/v6/tier1_dev/detect.csv, biggest face, score >= 0.9) vs dlib
get_frontal_face_detector()(rgb, 1) biggest face, on the first 200 DEV-máy images in seed-20261001 shuffled order.
Gate: median IoU >= 0.8 over images where both detect a face. Run with FFPPCrop python (dlib, cv2).
"""
import argparse, csv, json, random
from pathlib import Path

import cv2
import dlib
import numpy as np

DEV = Path("/home/aiotlab/hoangan/eval_runs/v6/tier1_dev/detect.csv")


def iou(a, b):  # x, y, w, h
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
rows = list(csv.DictReader(open(DEV)))
random.Random(20261001).shuffle(rows)
rows = rows[:200]
det = dlib.get_frontal_face_detector()
out = []
for r in rows:
    rgb = cv2.cvtColor(cv2.imread(r["path"]), cv2.COLOR_BGR2RGB)
    faces = det(rgb, 1)
    d = None
    if len(faces):
        f = max(faces, key=lambda q: q.width() * q.height())
        d = [f.left(), f.top(), f.width(), f.height()]
    y = json.loads(r["box"]) if r["face"] == "1" else None
    out.append(dict(i=r["i"], dataset=r["dataset"], path=r["path"], yunet=json.dumps(y), dlib=json.dumps(d),
                    iou=iou(y, d) if (y and d) else None))
both = [o["iou"] for o in out if o["iou"] is not None]
res = dict(n=len(out), both=len(both), only_yunet=sum(o["yunet"] != "null" and o["dlib"] == "null" for o in out),
           only_dlib=sum(o["yunet"] == "null" and o["dlib"] != "null" for o in out), neither=sum(o["yunet"] == "null" and o["dlib"] == "null" for o in out),
           median_iou=float(np.median(both)), p10_iou=float(np.percentile(both, 10)),
           share_iou_ge_0_8=float(np.mean(np.array(both) >= 0.8)), gate=bool(np.median(both) >= 0.8))
Path(a.out).mkdir(parents=True, exist_ok=True)
with open(Path(a.out) / "iou.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
(Path(a.out) / "result.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
