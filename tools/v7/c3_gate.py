"""PREREG_V7_ADDON §2 gate on DEV-máy (tier1_dev, YuNet crops; same frames for both):
AUC_student ≥ AUC_blending_fp32 + 0.02 (point), paired bootstrap CI by video (DFF by image, 1000, seed 20261001) reported;
size ≤ 30 MB; latency ≤ 500 ms median (Chromium WASM 1 thread, from --bench JSON, [chưa đo] if absent).
  --student scores_student.csv (col student) --onnx student.onnx [--bench bench.json] --out DIR
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser(); ap.add_argument("--student", required=True); ap.add_argument("--onnx", required=True)
ap.add_argument("--bench"); ap.add_argument("--out", required=True); a = ap.parse_args()
b = pd.read_csv("/home/aiotlab/hoangan/eval_runs/v6/tier1_dev/scores.csv"); b = b[b.face == 1][["i", "label", "dataset", "video", "B_dev"]]
s = pd.read_csv(a.student)[["i", "student"]]
d = b.merge(s, on="i").reset_index(drop=True)
y = d.label.to_numpy(); unit = np.where(d.dataset == "FFPP_dev", d.video.astype(str), "dff" + d.i.astype(str))
us = np.unique(unit); idx = {u: np.where(unit == u)[0] for u in us}; rng = np.random.default_rng(20261001)
diff = []
for _ in range(1000):
    t = np.concatenate([idx[u] for u in rng.choice(us, len(us))])
    if 0 < y[t].sum() < len(t):
        diff.append(roc_auc_score(y[t], d.student.to_numpy()[t]) - roc_auc_score(y[t], d.B_dev.to_numpy()[t]))
au_s, au_b = roc_auc_score(y, d.student), roc_auc_score(y, d.B_dev)
size = Path(a.onnx).stat().st_size
lat = None
if a.bench and Path(a.bench).exists():
    bj = json.loads(Path(a.bench).read_text()); lat = bj.get("median_total_ms")
res = dict(n=len(d), auc_student=au_s, auc_blending=au_b, delta=au_s - au_b, delta_ci=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
           size_mb=size / 2**20, latency_median_ms=lat,
           gate_auc=bool(au_s >= au_b + 0.02), gate_size=bool(size <= 30 * 2**20), gate_latency=None if lat is None else bool(lat <= 500))
res["gate"] = bool(res["gate_auc"] and res["gate_size"] and res["gate_latency"]) if lat is not None else None
Path(a.out).mkdir(parents=True, exist_ok=True); (Path(a.out) / "gate.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
