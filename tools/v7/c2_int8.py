"""PREREG_V7_ADDON §1a: blending ONNX int8 (dynamic, QInt8) vs fp32 on DEV-máy crops (eval_runs/v6/tier1_dev).

  quantize --per-channel 1|0 --out DIR      -> DIR/blending_int8_pc{1,0}.onnx
  score    --model ONNX --out CSV           -> raw + B for every crop with a face
  analyse  --fp32 eval_runs/v6/tier1_dev/scores.csv --int8 CSV --out DIR
Run with ~/hoangan/.venv-onnx/bin/python (onnxruntime 1.20.1); analyse needs numpy only.
"""
import argparse, csv, hashlib, json
from pathlib import Path

import numpy as np

ONNX = Path("/home/aiotlab/hoangan/eval_runs/v6/onnx_tier1")
DEV = Path("/home/aiotlab/hoangan/eval_runs/v6/tier1_dev")
SEED = 20261001


def quantize(a):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    tag = f"pc{a.per_channel}" + ("_mm" if a.matmul_only else "")
    out = Path(a.out) / f"blending_int8_{tag}.onnx"
    # --matmul-only: QInt8 ConvInteger has no CPU kernel in onnxruntime 1.20 (patch-embed Conv), so only MatMul/Gemm
    # are quantized and the single Conv stays fp32 (recorded as deviation from PREREG §1a "cách 1").
    kw = dict(op_types_to_quantize=["MatMul", "Gemm"]) if a.matmul_only else {}
    quantize_dynamic(str(ONNX / "blending.onnx"), str(out), weight_type=QuantType.QInt8, per_channel=bool(a.per_channel), **kw)
    print(out, out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest())


def score(a):
    import onnxruntime as ort
    from PIL import Image
    cal = json.loads((ONNX / "calibrator_blending.json").read_text())
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    s = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
    rows = [r for r in csv.DictReader(open(DEV / "detect.csv")) if r["face"] == "1"]
    out = []
    for r in rows:
        x = np.asarray(Image.open(r["crop"]).convert("RGB").resize((256, 256), Image.BILINEAR), np.float32) / 255
        x = ((x - mean) / std).transpose(2, 0, 1)[None]
        lg = s.run(None, {"input": x})[0][0]
        p = float(np.exp(lg - lg.max())[1] / np.exp(lg - lg.max()).sum())
        out.append(dict(i=r["i"], dataset=r["dataset"], video=r["video"], label=r["label"], raw=p,
                        B=float(np.interp(p, cal["x"], cal["y"]))))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print("scored", len(out))


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    order = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, r); r = (sums / cnt)[inv]  # average ranks for ties
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def analyse(a):
    f = {r["i"]: r for r in csv.DictReader(open(a.fp32)) if r.get("face") == "1"}
    q = {r["i"]: r for r in csv.DictReader(open(a.int8))}
    ids = sorted(set(f) & set(q), key=int)
    y = np.array([int(f[i]["label"]) for i in ids])
    b32 = np.array([float(f[i]["B_dev"]) for i in ids]); b8 = np.array([float(q[i]["B"]) for i in ids])
    unit = np.array([f[i]["video"] if f[i]["dataset"] == "FFPP_dev" else f"dff{i}" for i in ids])
    a32, a8 = auc(y, b32), auc(y, b8); r = float(np.corrcoef(b32, b8)[0, 1])
    rng = np.random.default_rng(SEED); units = np.unique(unit); idx = {u: np.where(unit == u)[0] for u in units}
    d = []
    for _ in range(1000):
        take = np.concatenate([idx[u] for u in rng.choice(units, len(units))])
        if 0 < y[take].sum() < len(take):
            d.append(auc(y[take], b8[take]) - auc(y[take], b32[take]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    res = dict(n=len(ids), auc_fp32=a32, auc_int8=a8, delta=a8 - a32, delta_ci=[float(lo), float(hi)], pearson_r=r,
               max_abs_dB=float(np.abs(b8 - b32).max()), median_abs_dB=float(np.median(np.abs(b8 - b32))),
               gate_auc=a8 >= a32 - 0.005, gate_r=r >= 0.99)
    res["gate"] = bool(res["gate_auc"] and res["gate_r"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"result_{Path(a.int8).stem}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
p = sp.add_parser("quantize"); p.add_argument("--per-channel", type=int, default=1); p.add_argument("--out", required=True)
p.add_argument("--matmul-only", action="store_true")
p = sp.add_parser("score"); p.add_argument("--model", required=True); p.add_argument("--out", required=True); p.add_argument("--threads", type=int, default=8)
p = sp.add_parser("analyse"); p.add_argument("--fp32", required=True); p.add_argument("--int8", required=True); p.add_argument("--out", required=True)
a = ap.parse_args(); {"quantize": quantize, "score": score, "analyse": analyse}[a.cmd](a)
