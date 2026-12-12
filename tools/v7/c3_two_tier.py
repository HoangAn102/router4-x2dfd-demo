"""PREREG_V7_ADDON §3: two tiers on DEV-máy (eval_runs/v6/tier1_dev): device 3 labels, uncertain → server P0.

  --device CSV --col COL --tag NAME   (default: tier1_dev/scores.csv, B_dev = blending fp32 on device crops)
Device thresholds on DEV-máy: t_high = FPR_DEV 5 %, t_low = largest t with FNR_DEV <= 5 % (step2b helpers).
P0 of the forwarded image = P0 on the dlib crop of the same frame (manifest crop_ref; step1_analysis.load()).
Reports (CI95, bootstrap 1000 by video, DFF by image, seed 20261001):
  share decided on device; (A) no server: FPR, FNR, uncertain; (B) server P0 two labels (0.4610168);
  (C) server P0 three labels (0.11757214 / 0.8976953).
Run with ~/hoangan/.venv-test/bin/python.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/v5"))
import step1_analysis as S  # noqa: E402
import step2b_operating_points as O  # noqa: E402

DEV = Path("/home/aiotlab/hoangan/eval_runs/v6/tier1_dev")
T_WEB, T_LO, T_HI = 0.4610168, 0.11757214, 0.8976953000000001
SEED = 20261001


def label3(s, lo, hi):
    return np.where(s >= hi, 1, np.where(s < lo, 0, -1))  # 1 fake, 0 real, -1 uncertain


def metrics(y, dev3, p0):
    real, fake = y == 0, y == 1
    m = {"decided_on_device": np.mean(dev3 != -1)}
    for tag, final in (("A_no_server", dev3),
                       ("B_server_2labels", np.where(dev3 == -1, (p0 >= T_WEB).astype(int), dev3)),
                       ("C_server_3labels", np.where(dev3 == -1, label3(p0, T_LO, T_HI), dev3))):
        m[f"{tag}_fpr"] = np.mean(final[real] == 1)
        m[f"{tag}_fnr"] = np.mean(final[fake] == 0)
        m[f"{tag}_uncertain"] = np.mean(final == -1)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=str(DEV / "scores.csv")); ap.add_argument("--col", default="B_dev")
    ap.add_argument("--tag", default="blending_fp32"); ap.add_argument("--out", default="/home/aiotlab/hoangan/eval_runs/v7/c3_two_tier")
    a = ap.parse_args()
    d = pd.read_csv(a.device)
    if "face" in d:
        d = d[d.face == 1]
    man = pd.read_csv(DEV / "manifest_raw.csv").reset_index().rename(columns={"index": "i"})
    d = d.merge(man[["i", "crop_ref"]], on="i", how="left") if "crop_ref" not in d else d
    p0 = S.load().set_index("image_path")["P0"]
    d["P0"] = d.crop_ref.map(p0)
    miss = int(d.P0.isna().sum())
    d = d[d.P0.notna()].reset_index(drop=True)
    s = d[a.col].to_numpy(float); y = d.label.to_numpy(int)
    t_hi, t_lo = O.t_fpr(d, a.col, 0.05), O.t_fnr(d, a.col, 0.05)
    dev3 = label3(s, t_lo, t_hi); p = d.P0.to_numpy(float)
    point = metrics(y, dev3, p)
    unit = np.where(d.dataset == "FFPP_dev", d.video, "dff" + d.i.astype(str))
    units = np.unique(unit); idx = {u: np.where(unit == u)[0] for u in units}
    rng = np.random.default_rng(SEED); boots = []
    for _ in range(1000):
        take = np.concatenate([idx[u] for u in rng.choice(units, len(units))])
        boots.append(metrics(y[take], dev3[take], p[take]))
    res = {k: dict(value=float(v), lo=float(np.percentile([b[k] for b in boots], 2.5)), hi=float(np.percentile([b[k] for b in boots], 97.5)))
           for k, v in point.items()}
    out = Path(a.out) / a.tag; out.mkdir(parents=True, exist_ok=True)
    rep = dict(tag=a.tag, device=a.device, col=a.col, n=int(len(d)), n_real=int((y == 0).sum()), n_fake=int((y == 1).sum()),
               missing_P0=miss, t_low=t_lo, t_high=t_hi, metrics=res,
               note="DEV-máy dùng cả để chọn ngưỡng lẫn để báo cáo (trong mẫu) ⇒ số lạc quan")
    (out / "result.json").write_text(json.dumps(rep, indent=1))
    lines = [f"# Hai tầng — {a.tag} (DEV-máy, n={len(d)}; t_low={t_lo:.4f}, t_high={t_hi:.4f}; trong mẫu)", "",
             "| Chỉ số | % [CI95] |", "|---|---|"]
    for k, v in res.items():
        lines.append(f"| {k} | {100*v['value']:.1f} [{100*v['lo']:.1f}; {100*v['hi']:.1f}] |")
    (out / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines)); print("missing P0", miss)


if __name__ == "__main__":
    main()
