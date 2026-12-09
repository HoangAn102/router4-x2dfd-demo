"""P3 (THĂM DÒ, post-hoc): 3 nhãn trên DF40 với ĐÚNG ngưỡng chung G3 của bước 2C (eval_runs/v5_step2c/thresholds.json,
frame/G: t_low = FNR_DEV 5%, t_high = FPR_DEV 5%) cho M2, M4, P0, L4, a; và 2 nhãn tại t_dev (G2).
B (blending đứng riêng) không có trong 2C ⇒ tính t_low/t_high của M1 trên DEV bằng đúng hàm 2C (step2b_operating_points
t_fnr/t_fpr) và t_dev bước 1 — chỉ từ DEV.
Nhãn: điểm ≥ t_high ⇒ Giả; < t_low ⇒ Thật; còn lại ⇒ Không chắc.
Báo: % ảnh giả bị gọi "Thật", % ảnh thật bị gọi "Giả", % "Không chắc" (toàn tập, và theo lớp), CI95 bootstrap theo đơn vị
(ảnh / video), 1.000 lần, seed 20261001.

    ~/hoangan/.venv-test/bin/python tools/v5/df40_3label.py --out ~/hoangan/eval_runs/v5_df40
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step1_analysis as S  # noqa: E402
import step2b_operating_points as O  # noqa: E402

R = Path("/home/aiotlab/hoangan/eval_runs")
SETS = ["stargan", "starganv2", "styleclip", "whichfaceisreal", "MidJourney", "CollabDiff", "heygen", "deepfacelab"]
COLS = ["M2", "M4", "P0", "L4", "B", "a"]


def thresholds():
    g = json.loads((R / "v5_step2c/thresholds.json").read_text())["frame"]["G"]
    thr = {c: dict(g[c]) for c in ("M2", "M4", "P0", "L4", "a")}
    df, _, _ = S.add_methods(S.load())
    dev = df[df.dev]
    thr["B"] = dict(t_dev=json.loads((R / "v5_step1/thresholds.json").read_text())["t_dev"]["M1"],
                    t_low=O.t_fnr(dev, "M1"), t_high=O.t_fpr(dev, "M1"), source="DEV (FFPP_dev ∪ DFF_val), hàm 2C")
    return thr


def stats(g, c, t):
    s, y = g[c].to_numpy(float), g.label.to_numpy(int)
    lab = np.where(s >= t["t_high"], 1, np.where(s < t["t_low"], 0, -1))
    two = (s >= t["t_dev"]).astype(int)
    units = g.video.to_numpy()
    u, inv = np.unique(units, return_inverse=True)

    def m(w):
        f, r = w * (y == 1), w * (y == 0)
        return [((lab == 0) * f).sum() / f.sum(), ((lab == 1) * r).sum() / r.sum(), ((lab == -1) * w).sum() / w.sum(),
                ((lab == -1) * f).sum() / f.sum(), ((lab == -1) * r).sum() / r.sum(),
                ((two == 0) * f).sum() / f.sum(), ((two == 1) * r).sum() / r.sum()]

    pt = m(np.ones(len(s)))
    rng, bs = np.random.default_rng(20261001), []
    for _ in range(1000):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(float)
        if (w * (y == 1)).sum() and (w * (y == 0)).sum():
            bs.append(m(w))
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    keys = ["fake_as_real", "real_as_fake", "uncertain_all", "uncertain_fake", "uncertain_real", "G2_fnr", "G2_fpr"]
    return {k: (float(p), float(a), float(b)) for k, p, a, b in zip(keys, pt, lo, hi)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    thr = thresholds()
    sy = pd.read_csv(a.out / "systems.csv")
    res = {}
    for ds in SETS:
        g = sy[sy.dataset == ds]
        res[ds] = {c: stats(g.dropna(subset=[c]), c, thr[c]) for c in COLS if g[c].notna().any()}
    (a.out / "p3_3label.json").write_text(json.dumps(dict(thresholds=thr, results=res), indent=1))
    f = lambda v: f"{v[0] * 100:.1f}"
    L = ["# P3 — DF40: 3 nhãn (G3) và 2 nhãn (G2), ngưỡng chung từ DEV (THĂM DÒ, post-hoc)", "",
         "Ngưỡng (t_dev / t_low / t_high): " + "; ".join(f"{c} {thr[c]['t_dev']:.4f} / {thr[c]['t_low']:.4f} / {thr[c]['t_high']:.4f}" for c in COLS),
         "B: t_low/t_high tính trên DEV bằng hàm 2C (không có trong 2C).", ""]
    for key, title in (("fake_as_real", "Ảnh giả bị gọi \"Thật\" (G3, % ảnh giả)"), ("real_as_fake", "Ảnh thật bị gọi \"Giả\" (G3, % ảnh thật)"),
                       ("uncertain_all", "\"Không chắc\" (G3, % toàn tập)"), ("G2_fnr", "2 nhãn tại t_dev: giả → Thật (FNR %)"),
                       ("G2_fpr", "2 nhãn tại t_dev: thật → Giả (FPR %)")):
        L += [f"## {title}", "", "| Tập | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
        for ds in SETS:
            L.append(f"| {ds} | " + " | ".join(f"{f(res[ds][c][key])} [{res[ds][c][key][1]*100:.1f}, {res[ds][c][key][2]*100:.1f}]"
                                               if c in res[ds] else "—" for c in COLS) + " |")
        L.append("")
    (a.out / "p3_tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
