"""PREREG_V7_SERVER D1 (định hướng, tập đã xem): s_D1 = (P0 + a_cal)/2, a_cal = isotonic 5-fold OOF on DEV.

Thresholds on DEV (OOF scores): Youden; three labels t_low (FNR_DEV <= 5 %) / t_high (FPR_DEV 5 %).
Reports per set (5 seen sets + 8 DF40): AUC, FPR, FNR at 2 labels (D1 at its Youden vs P0 at 0.4610168), ΔFPR/ΔFNR CI,
and three labels for both. Output eval_runs/v7/d1_fusion/{metrics.csv,result.json,tables.md,calibrator_a.json}.
Run with ~/hoangan/.venv-test/bin/python.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, roc_curve

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/v6")); sys.path.insert(0, str(REPO / "tools/v5"))
import fpr_operating_points as F  # noqa: E402
import step2b_operating_points as O  # noqa: E402

OUT = Path("/home/aiotlab/hoangan/eval_runs/v7/d1_fusion")
SEED, T_P0, T_LO_P0, T_HI_P0 = 20261001, 0.4610168, 0.11757214, 0.8976953000000001


def youden(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[np.argmax(tpr - fpr)])


def rates(y, s, t):
    return float(np.mean(s[y == 0] >= t)), float(np.mean(s[y == 1] < t))


def three(y, s, lo, hi):
    return dict(real_as_fake=float(np.mean(s[y == 0] >= hi)), fake_as_real=float(np.mean(s[y == 1] < lo)),
                uncertain=float(np.mean((s >= lo) & (s < hi))))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fr, d40, miss = F.load()
    dev = fr[fr.dataset.isin(F.DEVSETS)].reset_index(drop=True)
    # OOF isotonic for a on DEV: folds by video (DFF: by image)
    unit = np.where(dev.dataset == "FFPP_dev", dev.video.astype(str), dev.image_path)
    rng = np.random.default_rng(SEED); units = np.unique(unit); fold_of = dict(zip(units, rng.integers(0, 5, len(units))))
    folds = np.array([fold_of[u] for u in unit]); oof = np.empty(len(dev))
    for k in range(5):
        iso = IsotonicRegression(out_of_bounds="clip").fit(dev.a[folds != k], dev.label[folds != k])
        oof[folds == k] = iso.predict(dev.a[folds == k])
    full = IsotonicRegression(out_of_bounds="clip").fit(dev.a, dev.label)
    dev["D1"] = (dev.P0 + oof) / 2
    y = dev.label.to_numpy(); s = dev.D1.to_numpy()
    t_y = youden(y, s); t_hi = O.t_fpr(dev, "D1", 0.05); t_lo = O.t_fnr(dev, "D1", 0.05)
    (OUT / "calibrator_a.json").write_text(json.dumps(dict(x=full.X_thresholds_.tolist(), y=full.y_thresholds_.tolist())))
    rows = []
    sets = [(n, fr[fr.dataset == n]) for n in F.STD] + [(n, d40[d40.dataset == n]) for n in F.DF40]
    for name, g in sets:
        g = g.reset_index(drop=True)
        yy = g.label.to_numpy(); p0 = g.P0.to_numpy(); d1 = (p0 + full.predict(g.a.to_numpy())) / 2
        u = g.video.astype(str).to_numpy(); us = np.unique(u); idx = {k: np.where(u == k)[0] for k in us}
        def stat(take):
            a1, b1 = rates(yy[take], d1[take], t_y); a0, b0 = rates(yy[take], p0[take], T_P0)
            return a1 - a0, b1 - b0
        bs = []
        r2 = np.random.default_rng(SEED)
        for _ in range(1000):
            take = np.concatenate([idx[k] for k in r2.choice(us, len(us))])
            if 0 < yy[take].sum() < len(take):
                bs.append(stat(take))
        bs = np.array(bs)
        fpr1, fnr1 = rates(yy, d1, t_y); fpr0, fnr0 = rates(yy, p0, T_P0)
        rows.append(dict(set=name, kind="seen" if name in F.STD else "DF40", n=len(g),
                         auc_P0=roc_auc_score(yy, p0), auc_D1=roc_auc_score(yy, d1),
                         fpr_P0=fpr0, fnr_P0=fnr0, fpr_D1=fpr1, fnr_D1=fnr1,
                         dfpr=fpr1 - fpr0, dfpr_lo=np.percentile(bs[:, 0], 2.5), dfpr_hi=np.percentile(bs[:, 0], 97.5),
                         dfnr=fnr1 - fnr0, dfnr_lo=np.percentile(bs[:, 1], 2.5), dfnr_hi=np.percentile(bs[:, 1], 97.5),
                         **{f"P0_3l_{k}": v for k, v in three(yy, p0, T_LO_P0, T_HI_P0).items()},
                         **{f"D1_3l_{k}": v for k, v in three(yy, d1, t_lo, t_hi).items()}))
    m = pd.DataFrame(rows)
    m["crit_fnr_down"] = m.dfnr_hi < 0; m["crit_fpr_not_up"] = m.dfpr_lo <= 0; m["both"] = m.crit_fnr_down & m.crit_fpr_not_up
    m.to_csv(OUT / "metrics.csv", index=False)
    res = dict(thresholds=dict(youden=t_y, t_low=t_lo, t_high=t_hi), dev_auc_D1_oof=roc_auc_score(y, s), missing=miss,
               note="định hướng: tập đã xem + DF40 (đã nhìn); xác nhận = Deepfake-Eval-2024 (chờ duyệt)")
    (OUT / "result.json").write_text(json.dumps(res, indent=1, default=float))
    pc = lambda x: f"{100*x:.1f}"
    L = [f"# D1 = (P0 + a_cal)/2 — định hướng (tập đã xem/DF40). Youden DEV {t_y:.4f}; 3 nhãn {t_lo:.4f}/{t_hi:.4f}", "",
         "| Tập | AUC P0 → D1 | FPR P0 → D1 (Δ, CI) | FNR P0 → D1 (Δ, CI) | đạt 2 tiêu chí | 3 nhãn D1: thật→Giả / giả→Thật / Không chắc |", "|---|---|---|---|---|---|"]
    for r in m.itertuples():
        L.append(f"| {r.set} ({r.kind}) | {r.auc_P0:.3f} → {r.auc_D1:.3f} | {pc(r.fpr_P0)} → {pc(r.fpr_D1)} ({pc(r.dfpr)} [{pc(r.dfpr_lo)}; {pc(r.dfpr_hi)}]) | "
                 f"{pc(r.fnr_P0)} → {pc(r.fnr_D1)} ({pc(r.dfnr)} [{pc(r.dfnr_lo)}; {pc(r.dfnr_hi)}]) | {'✔' if r.both else '✘'} | "
                 f"{pc(r.D1_3l_real_as_fake)} / {pc(r.D1_3l_fake_as_real)} / {pc(r.D1_3l_uncertain)} |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L)); print(json.dumps(res, default=float))


if __name__ == "__main__":
    main()
