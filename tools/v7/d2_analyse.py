"""PREREG_V7_SERVER D2 analysis. Thresholds fixed from clean DEV (never chosen on degraded images).

  server: OUT/sample.csv + OUT/input_<kind>.csv + OUT/results_<kind>.csv (r6_batched V3_fake) ; clean P0 = fpr_op load()
          → AUC, FPR/FNR at 0.4610168, three labels 0.11757214/0.8976953 (B2)
  addon : tier1_dev/scores.csv (clean, B_dev) + OUT/addon/<kind>/scores_B.csv ; alert at t_high, three labels from
          eval_runs/v7/c3_two_tier/<tag>/result.json → AUC, FPR/FNR at alert, three labels, no-face rate
CI95 bootstrap 1000 by video (seed 20261001). Writes OUT/{server_metrics.csv,addon_metrics.csv,tables.md}.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/v6")); sys.path.insert(0, str(REPO / "tools/v5"))
sys.path.insert(0, str(REPO / "tools/v7"))
from degrade import KINDS  # noqa: E402

SEED, T, LO, HI = 20261001, 0.4610168, 0.11757214, 0.8976953000000001
LEVELS = ["clean"] + KINDS


def stats(y, s, unit, t, lo, hi, reps=1000):
    def f(take):
        yy, ss = y[take], s[take]
        return [np.mean(ss[yy == 0] >= t), np.mean(ss[yy == 1] < t), np.mean(ss[yy == 0] >= hi), np.mean(ss[yy == 1] < lo),
                np.mean((ss >= lo) & (ss < hi))]
    us = np.unique(unit); idx = {u: np.where(unit == u)[0] for u in us}; rng = np.random.default_rng(SEED)
    bs = np.array([f(np.concatenate([idx[u] for u in rng.choice(us, len(us))])) for _ in range(reps)])
    pt = f(np.arange(len(y)))
    names = ["fpr", "fnr", "3l_real_as_fake", "3l_fake_as_real", "3l_uncertain"]
    out = dict(n=len(y), auc=roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan)
    for i, k in enumerate(names):
        out[k], out[k + "_lo"], out[k + "_hi"] = pt[i], np.nanpercentile(bs[:, i], 2.5), np.nanpercentile(bs[:, i], 97.5)
    return out


def server(o):
    import fpr_operating_points as F
    fr, _, _ = F.load(); clean = fr.drop_duplicates("image_path").set_index("image_path").P0
    smp = pd.read_csv(o / "sample.csv", dtype={"video": str}); rows = []
    for lv in LEVELS:
        if lv == "clean":
            d = smp.assign(s=smp.image_path.map(clean))
        else:
            p = o / f"results_{lv}.csv"
            if not p.exists():
                continue
            inp = pd.read_csv(o / f"input_{lv}.csv")
            r = pd.read_csv(p).drop_duplicates("image_path").set_index("image_path").V3_fake
            d = smp.assign(s=smp.k.map(inp.set_index("k").image_path.map(r)))
        for ds, g in d.groupby("dataset"):
            g = g.dropna(subset=["s"])
            rows.append(dict(set=ds, level=lv, **stats(g.label.to_numpy(), g.s.to_numpy(float), g.video.to_numpy(), T, LO, HI)))
    return pd.DataFrame(rows)


def addon(o, tag, clean_path, clean_col):
    th = json.loads(Path(f"/home/aiotlab/hoangan/eval_runs/v7/c3_two_tier/{tag}/result.json").read_text())
    lo, hi = th["t_low"], th["t_high"]
    base = pd.read_csv("/home/aiotlab/hoangan/eval_runs/v6/tier1_dev/detect.csv", dtype={"video": str})[["i", "dataset", "video", "label"]]
    rows = []
    for lv in LEVELS:
        p = Path(clean_path) if lv == "clean" else o / "addon" / lv / f"scores_{tag}.csv"
        if not p.exists():
            continue
        sc = pd.read_csv(p); col = clean_col if lv == "clean" else tag
        if "face" in sc:
            sc = sc[sc.face == 1]
        d = base.merge(sc[["i", col]].rename(columns={col: "s"}), on="i", how="left")
        for ds, g in list(d.groupby("dataset")) + [("DEV-máy", d)]:
            nf = float(g.s.isna().mean()); g = g.dropna(subset=["s"])
            rows.append(dict(set=ds, level=lv, no_face=nf, **stats(g.label.to_numpy(), g.s.to_numpy(float), g.video.to_numpy(), hi, lo, hi)))
    return pd.DataFrame(rows)


def table(m, title, extra=""):
    pc = lambda r, k: f"{100*r[k]:.1f} [{100*r[k+'_lo']:.1f}; {100*r[k+'_hi']:.1f}]"
    L = [f"## {title}", extra, "", "| Tập | Mức | n | AUC | FPR % | FNR % | 3 nhãn: thật→Giả / giả→Thật / Không chắc % |" + (" mất mặt % |" if "no_face" in m else ""),
         "|---|---|---|---|---|---|---|" + ("---|" if "no_face" in m else "")]
    for r in m.to_dict("records"):
        L.append(f"| {r['set']} | {r['level']} | {r['n']} | {r['auc']:.3f} | {pc(r, 'fpr')} | {pc(r, 'fnr')} | "
                 f"{100*r['3l_real_as_fake']:.1f} / {100*r['3l_fake_as_real']:.1f} / {100*r['3l_uncertain']:.1f} |"
                 + (f" {100*r['no_face']:.1f} |" if "no_face" in m else ""))
    return "\n".join(L)


ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/home/aiotlab/hoangan/eval_runs/v7/d2_degrade")
ap.add_argument("--addon-tag", default="blending_fp32")
ap.add_argument("--addon-clean", default="/home/aiotlab/hoangan/eval_runs/v6/tier1_dev/scores.csv"); ap.add_argument("--addon-clean-col", default="B_dev")
ap.add_argument("--suffix", default=""); a = ap.parse_args(); o = Path(a.out)
s = server(o); s.to_csv(o / f"server_metrics{a.suffix}.csv", index=False)
ad = addon(o, a.addon_tag, a.addon_clean, a.addon_clean_col); ad.to_csv(o / f"addon_metrics{a.suffix}.csv", index=False)
txt = ["# D2 — suy giảm kiểu mạng xã hội (PREREG_V7_SERVER; ngưỡng cố định từ DEV sạch)", "",
       table(s, "P0 (server)", f"Ngưỡng 2 nhãn {T}; 3 nhãn {LO}/{HI}. FFPP_dev, DFF_val = DEV; còn lại = tập đã xem."), "",
       table(ad, f"Addon tầng 1 ({a.addon_tag}, DEV-máy, ảnh nguyên khung)", "FPR/FNR tại ngưỡng cảnh báo trên máy (= t_high).")]
(o / f"tables{a.suffix}.md").write_text("\n".join(txt) + "\n"); print("\n".join(txt))
