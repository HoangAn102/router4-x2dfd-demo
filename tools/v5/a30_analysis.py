"""PREREG_V5_A30 §4–§5: A30 so với P0 (tác dụng Router) và so với a (tác dụng dữ liệu).

Đầu vào: eval_runs/v5_a30/frames.csv, results_A30.csv (r6_batched --system V3 --questions); P0, a từ
step1_analysis.load(). t_dev A30: Youden trên DEV gộp (FFPP_dev ∪ DFF_val), step1_analysis.t_dev.
Bootstrap step1_analysis.analyse (1.000 lần theo video, seed 20261001), Δ ghép cặp.

    ~/hoangan/.venv-test/bin/python tools/v5/a30_analysis.py --out ~/hoangan/eval_runs/v5_a30
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step1_analysis as S  # noqa: E402

OOD = ["CDF", "DFDC", "DFDCP_val"]
IND = ["FFPP_test", "DFF_test"]
COLS = ["A30", "P0", "a"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    o = a.out
    fr = pd.read_csv(o / "frames.csv")
    r = pd.read_csv(o / "results_A30.csv")
    r["V3_fake"] = pd.to_numeric(r.V3_fake, errors="coerce")
    r = r.drop_duplicates("image_path", keep="last").set_index("image_path")
    base = S.load().set_index("image_path")
    fr["A30"] = fr.image_path.map(r.V3_fake)
    fr["A30_path"] = fr.image_path.map(r.V3_path)
    fr["P0"], fr["a"] = fr.image_path.map(base.P0), fr.image_path.map(base.a)
    info = dict(frames=len(fr), missing=fr[COLS].isna().sum().to_dict(), read_path=fr.A30_path.value_counts().to_dict())
    fr = fr.dropna(subset=COLS)
    dev = fr[fr.dev]
    thr = {"A30": S.t_dev(dev, "A30"),
           "P0": json.loads(Path("/home/aiotlab/hoangan/eval_runs/v5_step2a/thresholds.json").read_text())["t_dev"]["P0"],
           "a": json.loads(Path("/home/aiotlab/hoangan/eval_runs/v5_step2a/thresholds.json").read_text())["t_dev"]["a"]}
    rows, per = [], {}
    for ds in OOD + IND + ["FFPP_dev", "DFF_val"]:
        g = fr[fr.dataset == ds]
        for lvl in ("frame", "video"):
            if lvl == "video" and g.video.nunique() == len(g):
                continue
            res = S.analyse(g, COLS, {}, thr, lvl)
            e = per.setdefault(ds, {})
            for x, y, k in (("P0", "A30", "router"), ("A30", "a", "data")):
                d = res["boot"][(x, "auc")] - res["boot"][(y, "auc")]
                lo, hi = np.percentile(d, [2.5, 97.5])
                e[f"{lvl}_{k}_dauc"] = res["point"][(x, "auc")] - res["point"][(y, "auc")]
                e[f"{lvl}_{k}_lo"], e[f"{lvl}_{k}_hi"] = float(lo), float(hi)
            for c in COLS:
                for m in [k for (cc, k) in res["keys"] if cc == c]:
                    lo, hi = S.ci(res["boot"][(c, m)])
                    rows.append(dict(dataset=ds, level=lvl, col=c, metric=m, value=res["point"][(c, m)], lo=lo, hi=hi))
    def verdict(k):
        up = [ds for ds in OOD if per[ds][f"frame_{k}_dauc"] >= 0.02 and per[ds][f"frame_{k}_lo"] > 0]
        dn = [ds for ds in OOD if per[ds][f"frame_{k}_dauc"] <= -0.02 and per[ds][f"frame_{k}_hi"] < 0]
        return dict(up=up, down=dn, verdict="GIÚP" if len(up) >= 2 else ("HẠI" if len(dn) >= 2 else "không kết luận"))
    ver = dict(router=verdict("router"), data=verdict("data"), thresholds=thr, info=info, per_set=per)
    (o / "verdict.json").write_text(json.dumps(ver, indent=1, default=str))
    m = pd.DataFrame(rows)
    m.to_csv(o / "metrics.csv", index=False)
    p = lambda x: f"{x * 100:.2f}"
    L = ["# A30 (PREREG docs/PREREG_V5_A30.md)", "", f"t_dev: A30 {thr['A30']:.6f}, P0 {thr['P0']:.6f}, a {thr['a']:.6f}. Frame: {info}", "",
         f"**Tác dụng Router (P0 − A30): {ver['router']['verdict']}** (tăng: {ver['router']['up']}, giảm: {ver['router']['down']})",
         f"**Tác dụng dữ liệu (A30 − a): {ver['data']['verdict']}** (tăng: {ver['data']['up']}, giảm: {ver['data']['down']})", "",
         "| Tập | AUC A30 | AUC P0 | AUC a | Δ P0−A30 [CI] | Δ A30−a [CI] | FNR/FPR A30 @t_dev |", "|---|---|---|---|---|---|---|"]
    for ds, e in per.items():
        v = lambda c, k: m[(m.dataset == ds) & (m.level == "frame") & (m.col == c) & (m.metric == k)].value.iloc[0]
        L.append(f"| {ds} | {p(v('A30','auc'))} | {p(v('P0','auc'))} | {p(v('a','auc'))} | {p(e['frame_router_dauc'])} [{p(e['frame_router_lo'])}, {p(e['frame_router_hi'])}] | "
                 f"{p(e['frame_data_dauc'])} [{p(e['frame_data_lo'])}, {p(e['frame_data_hi'])}] | {p(v('A30','fnr_tdev'))} / {p(v('A30','fpr_tdev'))} |")
    (o / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
