"""PREREG_V6_LITE2 §5: V6L2 so với a, P0, A30 (chuẩn) + DF40 unknown (chỉ báo cáo, lần dùng thứ hai).

Đầu vào (eval_runs/v6/v6l2); V6L1 (A2) từ eval_runs/v6/v6l1 làm tham chiếu, chỉ báo cáo.
Đầu vào: frames.csv, results_V6L2.csv, jobs_df40.csv, results_V6L2_df40.csv.
P0, a: step1_analysis.load() (E2/R6); A30: eval_runs/v5_a30/results_A30.csv; DF40 P0/a: eval_runs/v5_df40/results_{P0,a}.csv.
t_dev V6L2: Youden trên DEV gộp (FFPP_dev ∪ DFF_val). Bootstrap 1.000 lần theo video, seed 20261001, Δ ghép cặp.

    ~/hoangan/.venv-test/bin/python tools/v6/v6l1_analysis.py --out ~/hoangan/eval_runs/v6/v6l2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v5"))
import step1_analysis as S  # noqa: E402

OOD = ["CDF", "DFDC", "DFDCP_val"]
IND = ["FFPP_test", "DFF_test"]
DF40 = ["stargan", "starganv2", "styleclip", "deepfacelab", "heygen", "CollabDiff", "whichfaceisreal", "MidJourney"]
TH = json.loads(Path("/home/aiotlab/hoangan/eval_runs/v5_step2a/thresholds.json").read_text())["t_dev"]
A30_THR = 0.457137
V6L1_DIR = Path("/home/aiotlab/hoangan/eval_runs/v6/v6l1")
V6L1_THR = json.loads((V6L1_DIR / "verdict.json").read_text())["thresholds"]["V6L1"]


def sc(path, col):
    r = pd.read_csv(path)
    r[col] = pd.to_numeric(r[col], errors="coerce")
    return r.drop_duplicates("image_path", keep="last").set_index("image_path")[col]


def delta(res, x, y, lvl):
    d = res["boot"][(x, "auc")] - res["boot"][(y, "auc")]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(d=res["point"][(x, "auc")] - res["point"][(y, "auc")], lo=float(lo), hi=float(hi))


def block(fr, sets, cols, thr, rows, per, refs):
    for ds in sets:
        g = fr[fr.dataset == ds]
        for lvl in ("frame", "video"):
            if lvl == "video" and g.video.nunique() == len(g):
                continue
            res = S.analyse(g, cols, {}, thr, lvl)
            e = per.setdefault(ds, {})
            for c in cols:
                e[f"{lvl}_auc_{c}"] = res["point"][(c, "auc")]
                for m in [k for (cc, k) in res["keys"] if cc == c]:
                    lo, hi = S.ci(res["boot"][(c, m)])
                    rows.append(dict(dataset=ds, level=lvl, col=c, metric=m, value=res["point"][(c, m)], lo=lo, hi=hi))
            for y in refs:
                for k, v in delta(res, "V6L2", y, lvl).items():
                    e[f"{lvl}_V6L2-{y}_{k}"] = v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args().out
    fr = pd.read_csv(o / "frames.csv")
    base = S.load().drop_duplicates("image_path").set_index("image_path")
    fr["V6L2"] = fr.image_path.map(sc(o / "results_V6L2.csv", "V3_fake"))
    fr["P0"], fr["a"] = fr.image_path.map(base.P0), fr.image_path.map(base.a)
    fr["A30"] = fr.image_path.map(sc("/home/aiotlab/hoangan/eval_runs/v5_a30/results_A30.csv", "V3_fake"))
    fr["V6L1"] = fr.image_path.map(sc(V6L1_DIR / "results_V6L1.csv", "V3_fake"))
    cols = ["V6L2", "P0", "a", "A30", "V6L1"]
    info = dict(frames=len(fr), missing=fr[cols].isna().sum().to_dict(),
                read_path=pd.read_csv(o / "results_V6L2.csv").V3_path.value_counts().to_dict())
    fr = fr.dropna(subset=cols)
    thr = {"V6L2": S.t_dev(fr[fr.dev], "V6L2"), "P0": TH["P0"], "a": TH["a"], "A30": A30_THR, "V6L1": V6L1_THR}
    rows, per = [], {}
    block(fr, OOD + IND + ["FFPP_dev", "DFF_val"], cols, thr, rows, per, ["a", "P0", "A30", "V6L1"])

    # §5 luật chính
    ge_a = [ds for ds in OOD if per[ds]["frame_V6L2-a_d"] >= 0]
    lo_pos = [ds for ds in OOD if per[ds]["frame_V6L2-a_lo"] > 0]
    ffpp_gap = per["FFPP_test"]["frame_V6L2-P0_d"]
    passed = len(ge_a) >= 2 and len(lo_pos) >= 1 and ffpp_gap >= -0.02
    not_worse_p0 = [ds for ds in OOD if per[ds]["frame_V6L2-P0_d"] >= 0]
    ver = dict(PASS=passed, ood_auc_ge_a=ge_a, ood_ci_lo_gt0_vs_a=lo_pos, ffpp_test_minus_P0=ffpp_gap,
               A3_allowed=len(not_worse_p0) >= 2, ood_not_worse_than_P0=not_worse_p0, thresholds=thr, info=info)

    # DF40 (lần dùng thứ hai; chỉ báo cáo)
    df40_rows, df40 = [], {}
    p = o / "results_V6L2_df40.csv"
    if p.exists():
        d = pd.read_csv(o / "jobs_df40.csv")
        d["V6L2"] = d.image_path.map(sc(p, "V3_fake"))
        d["P0"] = d.image_path.map(sc("/home/aiotlab/hoangan/eval_runs/v5_df40/results_P0.csv", "V3_fake"))
        d["V6L1"] = d.image_path.map(sc(V6L1_DIR / "results_V6L1_df40.csv", "V3_fake"))
        d["a"] = d.image_path.map(sc("/home/aiotlab/hoangan/eval_runs/v5_df40/results_a.csv", "a_fake"))
        ver["df40_missing"] = d[["V6L2", "P0", "a", "V6L1"]].isna().sum().to_dict()
        d = d.dropna(subset=["V6L2", "P0", "a", "V6L1"])
        block(d, [s for s in DF40 if s in set(d.dataset)], ["V6L2", "P0", "a", "V6L1"], thr, df40_rows, df40, ["a", "P0", "V6L1"])
        ver["df40_V6L2_ge_a"] = sum(df40[s]["frame_V6L2-a_d"] >= 0 for s in df40)
        ver["df40_V6L2_ge_P0"] = sum(df40[s]["frame_V6L2-P0_d"] >= 0 for s in df40)
        ver["df40_V6L2_ge_V6L1"] = sum(df40[s]["frame_V6L2-V6L1_d"] >= 0 for s in df40)
        ver["df40_n_sets"] = len(df40)
    ver["per_set"], ver["df40_per_set"] = per, df40
    (o / "verdict.json").write_text(json.dumps(ver, indent=1, default=str))
    pd.DataFrame(rows + df40_rows).to_csv(o / "metrics.csv", index=False)
    f = lambda x: f"{x * 100:.2f}"
    L = ["# V6-lite lần 2 (A3) (PREREG docs/PREREG_V6_LITE2.md)", "",
         f"t_dev V6L2 {thr['V6L2']:.6f}. Frame: {info}", "",
         f"**ĐẠT: {passed}** — AUC ≥ a ở {ge_a} (cần ≥ 2/3); cận dưới CI > 0 ở {lo_pos} (cần ≥ 1); "
         f"FFPP_test V6L2 − P0 = {f(ffpp_gap)} điểm (cần ≥ −2,00).",
         f"(Chỉ báo cáo) không tệ hơn P0 ở {not_worse_p0}.", "",
         "| Tập | AUC V6L2 | V6L1 | P0 | a | A30 | Δ V6L2−a [CI] | Δ V6L2−P0 [CI] | Δ V6L2−V6L1 [CI] |", "|---|---|---|---|---|---|---|---|---|"]
    for ds, e in per.items():
        L.append(f"| {ds} | {f(e['frame_auc_V6L2'])} | {f(e['frame_auc_V6L1'])} | {f(e['frame_auc_P0'])} | {f(e['frame_auc_a'])} | {f(e['frame_auc_A30'])} | "
                 f"{f(e['frame_V6L2-a_d'])} [{f(e['frame_V6L2-a_lo'])}, {f(e['frame_V6L2-a_hi'])}] | "
                 f"{f(e['frame_V6L2-P0_d'])} [{f(e['frame_V6L2-P0_lo'])}, {f(e['frame_V6L2-P0_hi'])}] | "
                 f"{f(e['frame_V6L2-V6L1_d'])} [{f(e['frame_V6L2-V6L1_lo'])}, {f(e['frame_V6L2-V6L1_hi'])}] |")
    if df40:
        L += ["", f"DF40 unknown (lần dùng thứ hai, chỉ báo cáo): V6L2 ≥ a ở {ver['df40_V6L2_ge_a']}/{len(df40)}, "
              f"≥ P0 ở {ver['df40_V6L2_ge_P0']}/{len(df40)}, ≥ V6L1 ở {ver['df40_V6L2_ge_V6L1']}/{len(df40)} tập (đếm từ bảng theo tên, trong code).", "",
              "| Tập DF40 | AUC V6L2 | V6L1 | P0 | a | Δ V6L2−a [CI] | Δ V6L2−P0 [CI] | Δ V6L2−V6L1 [CI] |", "|---|---|---|---|---|---|---|---|"]
        for ds, e in df40.items():
            L.append(f"| {ds} | {f(e['frame_auc_V6L2'])} | {f(e['frame_auc_V6L1'])} | {f(e['frame_auc_P0'])} | {f(e['frame_auc_a'])} | "
                     f"{f(e['frame_V6L2-a_d'])} [{f(e['frame_V6L2-a_lo'])}, {f(e['frame_V6L2-a_hi'])}] | "
                     f"{f(e['frame_V6L2-P0_d'])} [{f(e['frame_V6L2-P0_lo'])}, {f(e['frame_V6L2-P0_hi'])}] | "
                     f"{f(e['frame_V6L2-V6L1_d'])} [{f(e['frame_V6L2-V6L1_lo'])}, {f(e['frame_V6L2-V6L1_hi'])}] |")
    (o / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
