"""V5 STD1 analysis (docs/PREREG_V5_STD1.md §5–7), CPU.

Systems: B = cal_std(blending), M2std = cal_std(expert chosen by Router std), M4std = (B + M2std)/2;
references a (X2DFD original re-run, E2/R6) and P0 (V3 deployed), from step1_analysis.load().
t_dev of the std systems: Youden on DEV = FFPP_dev only; a/P0 keep the E2 t_dev. Metrics/bootstrap =
step1_analysis.analyse (1000 video resamples, seed 20261001). Verdict = PREREG §7.

    ~/hoangan/.venv-test/bin/python tools/v5/std1_analysis.py --dir ~/hoangan/eval_runs/v5_std1
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step1_analysis as S  # noqa: E402

EXPERTS = S.EXPERTS
OOD, IND, INS = ["CDF", "DFDC", "DFDCP_val"], ["FFPP_test"], ["FFPP_dev"]
COLS = ["M4std", "B", "M2std", "a", "P0"]


def build(d):
    df = S.load()
    df = df[df.dataset.isin(OOD + IND + INS)].copy()
    top = pd.read_csv(d / "router_std_top1.csv").set_index("image_path").std_expert
    df["std_expert"] = df.image_path.map(top)
    assert df.std_expert.notna().all()
    cal = joblib.load(d / "calibrators_std.joblib")["experts"]
    for e in EXPERTS:
        df[f"s_{e}"] = np.clip(cal[e].predict(df[f"score_{e}"].to_numpy(float)), S.CLIP, 1 - S.CLIP)
    df["B"] = df.s_blending
    df["M2std"] = np.choose(df.std_expert.map(EXPERTS.index).to_numpy(), [df[f"s_{e}"].to_numpy() for e in EXPERTS])
    df["M4std"] = (df.B + df.M2std) / 2
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    a = ap.parse_args()
    df = build(a.dir)
    dev = df[df.dataset == "FFPP_dev"]
    thr = {c: S.t_dev(dev, c) for c in ["M4std", "B", "M2std"]}
    thr.update(S.E2_TDEV)
    rows = []
    for ds in OOD + IND + INS:
        g = df[df.dataset == ds]
        for level in ("frame", "video"):
            rows += S.rows_for(ds, level, S.analyse(g, COLS, {}, thr, level), COLS, ["a"], "std1")
    res = pd.DataFrame(rows)
    res.to_csv(a.dir / "systems.csv", index=False)
    auc = res[(res.metric == "auc") & (res.level == "frame") & (res.col == "M4std")].set_index("dataset")
    c1 = {ds: bool(auc.d_vs_a[ds] >= 0 and auc.d_vs_a_lo[ds] > 0) for ds in OOD}
    c2 = bool(auc.d_vs_a["FFPP_test"] >= -0.02)
    n_need = int(np.ceil(2 * len(OOD) / 3))
    ver = dict(cond1_per_ood_set=c1, cond1=sum(c1.values()) >= n_need, cond1_needed=n_need,
               cond2_ffpp_test_delta=float(auc.d_vs_a["FFPP_test"]), cond2=c2,
               verdict="ĐẠT" if (sum(c1.values()) >= n_need and c2) else "KHÔNG ĐẠT",
               note="M4std là điểm expert (không qua LLaVA) ⇒ so với a chỉ định hướng; test đã xem ⇒ định hướng",
               thresholds=thr)
    (a.dir / "verdict.json").write_text(json.dumps(ver, indent=1, ensure_ascii=False))
    dist = (df.groupby("dataset").std_expert.value_counts(normalize=True).unstack(fill_value=0) * 100).round(1)
    dist0 = (df.groupby("dataset").P0_expert.value_counts(normalize=True).unstack(fill_value=0) * 100).round(1)
    L = ["# V5 STD1 — bảng phụ giao thức chuẩn (định hướng)", "",
         f"Kết luận theo PREREG §7: **{ver['verdict']}** (đk1 {sum(c1.values())}/{len(OOD)} tập ngoài miền, cần ≥ {n_need}; "
         f"đk2 FFPP_test Δ = {ver['cond2_ffpp_test_delta'] * 100:+.2f} điểm, cần ≥ −2,0).", "",
         "Ngưỡng t_dev: " + ", ".join(f"{k} {v:.6f}" for k, v in thr.items()), ""]
    for level in ("frame", "video"):
        L += [f"## AUC {level} (CI95; Δ so a, CI95 ghép cặp theo video)", "",
              "| Tập | " + " | ".join(COLS) + " | Δ M4std − a [CI] |", "|---" * (len(COLS) + 2) + "|"]
        for ds in OOD + IND + INS:
            r = res[(res.dataset == ds) & (res.level == level) & (res.metric == "auc")].set_index("col")
            cells = [f"{r.value[c]:.3f} [{r.ci_lo[c]:.3f}, {r.ci_hi[c]:.3f}]" for c in COLS]
            dd = r.loc["M4std"]
            L.append(f"| {ds}{' (trong mẫu)' if ds in INS else ''} | " + " | ".join(cells) +
                     f" | {dd.d_vs_a * 100:+.2f} [{dd.d_vs_a_lo * 100:+.2f}, {dd.d_vs_a_hi * 100:+.2f}] |")
        L.append("")
    L += ["## FNR / FPR tại t_dev (mức frame, %)", "", "| Tập | " + " | ".join(f"{c} FNR/FPR" for c in COLS) + " |",
          "|---" * (len(COLS) + 1) + "|"]
    for ds in OOD + IND + INS:
        r = res[(res.dataset == ds) & (res.level == "frame")].set_index(["col", "metric"]).value
        L.append(f"| {ds} | " + " | ".join(f"{r[(c, 'fnr_tdev')] * 100:.1f} / {r[(c, 'fpr_tdev')] * 100:.1f}" for c in COLS) + " |")
    L += ["", "## Phân bố nhánh Router std (% frame) so với Router V3 (P0)", "",
          "| Tập | " + " | ".join(f"std {e} / V3 {e}" for e in EXPERTS) + " |", "|---" * 5 + "|"]
    for ds in OOD + IND + INS:
        L.append(f"| {ds} | " + " | ".join(f"{dist.loc[ds].get(e, 0):.1f} / {dist0.loc[ds].get(e, 0):.1f}" for e in EXPERTS) + " |")
    (a.dir / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
