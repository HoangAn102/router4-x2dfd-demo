"""V6 3a (THĂM DÒ, post-hoc): chẩn đoán DF40 unknown theo tên tập và nhóm giả mạo.

- AUC frame (CI95 bootstrap theo đơn vị, seed 20261001) của từng expert calibrated (c_*), M2, P0, a, L4, M4.
- Tỉ lệ Router V3 chọn mỗi expert, theo tập và lớp; AUC của expert được chọn trên phần frame nó được chọn.
- Nhóm (README DF40, bản ghi 08/11): đổi mặt = deepfacelab; đổi biểu cảm = heygen;
  tạo nguyên mặt = MidJourney, whichfaceisreal; chỉnh sửa = CollabDiff, stargan, starganv2, styleclip.

    ~/hoangan/.venv-test/bin/python tools/v6/df40_diagnose.py --df40 ~/hoangan/eval_runs/v5_df40 --out ~/hoangan/eval_runs/v6/diag_df40
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v5"))
import step1_analysis as S  # noqa: E402

GROUP = {"deepfacelab": "đổi mặt", "heygen": "đổi biểu cảm", "MidJourney": "tạo nguyên mặt",
         "whichfaceisreal": "tạo nguyên mặt", "CollabDiff": "chỉnh sửa", "stargan": "chỉnh sửa",
         "starganv2": "chỉnh sửa", "styleclip": "chỉnh sửa"}
EXPERTS = ["blending", "diffusion", "frequency", "texture"]


def md(df):
    """DataFrame -> markdown table (no tabulate dependency)."""
    df = df.reset_index()
    out = ["| " + " | ".join(map(str, df.columns)) + " |", "|---" * len(df.columns) + "|"]
    out += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--df40", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    s = pd.read_csv(a.df40 / "scores.csv")
    sy = pd.read_csv(a.df40 / "systems.csv")[["crop_path", "L4", "P0", "M4", "M2", "a"]]
    s = s.merge(sy, on="crop_path")
    cols = [f"c_{e}" for e in EXPERTS] + ["M2", "M4", "P0", "L4", "a"]
    thr = {c: 0.5 for c in cols}
    rows = []
    for ds, g in s.groupby("dataset"):
        r = S.analyse(g, cols, {}, thr, "frame")
        for c in cols:
            lo, hi = S.ci(r["boot"][(c, "auc")])
            rows.append(dict(dataset=ds, group=GROUP[ds], col=c, auc=r["point"][(c, "auc")], lo=lo, hi=hi))
    auc = pd.DataFrame(rows)
    auc.to_csv(a.out / "auc_by_set.csv", index=False)
    piv = auc.pivot(index="dataset", columns="col", values="auc")[cols] * 100
    piv.insert(0, "nhóm", [GROUP[d] for d in piv.index])
    piv = piv.sort_values(["nhóm"]).round(1)
    # Router
    rt = pd.crosstab([s.dataset, s.label], s.P0_expert, normalize="index").mul(100).round(1)
    rt_all = pd.crosstab(s.dataset, s.P0_expert, normalize="index").mul(100).round(1)
    # AUC of the selected expert on its own routed subset
    sub = []
    for (ds, e), g in s.groupby(["dataset", "P0_expert"]):
        n1, n0 = int(g.label.sum()), int((g.label == 0).sum())
        au = roc_auc_score(g.label, g[f"c_{e}"]) * 100 if n1 and n0 else np.nan
        sub.append(dict(dataset=ds, expert=e, n=len(g), n_fake=n1, n_real=n0, auc_on_routed=round(au, 1)))
    sub = pd.DataFrame(sub)
    sub.to_csv(a.out / "routed_subset_auc.csv", index=False)
    # group means
    gm = auc.groupby(["group", "col"]).auc.mean().unstack()[cols].mul(100).round(1)
    L = ["# V6 3a — chẩn đoán DF40 unknown (THĂM DÒ, post-hoc)", "",
         "## AUC frame (%) theo tên tập, xếp theo nhóm giả mạo (c_* = expert calibrated đứng riêng)", "",
         md(piv), "", "## Trung bình theo nhóm (trung bình các tập trong nhóm)", "", md(gm), "",
         "## Router V3 chọn expert (% frame mỗi tập)", "", md(rt_all), "",
         "## Router theo lớp (% frame; label 0 = thật, 1 = giả)", "", md(rt), "",
         "## AUC của expert được chọn trên phần frame Router gửi cho nó", "",
         md(sub.pivot(index="dataset", columns="expert", values="auc_on_routed")), "",
         "CI95 từng ô: `auc_by_set.csv`."]
    (a.out / "diag.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
