"""PREREG_V5_CONFIRM_DF40 §3–§5: H1 (L4 so với P0) và H2 (M4 so với M2) trên 8 tập DF40 "unknown".

Đầu vào eval_runs/v5_df40: scores.csv (df40_score_experts.py), results_P0.csv, results_OR.csv, results_a.csv
(r6_batched.py). Ngưỡng đọc chính xác từ v5_step1 / v5_step2a / v5_step2b_operating_points (không chọn lại).
Bootstrap: step1_analysis.analyse (1.000 lần theo đơn vị: ảnh cho tập ảnh đơn, video cho heygen/deepfacelab; seed 20261001).
H1/H2 dùng frame có đủ P0 và OR hợp lệ; a (tham khảo) báo trên phần frame có điểm a.
Phần "thăm dò (post-hoc)": AUC theo mức video; độ nhạy gom ảnh trùng SHA-256 thành một đơn vị.

    ~/hoangan/.venv-test/bin/python tools/v5/df40_analysis.py --out ~/hoangan/eval_runs/v5_df40
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step1_analysis as S  # noqa: E402

R = Path("/home/aiotlab/hoangan/eval_runs")
SETS = ["stargan", "starganv2", "styleclip", "whichfaceisreal", "MidJourney", "CollabDiff", "heygen", "deepfacelab"]
VIDEO_SETS = {"heygen", "deepfacelab"}
COLS = ["L4", "P0", "M4", "M2", "B", "a"]
NEED = 6  # ≥ 6/8


def thresholds():
    s1 = json.loads((R / "v5_step1/thresholds.json").read_text())["t_dev"]
    s2 = json.loads((R / "v5_step2a/thresholds.json").read_text())["t_dev"]
    op = json.loads((R / "v5_step2b_operating_points/thresholds.json").read_text())["thresholds"]["FPR5"]
    tdev = dict(L4=s2["L4"], P0=s2["P0"], M4=s1["M4"], M2=s1["M2"], B=s1["M1"], a=s2["a"])
    assert abs(s1["P0"] - s2["P0"]) < 1e-12 and abs(s1["a"] - s2["a"]) < 1e-12
    return tdev, dict(L4=op["L4"], P0=op["P0"], M4=op["M4"], M2=op["M2"], a=op["a"])


def read_llava(f, col):
    r = pd.read_csv(f)
    r[col] = pd.to_numeric(r[col], errors="coerce")
    return r.drop_duplicates("image_path", keep="last").set_index("image_path")[col]


def load(o):
    s = pd.read_csv(o / "scores.csv")
    s["P0_fake"] = s.crop_path.map(read_llava(o / "results_P0.csv", "V3_fake"))
    orr = read_llava(o / "results_OR.csv", "V3_fake")
    s["OR_fake"] = np.where(s.P0_expert == "blending", s.P0_fake, s.crop_path.map(orr))
    s["a"] = s.crop_path.map(read_llava(o / "results_a.csv", "a_fake")) if (o / "results_a.csv").exists() else np.nan
    s["L4"], s["P0"] = (s.P0_fake + s.OR_fake) / 2, s.P0_fake
    s["M2"], s["B"] = s.P0_cal, s.c_blending
    s["M4"] = (s.B + s.M2) / 2
    return s


def boot_delta(r, x, y, m):
    d = r["boot"][(x, m)] - r["boot"][(y, m)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return r["point"][(x, m)] - r["point"][(y, m)], float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    o = a.out
    tdev, fpr5 = thresholds()
    s = load(o)
    ok = s.P0_fake.notna() & s.OR_fake.notna()
    rep = dict(frames=int(len(s)), frames_h=int(ok.sum()), missing_P0=int(s.P0_fake.isna().sum()),
               missing_OR=int(s.OR_fake.isna().sum()), missing_a=int(s.a.isna().sum()), thresholds_tdev=tdev,
               thresholds_fpr5=fpr5)
    h = s[ok]
    rows, per = [], {}
    for ds in SETS:
        g = h[h.dataset == ds]
        main_cols = [c for c in COLS if c != "a"]
        r = S.analyse(g, main_cols, {}, tdev, "frame")
        ga = g[g.a.notna()]
        ra = S.analyse(ga, ["a", "P0"], {}, tdev, "frame") if len(ga) and ga.label.nunique() == 2 else None
        e = dict(n=int(len(g)), n_fake=int(g.label.sum()), n_real=int((g.label == 0).sum()), units=r["videos"],
                 n_a=int(len(ga)))
        for x, y, k in (("L4", "P0", "H1"), ("M4", "M2", "H2")):
            e[f"{k}_dauc"], e[f"{k}_dauc_lo"], e[f"{k}_dauc_hi"] = boot_delta(r, x, y, "auc")
            e[f"{k}_dfnr"] = r["point"][(x, "fnr_tdev")] - r["point"][(y, "fnr_tdev")]
        pos = g.label == 1
        fnr5 = {c: float((g.loc[pos, c] < fpr5[c]).mean()) for c in ("L4", "P0")}
        fpr5_obs = {c: float((g.loc[~pos, c] >= fpr5[c]).mean()) for c in ("L4", "P0")}
        e["K4_fnr_L4"], e["K4_fnr_P0"], e["K4_fpr_L4"], e["K4_fpr_P0"] = fnr5["L4"], fnr5["P0"], fpr5_obs["L4"], fpr5_obs["P0"]
        for c in main_cols:
            for m in ("auc", "fnr_tdev", "fpr_tdev"):
                lo, hi = S.ci(r["boot"][(c, m)])
                rows.append(dict(dataset=ds, col=c, metric=m, value=r["point"][(c, m)], lo=lo, hi=hi, n=len(g), subset="H"))
        if ra:
            for c in ("a", "P0"):
                for m in ("auc", "fnr_tdev", "fpr_tdev"):
                    lo, hi = S.ci(ra["boot"][(c, m)])
                    rows.append(dict(dataset=ds, col=c, metric=m, value=ra["point"][(c, m)], lo=lo, hi=hi, n=len(ga), subset="a"))
        # thăm dò (post-hoc)
        if ds in VIDEO_SETS:
            rv = S.analyse(g, main_cols, {}, tdev, "video")
            for x, y, k in (("L4", "P0", "H1"), ("M4", "M2", "H2")):
                e[f"posthoc_video_{k}_dauc"], e[f"posthoc_video_{k}_lo"], e[f"posthoc_video_{k}_hi"] = boot_delta(rv, x, y, "auc")
        if (o / "sample_sha256.csv").exists():
            sh = pd.read_csv(o / "sample_sha256.csv").set_index("image_path").sha256
            gs = g.assign(video=g.video.where(g.dataset.isin(VIDEO_SETS), g.image_path.map(sh)))
            if gs.video.nunique() < g.video.nunique():
                rs = S.analyse(gs, main_cols, {}, tdev, "frame")
                for x, y, k in (("L4", "P0", "H1"), ("M4", "M2", "H2")):
                    e[f"posthoc_sha_{k}_dauc"], e[f"posthoc_sha_{k}_lo"], e[f"posthoc_sha_{k}_hi"] = boot_delta(rs, x, y, "auc")
                e["posthoc_sha_units"] = int(gs.video.nunique())
        per[ds] = e
        print(ds, {k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()}, flush=True)

    s1 = json.loads((R / "v5_step1/verdict.json").read_text())["methods"]["M4"]
    s2 = json.loads((R / "v5_step2a/verdict.json").read_text())
    k1 = [ds for ds in SETS if per[ds]["H1_dauc"] >= 0.02 and per[ds]["H1_dauc_lo"] > 0]
    k3 = [ds for ds in SETS if per[ds]["H1_dfnr"] > 0.01]
    k4 = [ds for ds in SETS if per[ds]["K4_fnr_L4"] <= per[ds]["K4_fnr_P0"] + 0.05]
    c1 = [ds for ds in SETS if per[ds]["H2_dauc"] >= 0.02 and per[ds]["H2_dauc_lo"] > 0]
    c1neg = [ds for ds in SETS if per[ds]["H2_dauc"] < 0]
    c4 = [ds for ds in SETS if per[ds]["H2_dfnr"] > 0.01]
    H1 = dict(K1=len(k1) >= NEED, K1_sets=k1, K2=bool(s2["K2"]), K2_delta_dff_pp=s2["K2_delta_dff_pp"],
              K3=not k3, K3_fail_sets=k3, K4=len(k4) >= NEED, K4_sets=k4)
    H1["DAT"] = all(H1[k] for k in ("K1", "K2", "K3", "K4"))
    H2 = dict(C1=len(c1) >= NEED and not c1neg, C1_sets=c1, C1_negative_sets=c1neg, C2=bool(s1["C2"]),
              C2_delta_dff_pp=s1["C2_delta_dff_pp"], C3=bool(s1["C3"]), C3_delta_ffpp_pp=s1["C3_delta_ffpp_pp"],
              C4=not c4, C4_fail_sets=c4)
    H2["DAT"] = all(H2[k] for k in ("C1", "C2", "C3", "C4"))
    ver = dict(H1=H1, H2=H2, per_set=per, info=rep)
    (o / "verdict.json").write_text(json.dumps(ver, indent=1))
    pd.DataFrame(rows).to_csv(o / "metrics.csv", index=False)
    h[["dataset", "label", "video", "image_path", "crop_path", "P0_expert", "router_conf"] + COLS].to_csv(o / "systems.csv", index=False)

    p = lambda x: f"{x * 100:.2f}"
    m = pd.DataFrame(rows)
    L = ["# DF40 unknown: kết quả theo PREREG_V5_CONFIRM_DF40", "",
         f"Frame: {rep['frames']} (dùng cho H1/H2 {rep['frames_h']}; thiếu P0 {rep['missing_P0']}, thiếu OR {rep['missing_OR']}, thiếu a {rep['missing_a']}).", "",
         f"**H1 (L4 vs P0): {'ĐẠT' if H1['DAT'] else 'KHÔNG ĐẠT'}**: K1 {len(k1)}/8 {'✓' if H1['K1'] else '✗'}, K2 {'✓' if H1['K2'] else '✗'} ({H1['K2_delta_dff_pp']:.2f}), "
         f"K3 {'✓' if H1['K3'] else '✗ ' + ','.join(k3)}, K4 {len(k4)}/8 {'✓' if H1['K4'] else '✗'}", "",
         f"**H2 (M4 vs M2): {'ĐẠT' if H2['DAT'] else 'KHÔNG ĐẠT'}**: C1 {len(c1)}/8, âm: {c1neg or 'không'} {'✓' if H2['C1'] else '✗'}, C2 {'✓' if H2['C2'] else '✗'}, "
         f"C3 {'✓' if H2['C3'] else '✗'}, C4 {'✓' if H2['C4'] else '✗ ' + ','.join(c4)}", "",
         "## AUC frame (%, CI95)", "", "| Tập | n (giả/thật) | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 2) + "|"]
    for ds in SETS:
        cells = []
        for c in COLS:
            x = m[(m.dataset == ds) & (m.col == c) & (m.metric == "auc") & (m.subset == ("a" if c == "a" else "H"))]
            cells.append("—" if x.empty else f"{p(x.value.iloc[0])} [{p(x.lo.iloc[0])}, {p(x.hi.iloc[0])}]")
        L.append(f"| {ds} | {per[ds]['n_fake']}/{per[ds]['n_real']} | " + " | ".join(cells) + " |")
    L += ["", "## Tiêu chí theo tập (điểm %)", "",
          "| Tập | ΔAUC L4−P0 [CI] | ΔFNR L4−P0 @t_dev | FNR@FPR5 L4 / P0 | ΔAUC M4−M2 [CI] | ΔFNR M4−M2 @t_dev |", "|---|---|---|---|---|---|"]
    for ds in SETS:
        e = per[ds]
        L.append(f"| {ds} | {p(e['H1_dauc'])} [{p(e['H1_dauc_lo'])}, {p(e['H1_dauc_hi'])}] | {p(e['H1_dfnr'])} | "
                 f"{p(e['K4_fnr_L4'])} / {p(e['K4_fnr_P0'])} | {p(e['H2_dauc'])} [{p(e['H2_dauc_lo'])}, {p(e['H2_dauc_hi'])}] | {p(e['H2_dfnr'])} |")
    L += ["", "## FNR / FPR tại t_dev (%)", "", "| Tập | " + " | ".join(f"{c} FNR/FPR" for c in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for ds in SETS:
        cells = []
        for c in COLS:
            sub = "a" if c == "a" else "H"
            f = m[(m.dataset == ds) & (m.col == c) & (m.metric == "fnr_tdev") & (m.subset == sub)]
            q = m[(m.dataset == ds) & (m.col == c) & (m.metric == "fpr_tdev") & (m.subset == sub)]
            cells.append("—" if f.empty else f"{p(f.value.iloc[0])} / {p(q.value.iloc[0])}")
        L.append(f"| {ds} | " + " | ".join(cells) + " |")
    L += ["", "## Thăm dò (post-hoc, không thuộc tiêu chí)", ""]
    for ds in SETS:
        e = per[ds]
        if "posthoc_video_H1_dauc" in e:
            L.append(f"- {ds} AUC mức video: ΔL4−P0 {p(e['posthoc_video_H1_dauc'])} [{p(e['posthoc_video_H1_lo'])}, {p(e['posthoc_video_H1_hi'])}], "
                     f"ΔM4−M2 {p(e['posthoc_video_H2_dauc'])} [{p(e['posthoc_video_H2_lo'])}, {p(e['posthoc_video_H2_hi'])}]")
        if "posthoc_sha_H1_dauc" in e:
            L.append(f"- {ds} gom ảnh trùng SHA-256 ({e['posthoc_sha_units']} đơn vị / {e['n']} ảnh): CI ΔL4−P0 [{p(e['posthoc_sha_H1_lo'])}, {p(e['posthoc_sha_H1_hi'])}], "
                     f"CI ΔM4−M2 [{p(e['posthoc_sha_H2_lo'])}, {p(e['posthoc_sha_H2_hi'])}]")
    (o / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
