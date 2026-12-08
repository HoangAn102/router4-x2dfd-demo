"""V5 bước 1 (docs/PREREG_V5_STEP1.md, commit 0c0bd3a): phân tích trên điểm có sẵn, chỉ CPU, không train.

(a) phân bố expert Router V3 theo tập × nhãn
(b) hệ LLaVA a / V3-P0 / V3-P1 / ORACLE: AUC frame+video, FNR/FPR @ t_dev (Youden trên DEV) và @0.5
(c) ghép điểm expert calibrated V3: M1 B, M2 R (mốc), M3 max, M4 mean(B,R), M5 mean 4, M6 LR(B,R), M7 LR(4)
Bootstrap 1.000 lần theo video, giao thức tools/v3/e2_stats.py (rng mới seed 20261001 cho mỗi (tập, mức)).

    ~/hoangan/.venv-test/bin/python tools/v5/step1_analysis.py --out ~/hoangan/eval_runs/v5_step1
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

H = Path("/home/aiotlab/hoangan")
E2 = H / "eval_runs/root_fix/e2"
R6 = H / "eval_runs/root_fix/r6_full"
CAL = H / "outputs/ROUTER4_V3_20261030/01_calibrators/calibrators_V3.joblib"
INPUTS = [E2 / "frames_e2.csv", E2 / "ffpp_test/frames_e2.csv", R6 / "results_a.csv", E2 / "results_a.csv",
          R6 / "results_V3.csv", E2 / "results_P0.csv", E2 / "results_P1.csv", E2 / "results_OR.csv", CAL]
EXPERTS = ["blending", "diffusion", "frequency", "texture"]
SEED, REPS = 20261001, 1000
OOD, IND, DEV = ["CDF", "DFDC", "DFDCP_val"], ["FFPP_test", "DFF_test"], ["FFPP_dev", "DFF_val"]
SETS = OOD + IND + DEV
SYSTEMS = ["a", "P0", "P1", "OR"]
METHODS = ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]
MNAME = {"M1": "chỉ Blending", "M2": "chỉ Router P0", "M3": "max(B,R)", "M4": "trung bình(B,R)",
         "M5": "trung bình 4", "M6": "logistic(B,R)", "M7": "logistic(4)"}
PRIORITY = ["M3", "M4", "M5", "M6", "M7"]  # PREREG §4: đơn giản trước
E2_TDEV = {"a": 0.90598983, "P0": 0.4610168}
CLIP = 1e-5


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def scores(path, col):
    return pd.read_csv(path).drop_duplicates("image_path").set_index("image_path")[col]


def load():
    """Như tools/v3/e2_report.py::load; FFPP_test: a, P0 từ R6; P1/OR chưa chấm (NaN)."""
    main = pd.read_csv(E2 / "frames_e2.csv")
    ff = pd.read_csv(E2 / "ffpp_test/frames_e2.csv")
    assert ff.dataset.unique().tolist() == ["FFPP_test"] and not ff.dev.any()
    df = pd.concat([main, ff], ignore_index=True)
    assert not df.image_path.duplicated().any(), "image_path trùng giữa các tập"
    assert set(df.dataset) == set(SETS) and set(df[df.dev].dataset) == set(DEV)
    a = pd.concat([scores(R6 / "results_a.csv", "a_fake"), scores(E2 / "results_a.csv", "a_fake")])
    p0 = pd.concat([scores(R6 / "results_V3.csv", "V3_fake"), scores(E2 / "results_P0.csv", "V3_fake")])
    df["a"] = df.image_path.map(a[~a.index.duplicated()])
    df["P0"] = df.image_path.map(p0[~p0.index.duplicated()])
    ffm = df.dataset == "FFPP_test"
    for s in ("P1", "OR"):
        ch = scores(E2 / f"results_{s}.csv", "V3_fake")
        df[s] = df.image_path.map(ch).where(df[f"{s}_expert"] != df.P0_expert, df.P0)
        df.loc[ffm, s] = np.nan
    miss = df[~ffm][SYSTEMS].isna().sum()
    assert miss.sum() == 0 and df[ffm][["a", "P0"]].isna().sum().sum() == 0, miss
    return df


def add_methods(df):
    cal = joblib.load(CAL)["experts"]
    for e in EXPERTS:
        df[f"c_{e}"] = cal[e].predict(df[f"score_{e}"].to_numpy(float))
    r = np.choose(df.P0_expert.map(EXPERTS.index).to_numpy(), [df[f"c_{e}"].to_numpy() for e in EXPERTS])
    err = float(np.abs(r - df.P0_cal.to_numpy()).max())
    assert err < 1e-9, err
    C = [f"c_{e}" for e in EXPERTS]
    df["M1"], df["M2"] = df.c_blending, r
    df["M3"] = np.maximum(df.M1, df.M2)
    df["M4"] = (df.M1 + df.M2) / 2
    df["M5"] = df[C].mean(axis=1)
    dev = df.dev.to_numpy(bool)
    y = df.label.to_numpy(int)
    # trọng số: mỗi tập DEV tổng bằng nhau, chuẩn hoá trung bình 1 (tổng = số dòng DEV)
    n_ds = df[dev].dataset.map(df[dev].dataset.value_counts())
    w = (1.0 / n_ds.to_numpy()) * dev.sum() / len(DEV)
    coef = {}
    for m, feats in (("M6", ["M1", "M2"]), ("M7", C)):
        X = np.log(np.clip(df[feats].to_numpy(float), CLIP, 1 - CLIP) /
                   (1 - np.clip(df[feats].to_numpy(float), CLIP, 1 - CLIP)))
        sc = StandardScaler().fit(X[dev])
        lr = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000)
        lr.fit(sc.transform(X[dev]), y[dev], sample_weight=w)
        df[m] = lr.predict_proba(sc.transform(X))[:, 1]
        coef[m] = dict(features=["logit(" + f + ")" for f in feats], scaler_mean=sc.mean_.tolist(),
                       scaler_scale=sc.scale_.tolist(), coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]),
                       n_iter=int(lr.n_iter_[0]),
                       dev_weight_per_dataset={k: float(w[(df[dev].dataset == k).to_numpy()].sum()) for k in DEV})
    return df, coef, err


def t_dev(dev, col):
    fpr, tpr, thr = roc_curve(dev.label.to_numpy(int), dev[col].to_numpy(float))
    return float(min(max(thr[int(np.argmax(tpr - fpr))], 0.0), 1.0))


def analyse(g, cols, thr05, thr, level, reps=REPS):
    """Một (tập, mức): giá trị điểm + mảng bootstrap cho mỗi (cột, chỉ số). Cùng multiplicity cho mọi cột."""
    groups = sorted(set(g.video))
    gid = g.video.map({v: i for i, v in enumerate(groups)}).to_numpy()
    nv, counts = len(groups), np.bincount(g.video.map({v: i for i, v in enumerate(groups)}).to_numpy())
    y = g.label.to_numpy(int)
    if level == "video":
        yv = np.zeros(nv, int)
        yv[gid] = y
        assert np.array_equal(y, yv[gid])
        S = {c: np.bincount(gid, weights=g[c].to_numpy(float)) / counts for c in cols}
        yy = yv
    else:
        S = {c: g[c].to_numpy(float) for c in cols}
        yy = y
    prep = {}
    for c in cols:
        o = np.argsort(S[c], kind="stable")
        st = np.r_[0, np.flatnonzero(np.diff(S[c][o])) + 1]
        prep[c] = (o, st, yy[o])
    pos, neg = yy == 1, yy == 0
    preds = {}
    if level == "frame":
        for c in cols:
            preds[(c, "fnr_tdev")] = pos & (S[c] < thr[c])
            preds[(c, "fpr_tdev")] = neg & (S[c] >= thr[c])
            if c in thr05:
                preds[(c, "fnr_05")] = pos & (S[c] < 0.5)
                preds[(c, "fpr_05")] = neg & (S[c] >= 0.5)
    keys = [(c, "auc") for c in cols] + list(preds)

    def metrics(w):
        P, N = float(w[pos].sum()), float(w[neg].sum())
        if P == 0 or N == 0:
            return None
        out = []
        for c in cols:
            o, st, yo = prep[c]
            wo = w[o]
            p = np.add.reduceat(wo * yo, st)
            n = np.add.reduceat(wo * (1 - yo), st)
            out.append(float(np.dot(p, np.cumsum(n) - .5 * n) / (P * N)))
        for (c, m), k in preds.items():
            out.append(float(w[k].sum()) / (P if m.startswith("fnr") else N))
        return out

    point = dict(zip(keys, metrics(np.ones(len(yy)))))
    rng, boot = np.random.default_rng(SEED), []
    for _ in range(reps):
        mult = np.bincount(rng.integers(0, nv, nv), minlength=nv)
        r = metrics((mult[gid] if level == "frame" else mult).astype(float))
        if r is not None:
            boot.append(r)
    boot = np.array(boot)
    return dict(keys=keys, point=point, boot={k: boot[:, i] for i, k in enumerate(keys)}, n=len(yy), videos=nv,
                valid=len(boot))


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def rows_for(ds, level, res, cols, refs, family):
    out = []
    metrics = sorted({m for _, m in res["keys"]})
    for c in cols:
        for m in metrics:
            if (c, m) not in res["point"]:
                continue
            v, b = res["point"][(c, m)], res["boot"][(c, m)]
            row = dict(dataset=ds, level=level, family=family, col=c, metric=m, value=v, ci_lo=ci(b)[0],
                       ci_hi=ci(b)[1], n=res["n"], videos=res["videos"], bootstrap_valid=res["valid"])
            for ref in refs:
                if (ref, m) in res["point"] and ref != c:
                    d = res["boot"][(c, m)] - res["boot"][(ref, m)]
                    row[f"d_vs_{ref}"] = v - res["point"][(ref, m)]
                    row[f"d_vs_{ref}_lo"], row[f"d_vs_{ref}_hi"] = ci(d)
            out.append(row)
    return out


def router_dist(df):
    rows = []
    for ds in SETS:
        g0 = df[df.dataset == ds]
        for lab, g in (("all", g0), ("real", g0[g0.label == 0]), ("fake", g0[g0.label == 1])):
            r = dict(dataset=ds, label=lab, n=len(g))
            for e in EXPERTS:
                r[f"frac_{e}"] = float((g.P0_expert == e).mean())
            r["conf_median"] = float(g.router_conf.median())
            r["frac_conf_lt_030"] = float((g.router_conf < 0.30).mean())
            r["frac_P1_changed"] = float((g.P1_expert != g.P0_expert).mean())
            rows.append(r)
    return pd.DataFrame(rows)


def verdict(cr):
    f = cr[(cr.level == "frame") & (cr.family == "combo")].set_index(["dataset", "col", "metric"])
    out = {}
    for m in PRIORITY:
        d = {ds: 100 * f.loc[(ds, m, "auc"), "d_vs_M2"] for ds in OOD}
        lo = {ds: 100 * f.loc[(ds, m, "auc"), "d_vs_M2_lo"] for ds in OOD}
        n_ok = sum(d[ds] >= 2.0 and lo[ds] > 0 for ds in OOD)
        c1 = n_ok >= 2 and all(d[ds] >= 0 for ds in OOD)
        c2 = 100 * f.loc[("DFF_test", m, "auc"), "d_vs_M2"]
        c3 = 100 * f.loc[("FFPP_test", m, "auc"), "d_vs_M2"]
        dfnr = {ds: 100 * f.loc[(ds, m, "fnr_tdev"), "d_vs_M2"] for ds in OOD}
        c4 = all(dfnr[ds] <= 1.0 for ds in OOD)
        out[m] = dict(name=MNAME[m], C1=bool(c1), C1_delta_auc_pp=d, C1_ci_lo_pp=lo, C1_n_sets_ok=int(n_ok),
                      C2=bool(c2 >= -2.0), C2_delta_dff_pp=c2, C3=bool(c3 >= -2.0), C3_delta_ffpp_pp=c3,
                      C4=bool(c4), C4_delta_fnr_pp=dfnr)
        out[m]["DAT"] = bool(c1 and c2 >= -2.0 and c3 >= -2.0 and c4)
    passed = [m for m in PRIORITY if out[m]["DAT"]]
    return dict(methods=out, passed=passed, chosen=passed[0] if passed else None,
                conclusion="đáng làm tiếp" if passed else "không đáng làm tiếp theo hướng ghép điểm")


def fmt(r, k="value", pct=False):
    s = 100 if pct else 1
    d = 1 if pct else 3
    return f"{s * r[k]:.{d}f}"


def tables(router, cr, thr, ver, coef):
    L = ["# V5 bước 1: kết quả (PREREG docs/PREREG_V5_STEP1.md, commit 0c0bd3a)", ""]
    L += ["## (a) Router V3 chọn expert (theo PREREG, mô tả)", "",
          "| Tập | Nhãn | n | blending | diffusion | frequency | texture | conf trung vị | conf<0,30 | P1 đổi |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in router.itertuples():
        L.append(f"|{r.dataset}|{r.label}|{r.n}|{100 * r.frac_blending:.1f}%|{100 * r.frac_diffusion:.1f}%|"
                 f"{100 * r.frac_frequency:.1f}%|{100 * r.frac_texture:.1f}%|{r.conf_median:.3f}|"
                 f"{100 * r.frac_conf_lt_030:.1f}%|{100 * r.frac_P1_changed:.1f}%|")
    idx = cr.set_index(["dataset", "level", "col", "metric"])

    def cell(ds, lv, c, m, pct=False, delta=None):
        if (ds, lv, c, m) not in idx.index:
            return "—"
        r = idx.loc[(ds, lv, c, m)]
        s, dd = (100, 1) if pct else (1, 3)
        txt = f"{s * r.value:.{dd}f} [{s * r.ci_lo:.{dd}f}, {s * r.ci_hi:.{dd}f}]"
        if delta and f"d_vs_{delta}" in r and pd.notna(r[f"d_vs_{delta}"]):
            txt += f"; Δ {100 * r[f'd_vs_{delta}']:+.1f} [{100 * r[f'd_vs_{delta}_lo']:+.1f}, {100 * r[f'd_vs_{delta}_hi']:+.1f}]"
        return txt

    L += ["", "## (b) Hệ LLaVA (theo PREREG; chỉ tham khảo, không dùng cho tiêu chí)", "",
          "t_dev (Youden trên DEV): " + ", ".join(f"{k} {v:.4f}" for k, v in thr.items() if k in SYSTEMS), "",
          "FNR = giả lọt thành thật; FPR = thật bị báo giả. Δ so với a (điểm %).", ""]
    for ds in SETS:
        L += [f"### {ds}", "", "| Hệ | AUC frame | AUC video | FNR@t_dev % | FPR@t_dev % | FNR@0,5 % | FPR@0,5 % |",
              "|---|---|---|---|---|---|---|"]
        for s in SYSTEMS:
            if (ds, "frame", s, "auc") not in idx.index:
                continue
            L.append(f"|{s}|{cell(ds, 'frame', s, 'auc', delta='a')}|{cell(ds, 'video', s, 'auc')}|"
                     f"{cell(ds, 'frame', s, 'fnr_tdev', True)}|{cell(ds, 'frame', s, 'fpr_tdev', True)}|"
                     f"{cell(ds, 'frame', s, 'fnr_05', True)}|{cell(ds, 'frame', s, 'fpr_05', True)}|")
        L.append("")
    L += ["## (c) Ghép điểm expert (theo PREREG; mốc M2)", "",
          "t_dev: " + ", ".join(f"{k} {v:.4f}" for k, v in thr.items() if k in METHODS),
          "M6/M7 học trên DEV ⇒ số trên FFPP_dev/DFF_val là trong mẫu.", ""]
    for ds in SETS:
        L += [f"### {ds}", "", "| Cách | AUC frame (Δ vs M2) | AUC video | FNR@t_dev % (Δ vs M2) | FPR@t_dev % (Δ vs M2) |",
              "|---|---|---|---|---|"]
        for m in METHODS:
            L.append(f"|{m} {MNAME[m]}|{cell(ds, 'frame', m, 'auc', delta='M2')}|{cell(ds, 'video', m, 'auc')}|"
                     f"{cell(ds, 'frame', m, 'fnr_tdev', True, 'M2')}|{cell(ds, 'frame', m, 'fpr_tdev', True, 'M2')}|")
        L.append("")
    L += ["## Tiêu chí C1–C4 (theo PREREG)", "",
          "| Cách | C1 (ΔAUC CDF/DFDC/DFDCP, số tập đạt) | C2 ΔDFF | C3 ΔFFPP | C4 ΔFNR CDF/DFDC/DFDCP | ĐẠT |",
          "|---|---|---|---|---|---|"]
    for m, v in ver["methods"].items():
        c1 = "/".join(f"{v['C1_delta_auc_pp'][d]:+.1f}" for d in OOD)
        c4 = "/".join(f"{v['C4_delta_fnr_pp'][d]:+.1f}" for d in OOD)
        L.append(f"|{m} {v['name']}|{c1} ({v['C1_n_sets_ok']}/3) {'✓' if v['C1'] else '✗'}|"
                 f"{v['C2_delta_dff_pp']:+.1f} {'✓' if v['C2'] else '✗'}|{v['C3_delta_ffpp_pp']:+.1f} {'✓' if v['C3'] else '✗'}|"
                 f"{c4} {'✓' if v['C4'] else '✗'}|{'**ĐẠT**' if v['DAT'] else 'không'}|")
    L += ["", f"**Kết luận (PREREG §4): {ver['conclusion']}**; cách đạt: {ver['passed'] or 'không có'}; "
              f"đi tiếp theo thứ tự ưu tiên: {ver['chosen'] or '—'}.", ""]
    L += ["## Hệ số logistic (học trên DEV)", "", "```", json.dumps(coef, indent=1, ensure_ascii=False), "```", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=REPS)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        sys.exit(f"{a.out} đã có file — thư mục kết quả phải mới")
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    (a.out / "command.txt").write_text(" ".join([sys.executable] + sys.argv) + "\n")
    (a.out / "SHA256_inputs.txt").write_text("".join(f"{sha(p)}  {p}\n" for p in INPUTS + [Path(__file__)]))
    df = load()
    df, coef, err = add_methods(df)
    print(f"loaded {len(df)} frames; P0_cal reproduced (max err {err:.1e}); {time.time() - t0:.0f}s", flush=True)
    dev = df[df.dev]
    thr = {c: t_dev(dev, c) for c in SYSTEMS + METHODS}
    chk = {k: abs(thr[k] - v) for k, v in E2_TDEV.items()}
    print("t_dev", {k: round(v, 6) for k, v in thr.items()}, "| vs E2", chk, flush=True)
    assert all(v < 1e-6 for v in chk.values()), chk
    (a.out / "thresholds.json").write_text(json.dumps(dict(t_dev=thr, check_vs_E2=chk, rule="score >= t => fake"),
                                                      indent=1))
    (a.out / "lr_coef.json").write_text(json.dumps(coef, indent=1, ensure_ascii=False))
    router = router_dist(df)
    router.to_csv(a.out / "router_dist.csv", index=False)
    rows = []
    for ds in SETS:
        g = df[df.dataset == ds]
        sys_cols = [s for s in SYSTEMS if g[s].notna().all()]
        cols = sys_cols + METHODS
        for level in ("frame", "video") if not ds.startswith("DFF") else ("frame",):
            res = analyse(g, cols, set(sys_cols), thr, level, a.reps)
            rows += rows_for(ds, level, res, sys_cols, ["a", "P0"], "system")
            rows += rows_for(ds, level, res, METHODS, ["M2", "M1"], "combo")
            print(f"{ds} {level}: {res['n']} rows, {res['videos']} videos, valid {res['valid']}; "
                  f"{time.time() - t0:.0f}s", flush=True)
    cr = pd.DataFrame(rows)
    cr[cr.family == "system"].to_csv(a.out / "systems.csv", index=False)
    cr[cr.family == "combo"].to_csv(a.out / "combos.csv", index=False)
    ver = verdict(cr)
    (a.out / "verdict.json").write_text(json.dumps(ver, indent=1, ensure_ascii=False))
    (a.out / "tables.md").write_text(tables(router, cr, thr, ver, coef))
    outs = sorted(p for p in a.out.iterdir() if p.name not in ("SHA256_outputs.txt", "run.log"))
    (a.out / "SHA256_outputs.txt").write_text("".join(f"{sha(p)}  {p.name}\n" for p in outs))
    print("verdict:", ver["conclusion"], ver["passed"], "chosen", ver["chosen"], f"| {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
