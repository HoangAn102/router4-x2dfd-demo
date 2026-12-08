"""V5 bước 2C (docs/PREREG_V5_STEP2C.md, commit 5c20e1e) — ĐỊNH HƯỚNG, các tập test đã xem. Chỉ CPU.

Cấu hình: G2 / B2 (t_dev chung / theo nhánh P0_expert, 2 nhãn), G3 / B3 (t_low, t_high chung / theo nhánh, 3 nhãn),
G2v / G3v (mức video, ngưỡng video chung). Nhánh có < 200 frame DEV ở bất kỳ lớp nào ⇒ dùng ngưỡng chung.
3 nhãn: điểm ≥ t_high ⇒ Giả; nếu không, điểm < t_low ⇒ Thật; còn lại ⇒ Không chắc.
Bootstrap 1.000 lần theo video, seed 20261001, default_rng mới cho mỗi (tập, cấu hình) — như step1_analysis.analyse.

    ~/hoangan/.venv-test/bin/python tools/v5/step2c_branch_3label.py --out ~/hoangan/eval_runs/v5_step2c
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step1_analysis as S  # noqa: E402
import step2b_operating_points as O  # noqa: E402

COLS = ["M2", "M4", "P0", "L4", "a"]
TEST = ["CDF", "DFDC", "DFDCP_val", "FFPP_test", "DFF_test"]
DEVSETS = ["FFPP_dev", "DFF_val"]
BRANCHES = ["blending", "diffusion", "frequency", "texture"]
MIN_PER_CLASS = 200
CONFIGS = ["G2", "B2", "G3", "B3", "G2v", "G3v"]


def thresholds(dev, col):
    return dict(t_dev=S.t_dev(dev, col), t_low=O.t_fnr(dev, col), t_high=O.t_fpr(dev, col))


def labels3(s, t_low, t_high):
    """1 = Giả, 0 = Thật, -1 = Không chắc (thứ tự Giả → Thật → Không chắc)."""
    out = np.full(len(s), -1, int)
    fake = s >= t_high
    out[fake] = 1
    out[~fake & (s < t_low)] = 0
    return out


def video_table(g, cols):
    v = g.groupby(["dataset", "video"], sort=True).agg(label=("label", "first"), nl=("label", "nunique"),
                                                        **{c: (c, "mean") for c in cols}).reset_index()
    assert (v.nl == 1).all()
    return v


def predictions(g, cols, cfg, thr):
    """Dự đoán mỗi hàng của g cho từng hệ: mảng nhãn (2 nhãn: 1/0; 3 nhãn: 1/0/-1)."""
    out = {}
    for c in cols:
        s = g[c].to_numpy(float)
        if cfg in ("G2", "G2v"):
            out[c] = (s >= thr["G"][c]["t_dev"]).astype(int)
        elif cfg in ("G3", "G3v"):
            out[c] = labels3(s, thr["G"][c]["t_low"], thr["G"][c]["t_high"])
        else:
            br = g.P0_expert.to_numpy()
            tt = {k: np.array([thr["B"][c][b][k] for b in br]) for k in ("t_dev", "t_low", "t_high")}
            out[c] = (s >= tt["t_dev"]).astype(int) if cfg == "B2" else labels3(s, tt["t_low"], tt["t_high"])
    return out


def metric_keys(cols, cfg):
    names = ["fnr", "fpr"] if cfg.endswith("2") or cfg == "G2v" else \
        ["fake_as_real", "real_as_fake", "uncertain_all", "uncertain_real", "uncertain_fake"]
    return [(c, m) for c in cols for m in names]


def run_config(g, cols, cfg, thr, level):
    """g: frame (level frame) hoặc video (level video). Trả point + boot cho mỗi (hệ, chỉ số)."""
    groups = sorted(set(zip(g.dataset, g.video)))
    idx = {k: i for i, k in enumerate(groups)}
    gid = np.array([idx[k] for k in zip(g.dataset, g.video)])
    nv = len(groups)
    y = g.label.to_numpy(int)
    pos, neg = y == 1, y == 0
    pred = predictions(g, cols, cfg, thr)
    keys = metric_keys(cols, cfg)
    ind = {}
    for c, m in keys:
        p = pred[c]
        ind[(c, m)] = {"fnr": pos & (p == 0), "fpr": neg & (p == 1), "fake_as_real": pos & (p == 0),
                       "real_as_fake": neg & (p == 1), "uncertain_all": p == -1, "uncertain_real": neg & (p == -1),
                       "uncertain_fake": pos & (p == -1)}[m]
    den = {"fnr": pos, "fake_as_real": pos, "uncertain_fake": pos, "fpr": neg, "real_as_fake": neg,
           "uncertain_real": neg, "uncertain_all": np.ones(len(y), bool)}

    def metrics(w):
        if w[pos].sum() == 0 or w[neg].sum() == 0:
            return None
        return [float(w[ind[k]].sum()) / float(w[den[k[1]]].sum()) for k in keys]

    point = dict(zip(keys, metrics(np.ones(len(y)))))
    rng, boot = np.random.default_rng(S.SEED), []
    for _ in range(S.REPS):
        mult = np.bincount(rng.integers(0, nv, nv), minlength=nv)
        r = metrics(mult[gid].astype(float))  # mức video: mỗi hàng là 1 video ⇒ mult[gid] = mult
        if r is not None:
            boot.append(r)
    boot = np.array(boot)
    return dict(keys=keys, point=point, boot={k: boot[:, i] for i, k in enumerate(keys)}, n=len(y), videos=nv,
                valid=len(boot), pred=pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        sys.exit(f"{a.out} đã có file")
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    (a.out / "command.txt").write_text(" ".join([sys.executable] + sys.argv) + "\n")
    (a.out / "SHA256_inputs.txt").write_text("".join(
        f"{S.sha(p)}  {p}\n" for p in S.INPUTS + [Path(S.__file__), Path(O.__file__), Path(__file__),
                                                   Path(__file__).resolve().parents[2] / "docs/PREREG_V5_STEP2C.md"]))
    df, _, _ = S.add_methods(S.load())
    df["L4"] = (df.P0 + df.OR) / 2
    assert df.P0_expert.notna().all()
    dev = df[df.dev]
    assert sorted(dev.dataset.unique()) == sorted(DEVSETS)

    # ---- ngưỡng (chỉ DEV) ----
    cnt = dev.groupby(["P0_expert", "label"]).size().unstack(fill_value=0).reindex(BRANCHES, fill_value=0)
    own = {b: bool(cnt.loc[b, 0] >= MIN_PER_CLASS and cnt.loc[b, 1] >= MIN_PER_CLASS) for b in BRANCHES}
    thr = {"G": {c: thresholds(dev, c) for c in COLS}, "B": {}}
    for c in COLS:
        thr["B"][c] = {b: (thresholds(dev[dev.P0_expert == b], c) if own[b] else thr["G"][c]) for b in BRANCHES}
    vdev = video_table(dev, COLS)
    thr_v = {"G": {c: thresholds(vdev, c) for c in COLS}}
    inverted = {c: [b for b in BRANCHES if thr["B"][c][b]["t_low"] > thr["B"][c][b]["t_high"]] for c in COLS}
    # kiểm trên DEV: B3 theo từng nhánh dùng ngưỡng riêng ⇒ FNR/FPR_DEV ≤ 5%
    dev_check = {}
    for c in COLS:
        for b in BRANCHES:
            d = dev[dev.P0_expert == b]
            p = labels3(d[c].to_numpy(float), thr["B"][c][b]["t_low"], thr["B"][c][b]["t_high"])
            y = d.label.to_numpy(int)
            dev_check[f"{c}:{b}"] = dict(own_threshold=own[b], fake_as_real=float((p[y == 1] == 0).mean()),
                                         real_as_fake=float((p[y == 0] == 1).mean()),
                                         uncertain=float((p == -1).mean()))
    (a.out / "thresholds.json").write_text(json.dumps(dict(
        rule="score >= t => fake; 3 labels: >= t_high Giả, else < t_low Thật, else Không chắc",
        dev_counts={b: {"real": int(cnt.loc[b, 0]), "fake": int(cnt.loc[b, 1])} for b in BRANCHES},
        min_per_class=MIN_PER_CLASS, branch_uses_own_threshold=own, frame=thr, video=thr_v,
        dev_videos=int(len(vdev)), inverted_branches=inverted, dev_check_B3=dev_check), indent=1))

    # ---- chạy ----
    rows, checks, bdist, branch_rows = [], {}, [], []
    for ds in TEST + DEVSETS:
        g = df[df.dataset == ds].reset_index(drop=True)
        cols = [c for c in COLS if g[c].notna().all()]
        gv = video_table(g, cols)
        bdist.append(dict(dataset=ds, **g.P0_expert.value_counts(normalize=True).reindex(BRANCHES, fill_value=0)
                          .round(4).to_dict()))
        for cfg in CONFIGS:
            vid = cfg.endswith("v")
            r = run_config(gv if vid else g, cols, cfg, thr_v if vid else thr, "video" if vid else "frame")
            for (c, m) in r["keys"]:
                lo, hi = np.percentile(r["boot"][(c, m)], [2.5, 97.5])
                rows.append(dict(dataset=ds, config=cfg, level="video" if vid else "frame", system=c, metric=m,
                                 value=r["point"][(c, m)], ci_lo=float(lo), ci_hi=float(hi), n=r["n"],
                                 videos=r["videos"], bootstrap_valid=r["valid"]))
            if not vid:  # phụ: tách theo nhánh (chỉ giá trị điểm)
                y = g.label.to_numpy(int)
                for b in BRANCHES:
                    mb = (g.P0_expert == b).to_numpy()
                    for c in cols:
                        p = r["pred"][c][mb]
                        yb = y[mb]
                        branch_rows.append(dict(dataset=ds, config=cfg, system=c, branch=b, n=int(mb.sum()),
                                                n_real=int((yb == 0).sum()), n_fake=int((yb == 1).sum()),
                                                fake_as_real=float((p[yb == 1] == 0).mean()) if (yb == 1).any() else None,
                                                real_as_fake=float((p[yb == 0] == 1).mean()) if (yb == 0).any() else None,
                                                uncertain=float((p == -1).mean()) if mb.any() else None))
            # kiểm theo PREREG §4
            if cfg == "G2":
                ref = S.analyse(g, cols, set(), {c: thr["G"][c]["t_dev"] for c in cols}, "frame", S.REPS)
                diff = max(max(abs(ref["point"][(c, m1)] - r["point"][(c, m2)]),
                               float(np.max(np.abs(ref["boot"][(c, m1)] - r["boot"][(c, m2)]))))
                           for c in cols for m1, m2 in (("fnr_tdev", "fnr"), ("fpr_tdev", "fpr")))
                checks[f"{ds}:G2_vs_analyse_frame_maxdiff"] = diff
                assert diff < 1e-12, (ds, diff)
            if cfg == "G2v":
                ref = S.analyse(g, cols, set(), {}, "video", S.REPS)
                # analyse(level="video") chỉ trả AUC: so AUC video (điểm) và FNR/FPR điểm tính độc lập bằng pandas
                yv = gv.label.to_numpy(int)
                d1 = max(abs(float(((gv[c] < thr_v["G"][c]["t_dev"]) & (yv == 1)).sum() / (yv == 1).sum())
                             - r["point"][(c, "fnr")]) for c in cols)
                d2 = max(abs(float(((gv[c] >= thr_v["G"][c]["t_dev"]) & (yv == 0)).sum() / (yv == 0).sum())
                             - r["point"][(c, "fpr")]) for c in cols)
                checks[f"{ds}:G2v_point_vs_pandas_maxdiff"] = max(d1, d2)
                assert max(d1, d2) < 1e-12
                for c in cols:
                    lo, hi = np.percentile(ref["boot"][(c, "auc")], [2.5, 97.5])
                    rows.append(dict(dataset=ds, config="G2v", level="video", system=c, metric="auc_video",
                                     value=ref["point"][(c, "auc")], ci_lo=float(lo), ci_hi=float(hi), n=ref["n"],
                                     videos=ref["videos"], bootstrap_valid=ref["valid"]))
        print(ds, f"{time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(a.out / "results.csv", index=False)
    pd.DataFrame(branch_rows).to_csv(a.out / "by_branch.csv", index=False)
    pd.DataFrame(bdist).to_csv(a.out / "branch_distribution.csv", index=False)
    (a.out / "checks.json").write_text(json.dumps(checks, indent=1))

    # ---- tables.md ----
    idx = res.set_index(["dataset", "config", "system", "metric"])

    def cell(ds, cfg, c, m):
        if (ds, cfg, c, m) not in idx.index:
            return "—"
        r = idx.loc[(ds, cfg, c, m)]
        return f"{100 * r.value:.1f} [{100 * r.ci_lo:.1f}, {100 * r.ci_hi:.1f}]"

    L = ["# V5 bước 2C — ngưỡng theo nhánh Router, 3 nhãn, mức video (ĐỊNH HƯỚNG: các tập test đã xem)", "",
         "PREREG `docs/PREREG_V5_STEP2C.md` (5c20e1e). Ngưỡng chọn trên DEV gộp (FFPP_dev ∪ DFF_val). "
         "Bootstrap 1.000 lần theo video; % [CI95]. FFPP_dev/DFF_val là DEV (trong mẫu).", "",
         "Nhánh dùng ngưỡng riêng: " + ", ".join(f"{b}={'riêng' if own[b] else 'chung'}" for b in BRANCHES)
         + f" (luật: mỗi lớp ≥ {MIN_PER_CLASS} frame DEV).", ""]
    L += ["## Ngưỡng", "", "| Hệ | t_dev G | t_low G | t_high G | t_dev,v | t_low,v | t_high,v |", "|---|---|---|---|---|---|---|"]
    for c in COLS:
        g_, v_ = thr["G"][c], thr_v["G"][c]
        L.append(f"|{c}|{g_['t_dev']:.4f}|{g_['t_low']:.4f}|{g_['t_high']:.4f}|{v_['t_dev']:.4f}|{v_['t_low']:.4f}|"
                 f"{v_['t_high']:.4f}|")
    L += ["", "Ngưỡng theo nhánh (t_dev / t_low / t_high):", "", "| Hệ | " + " | ".join(BRANCHES) + " |",
          "|---" * (len(BRANCHES) + 1) + "|"]
    for c in COLS:
        L.append(f"|{c}|" + "|".join("{t_dev:.3f} / {t_low:.3f} / {t_high:.3f}".format(**thr["B"][c][b])
                                     + ("" if own[b] else " (chung)") for b in BRANCHES) + "|")
    L.append("")
    for title, cfgs, ms in (
            ("2 nhãn, mức frame: ảnh giả báo Thật (FNR) / ảnh thật báo Giả (FPR)", ("G2", "B2"), ("fnr", "fpr")),
            ("3 nhãn, mức frame: giả→Thật / thật→Giả / Không chắc (toàn tập)", ("G3", "B3"),
             ("fake_as_real", "real_as_fake", "uncertain_all")),
            ("Mức video, 2 nhãn (G2v): FNR / FPR", ("G2v",), ("fnr", "fpr")),
            ("Mức video, 3 nhãn (G3v): giả→Thật / thật→Giả / Không chắc", ("G3v",),
             ("fake_as_real", "real_as_fake", "uncertain_all"))):
        L += [f"## {title}", ""]
        for m in ms:
            L += [f"### {m}", "", "| Tập | Cấu hình | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 2) + "|"]
            for ds in TEST + DEVSETS:
                for cfg in cfgs:
                    L.append(f"|{ds}|{cfg}|" + "|".join(cell(ds, cfg, c, m) for c in COLS) + "|")
            L.append("")
    L += ["## AUC video (đối chiếu)", "", "| Tập | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for ds in TEST + DEVSETS:
        L.append(f"|{ds}|" + "|".join(cell(ds, "G2v", c, "auc_video") for c in COLS) + "|")
    L += ["", f"Kiểm: G2 trùng `analyse(frame)` (điểm + 1.000 bootstrap) max diff "
               f"{max(v for k, v in checks.items() if 'G2_' in k):.1e}; G2v điểm trùng pandas max diff "
               f"{max(v for k, v in checks.items() if 'G2v' in k):.1e}. Nhánh có t_low > t_high: {inverted}.", ""]
    (a.out / "tables.md").write_text("\n".join(L))
    outs = sorted(p for p in a.out.iterdir() if p.name not in ("SHA256_outputs.txt", "run.log"))
    (a.out / "SHA256_outputs.txt").write_text("".join(f"{S.sha(p)}  {p.name}\n" for p in outs))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
