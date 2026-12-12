"""V6 việc 0 — THĂM DÒ (post-hoc, chỉ CPU): báo nhầm ảnh thật ở các ngưỡng chọn trên DEV.

Hệ: P0 (web), V6L1, V6L2, a (X2DFD gốc), M4 ((blending + Router)/2, điểm expert hiệu chuẩn), B (blending đứng riêng).
Tập: CDF, DFDC (300 video, seed 20261208), DFDCP_val, FFPP_test, DFF_test (frame của eval_runs/v6/v6l2/frames.csv)
     + DF40 unknown 8 tập (mỗi ảnh là một "video").
DEV = FFPP_dev ∪ DFF_val trong cùng frames.csv (gộp, không trọng số). Quy ước điểm ≥ t ⇒ giả.
Ngưỡng (chỉ từ DEV; mức video: tính lại trên DEV mức video, điểm video = trung bình frame):
  youden : argmax(TPR − FPR) trên DEV (step1_analysis.t_dev)
  fpr10 / fpr5 / fpr2 : ngưỡng nhỏ nhất có FPR_DEV ≤ 10/5/2 % (step2b_operating_points.t_fpr)
  3 nhãn : t_high = fpr5, t_low = ngưỡng lớn nhất có FNR_DEV ≤ 5 % (step2b t_fnr);
           điểm ≥ t_high ⇒ Giả; < t_low ⇒ Thật; còn lại ⇒ Không chắc (như bước 2C).
Báo FPR, FNR (2 nhãn) và real→Giả, fake→Thật, Không chắc (3 nhãn) + CI95 bootstrap theo video (1.000, seed 20261001).

    ~/hoangan/.venv-test/bin/python tools/v6/fpr_operating_points.py --out ~/hoangan/eval_runs/v6/fpr_op
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v5"))
import step1_analysis as S  # noqa: E402
import step2b_operating_points as O  # noqa: E402

V = Path("/home/aiotlab/hoangan/eval_runs/v6")
DF = Path("/home/aiotlab/hoangan/eval_runs/v5_df40")
COLS = ["P0", "V6L1", "V6L2", "a", "M4", "B"]
STD = ["CDF", "DFDC", "DFDCP_val", "FFPP_test", "DFF_test"]
DEVSETS = ["FFPP_dev", "DFF_val"]
DF40 = ["stargan", "starganv2", "styleclip", "deepfacelab", "heygen", "CollabDiff", "whichfaceisreal", "MidJourney"]
OPS = ["youden", "fpr10", "fpr5", "fpr2"]
REPS, SEED = 1000, 20261001
INPUTS = [V / "v6l2/frames.csv", V / "v6l1/results_V6L1.csv", V / "v6l2/results_V6L2.csv", V / "v6l2/jobs_df40.csv",
          V / "v6l1/results_V6L1_df40.csv", V / "v6l2/results_V6L2_df40.csv", DF / "systems.csv"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sc(path, col):
    r = pd.read_csv(path)
    r[col] = pd.to_numeric(r[col], errors="coerce")
    return r.drop_duplicates("image_path", keep="last").set_index("image_path")[col]


def load():
    fr = pd.read_csv(V / "v6l2/frames.csv", dtype={"video": str})
    base, _, _ = S.add_methods(S.load())
    base = base.drop_duplicates("image_path").set_index("image_path")
    for c, src in (("P0", "P0"), ("a", "a"), ("M4", "M4"), ("B", "M1")):
        fr[c] = fr.image_path.map(base[src])
    fr["V6L1"] = fr.image_path.map(sc(V / "v6l1/results_V6L1.csv", "V3_fake"))
    fr["V6L2"] = fr.image_path.map(sc(V / "v6l2/results_V6L2.csv", "V3_fake"))
    d = pd.read_csv(V / "v6l2/jobs_df40.csv")
    sy = pd.read_csv(DF / "systems.csv").drop_duplicates("crop_path").set_index("crop_path")  # jobs_df40.image_path = crop
    for c in ("P0", "a", "M4", "B"):
        d[c] = d.image_path.map(sy[c])
    d["V6L1"] = d.image_path.map(sc(V / "v6l1/results_V6L1_df40.csv", "V3_fake"))
    d["V6L2"] = d.image_path.map(sc(V / "v6l2/results_V6L2_df40.csv", "V3_fake"))
    d["video"] = d.image_path  # DF40: mỗi ảnh một đơn vị
    d["dev"] = False
    miss = dict(std=fr[COLS].isna().sum().to_dict(), df40=d[COLS].isna().sum().to_dict())
    return fr.dropna(subset=COLS), d.dropna(subset=COLS), miss


def video_table(g):
    v = g.groupby(["dataset", "video"], sort=True).agg(label=("label", "first"), nl=("label", "nunique"),
                                                        **{c: (c, "mean") for c in COLS}).reset_index()
    assert (v.nl == 1).all()
    return v.drop(columns="nl")


def thresholds(dev):
    t = {}
    for c in COLS:
        t[c] = dict(youden=S.t_dev(dev, c), fpr10=O.t_fpr(dev, c, 0.10), fpr5=O.t_fpr(dev, c, 0.05),
                    fpr2=O.t_fpr(dev, c, 0.02), t_low=O.t_fnr(dev, c, 0.05))
        t[c]["t_high"] = t[c]["fpr5"]
    return t


def _w(dev):
    """Trọng số DEV cân bằng: trong mỗi lớp, mỗi tập DEV tổng trọng số bằng nhau."""
    return (1.0 / dev.groupby(["dataset", "label"]).label.transform("size")).to_numpy(float)


def thresholds_bal(dev):
    from sklearn.metrics import roc_curve
    w = _w(dev)
    y = dev.label.to_numpy(int)
    t = {}
    for c in COLS:
        s = dev[c].to_numpy(float)
        fpr, tpr, th = roc_curve(y, s, sample_weight=w)
        r = {"youden": float(min(max(th[int(np.argmax(tpr - fpr))], 0.0), 1.0))}
        o = np.argsort(-s[y == 0], kind="stable"); rs, rw = s[y == 0][o], w[y == 0][o]
        for name, tg in (("fpr10", .10), ("fpr5", .05), ("fpr2", .02)):
            k = int(np.searchsorted(np.cumsum(rw) / rw.sum(), tg, side="right"))
            r[name] = float(np.nextafter(rs[min(k, len(rs) - 1)], np.inf))
        o = np.argsort(s[y == 1], kind="stable"); fs, fw = s[y == 1][o], w[y == 1][o]
        r["t_low"] = float(fs[int(np.searchsorted(np.cumsum(fw) / fw.sum(), .05, side="right"))])
        r["t_high"] = r["fpr5"]
        t[c] = r
    return t


def evaluate(g, thr, unit):
    """Một tập: điểm + CI cho mọi (hệ, chỉ số). unit: cột đơn vị bootstrap."""
    u, inv = np.unique(g[unit].to_numpy(), return_inverse=True)
    y = g.label.to_numpy(int)
    pos, neg = y == 1, y == 0
    ind = {}
    for c in COLS:
        s = g[c].to_numpy(float)
        for op in OPS:
            ind[(c, f"fpr_{op}")] = neg & (s >= thr[c][op])
            ind[(c, f"fnr_{op}")] = pos & (s < thr[c][op])
        fake, real = s >= thr[c]["t_high"], (s < thr[c]["t_high"]) & (s < thr[c]["t_low"])
        unc = ~fake & ~real
        ind[(c, "3l_real_as_fake")] = neg & fake
        ind[(c, "3l_fake_as_real")] = pos & real
        ind[(c, "3l_uncertain")] = unc
        ind[(c, "3l_uncertain_real")] = neg & unc
        ind[(c, "3l_uncertain_fake")] = pos & unc
    keys = list(ind)
    M = np.stack([ind[k] for k in keys]).astype(float)  # (K, n)
    den = np.array([("all" if k[1] == "3l_uncertain" else "neg" if k[1].startswith(("fpr", "3l_real", "3l_uncertain_real"))
                     else "pos") for k in keys])

    def m(w):
        P, N, A = (w * pos).sum(), (w * neg).sum(), w.sum()
        num = M @ w
        return num / np.where(den == "pos", P, np.where(den == "neg", N, A))

    pt = m(np.ones(len(y)))
    rng, bs = np.random.default_rng(SEED), []
    for _ in range(REPS):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(float)
        if (w * pos).sum() and (w * neg).sum():
            bs.append(m(w))
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    return {k: (float(p), float(a), float(b)) for k, p, a, b in zip(keys, pt, lo, hi)}, dict(n=len(y), units=len(u),
                                                                                              real=int(neg.sum()), fake=int(pos.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args().out
    if o.exists() and any(o.iterdir()):
        sys.exit(f"{o} đã có file")
    o.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    (o / "command.txt").write_text(" ".join([sys.executable] + sys.argv) + "\n")
    (o / "SHA256_inputs.txt").write_text("".join(f"{sha(p)}  {p}\n" for p in INPUTS + S.INPUTS + [Path(__file__)]))
    fr, d, miss = load()
    dev = fr[fr.dev]
    assert sorted(dev.dataset.unique()) == sorted(DEVSETS)
    vfr = video_table(fr)
    vdev = vfr[vfr.dataset.isin(DEVSETS)]
    thr = {"frame": thresholds(dev), "video": thresholds(vdev), "video_bal": thresholds_bal(vdev)}
    known = {"P0": 0.4610168, "a": 0.90598983, "M4": 0.6321576259069088, "B": 0.6609944782030442,
             "V6L1": json.loads((V / "v6l1/verdict.json").read_text())["thresholds"]["V6L1"],
             "V6L2": json.loads((V / "v6l2/verdict.json").read_text())["thresholds"]["V6L2"]}
    youden_check = {c: thr["frame"][c]["youden"] - known[c] for c in COLS}
    res, info, rows = {}, {}, []
    for lvl, data, sets in (("frame", fr, STD), ("video", vfr, STD), ("video_bal", vfr, STD), ("frame", d, DF40)):
        for ds in sets:
            g = data[data.dataset == ds]
            r, inf = evaluate(g, thr[lvl], "video")
            res[f"{lvl}|{ds}"], info[f"{lvl}|{ds}"] = r, inf
            rows += [dict(level=lvl, dataset=ds, system=k[0], metric=k[1], value=v[0], lo=v[1], hi=v[2]) for k, v in r.items()]
    m = pd.DataFrame(rows)
    m.to_csv(o / "metrics.csv", index=False)
    (o / "result.json").write_text(json.dumps(dict(thresholds=thr, youden_minus_known=youden_check, missing=miss,
                                                   info=info, frames=len(fr), df40=len(d),
                                                   seconds=round(time.time() - t0, 1)), indent=1))
    write_tables(o, m, thr, youden_check, miss)
    print("xong", round(time.time() - t0, 1), "s")


def write_tables(o, m, thr, yc, miss):
    pv = lambda lvl, sets, metric: (m[(m.level == lvl) & (m.metric == metric)]
                                    .pivot(index="dataset", columns="system", values="value").reindex(index=sets, columns=COLS) * 100)
    L = ["# V6 việc 0 — báo nhầm ảnh thật ở các ngưỡng chọn trên DEV (THĂM DÒ, post-hoc)", "",
         "DEV = FFPP_dev ∪ DFF_val (frames.csv của V6L2). Điểm ≥ t ⇒ giả. DF40: mỗi ảnh một đơn vị (chỉ mức frame).",
         f"Thiếu điểm: {miss}. Youden tính lại − ngưỡng đã dùng: " + ", ".join(f"{c} {v:+.2e}" for c, v in yc.items()), "",
         "Mức video: DEV gồm 140 video thật FFPP_dev và 1.169 ảnh thật DFF_val (mỗi ảnh một 'video') ⇒ ngưỡng 'video' bị DFF chi phối.",
         "Bổ sung 'video_bal' (thăm dò): trong mỗi lớp, mỗi tập DEV có tổng trọng số bằng nhau.", "",
         "## Ngưỡng (frame / video / video_bal)", "", "| Hệ | Youden | FPR_DEV 10% | 5% (= t_high) | 2% | t_low (FNR_DEV 5%) |", "|---|---|---|---|---|---|"]
    for c in COLS:
        L.append(f"| {c} | " + " | ".join(f"{thr['frame'][c][k]:.4f} / {thr['video'][c][k]:.4f} / {thr['video_bal'][c][k]:.4f}"
                                           for k in ("youden", "fpr10", "fpr5", "fpr2", "t_low")) + " |")
    names = {"youden": "Youden", "fpr10": "FPR_DEV 10%", "fpr5": "FPR_DEV 5%", "fpr2": "FPR_DEV 2%"}
    for lvl, sets, tag in (("frame", STD, "chuẩn, frame"), ("video", STD, "chuẩn, video (DEV gộp)"),
                           ("video_bal", STD, "chuẩn, video (DEV cân bằng)"), ("frame", DF40, "DF40, ảnh")):
        for op in OPS:
            L += ["", f"## FPR / FNR (%) tại {names[op]} — {tag}", "", "| Tập | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
            a, b = pv(lvl, sets, f"fpr_{op}"), pv(lvl, sets, f"fnr_{op}")
            for ds in sets:
                L.append(f"| {ds} | " + " | ".join(f"{a.loc[ds, c]:.1f} / {b.loc[ds, c]:.1f}" for c in COLS) + " |")
        L += ["", f"## 3 nhãn (%): thật→Giả / giả→Thật / Không chắc (toàn tập) — {tag}", "", "| Tập | " + " | ".join(COLS) + " |",
              "|---" * (len(COLS) + 1) + "|"]
        a, b, c3 = pv(lvl, sets, "3l_real_as_fake"), pv(lvl, sets, "3l_fake_as_real"), pv(lvl, sets, "3l_uncertain")
        for ds in sets:
            L.append(f"| {ds} | " + " | ".join(f"{a.loc[ds, c]:.1f} / {b.loc[ds, c]:.1f} / {c3.loc[ds, c]:.1f}" for c in COLS) + " |")
    (o / "tables.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
