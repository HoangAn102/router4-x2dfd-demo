"""V6 Task 5: hình cho paper (chỉ số liệu đã có; không chấm lại mô hình).

fig_auc_heatmap: AUC frame hệ × tập (đã xem: v5_step1 + v5_step2a; DF40: v5_df40/metrics.csv), nhóm DF40 theo loại giả mạo.
fig_fpr_fnr_threshold: FPR thật / FNR giả theo ngưỡng (P0, L4, a; tập đã xem ngoài miền gộp vs DF40 gộp), vạch t_dev.
fig_latency: thời gian web trung vị theo bước (v5_timing_after_pad64/compare.json; đơn vị giây).

    ~/hoangan/.venv-test/bin/python tools/v6/paper_figures.py --out paper/figures
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

H = Path("/home/aiotlab/hoangan")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v5"))
import step1_analysis as S  # noqa: E402

TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
C1, C2, C3 = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3 (validated all-pairs)
SYS = ["a", "P0", "L4", "M2", "M4", "B"]
SEEN = ["FFPP_test", "DFF_test", "CDF", "DFDC", "DFDCP_val"]
DF40 = [("đổi mặt", ["deepfacelab"]), ("đổi biểu cảm", ["heygen"]),
        ("tạo nguyên mặt", ["MidJourney", "whichfaceisreal"]),
        ("chỉnh sửa", ["CollabDiff", "stargan", "starganv2", "styleclip"])]
TDEV = {"P0": 0.4610168, "L4": 0.500000015, "a": 0.90598983}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "text.color": TXT, "axes.spines.top": False, "axes.spines.right": False})


def seen_auc():
    s = pd.concat([pd.read_csv(H / "eval_runs/v5_step1/systems.csv"), pd.read_csv(H / "eval_runs/v5_step1/combos.csv"),
                   pd.read_csv(H / "eval_runs/v5_step2a/results.csv")])
    s = s[(s.level == "frame") & (s.metric == "auc")].replace({"col": {"M1": "B"}})
    return s.drop_duplicates(["dataset", "col"]).pivot(index="col", columns="dataset", values="value")


def df40_auc():
    m = pd.read_csv(H / "eval_runs/v5_df40/metrics.csv")
    m = m[m.metric == "auc"]
    m = m[m.subset == np.where(m.col == "a", "a", "H")]  # như df40_analysis.py: a từ subset a, còn lại từ H
    m = m.replace({"col": {"M1": "B"}})
    return m.drop_duplicates(["dataset", "col"]).pivot(index="col", columns="dataset", values="value")


def fig_auc(out):
    a, b = seen_auc(), df40_auc()
    sets = SEEN + [d for _, g in DF40 for d in g]
    M = pd.concat([a, b], axis=1).reindex(index=SYS, columns=sets) * 100
    M.round(2).to_csv(out / "fig_auc_heatmap.csv")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    im = ax.imshow(M.to_numpy(float), cmap="Blues", vmin=40, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]
            ax.text(j, i, "—" if np.isnan(v) else f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if (not np.isnan(v) and v > 78) else TXT)
    ax.set_xticks(range(len(sets)), sets, rotation=35, ha="right")
    ax.set_yticks(range(len(SYS)), SYS)
    ax.axvline(len(SEEN) - 0.5, color=TXT, lw=1.5)
    x = len(SEEN) - 0.5
    ax.text((len(SEEN) - 1) / 2, -0.75, "đã xem (STD/E2)", ha="center", va="bottom", fontsize=9, color=TXT2)
    for name, g in DF40:
        ax.text(x + len(g) / 2, -0.75, "DF40\n" + name.replace(" ", "\n", 1) if len(g) == 1 else f"DF40 · {name}",
                ha="center", va="bottom", fontsize=7.5, color=TXT2)
        x += len(g)
        if x < len(sets) - 0.5:
            ax.axvline(x, color="white", lw=2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cb.set_label("AUC frame (%)")
    cb.outline.set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_auc_heatmap.{ext}", dpi=200)
    plt.close(fig)


def rates(y, s, t):
    y, s = np.asarray(y, int), np.asarray(s, float)
    fpr = np.array([(s[y == 0] >= x).mean() for x in t]) * 100
    fnr = np.array([(s[y == 1] < x).mean() for x in t]) * 100
    return fpr, fnr


def fig_thr(out):
    df, _, _ = S.add_methods(S.load())
    df["L4"] = (df.P0 + df.OR) / 2
    seen = df[df.dataset.isin(["CDF", "DFDC", "DFDCP_val"])]
    d40 = pd.read_csv(H / "eval_runs/v5_df40/systems.csv")
    t = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(2, 3, figsize=(9, 5), sharex=True, sharey=True)
    rows = []
    for r, (lab, d) in enumerate([("đã xem ngoài miền (CDF ∪ DFDC ∪ DFDCP_val)", seen), ("DF40 unknown (8 tập)", d40)]):
        for c, sy in enumerate(["P0", "L4", "a"]):
            ax = axes[r, c]
            fpr, fnr = rates(d.label, d[sy], t)
            rows += [dict(set=lab, system=sy, t=x, fpr=p, fnr=n) for x, p, n in zip(t, fpr, fnr)]
            ax.plot(t, fpr, color=C1, lw=2)
            ax.plot(t, fnr, color=C2, lw=2)
            ax.axvline(TDEV[sy], color=TXT2, lw=1, ls="--")
            k = int(np.argmin(np.abs(t - TDEV[sy])))
            left = TDEV[sy] > 0.6
            ax.text(TDEV[sy] + (-0.02 if left else 0.02), 96, f"t_dev\nFPR {fpr[k]:.0f} / FNR {fnr[k]:.0f}", fontsize=7,
                    color=TXT2, va="top", ha="right" if left else "left",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
            ax.grid(color=GRID, lw=0.6)
            if r == 0:
                ax.set_title(sy, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{'đã xem' if r == 0 else 'DF40'}\n% lỗi")
            if r == 1:
                ax.set_xlabel("ngưỡng (điểm ≥ t ⇒ giả)")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=C1, lw=2), Line2D([], [], color=C2, lw=2)], ["FPR ảnh thật", "FNR ảnh giả"],
               loc="upper right", frameon=False, ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    pd.DataFrame(rows).to_csv(out / "fig_fpr_fnr_threshold.csv", index=False)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_fpr_fnr_threshold.{ext}", dpi=200)
    plt.close(fig)


def fig_lat(out):
    j = json.load(open(H / "eval_runs/v5_timing_after_pad64/compare.json"))
    steps = [("expert_inference_ms", "expert"), ("x2dfd_inference_ms", "LLaVA"), ("total_ms", "tổng")]
    cfg = list(j["total_ms"].keys())
    fig, ax = plt.subplots(figsize=(6, 3))
    w = 0.26
    for i, (cname, col) in enumerate(zip(cfg, [C1, C2, C3])):
        v = [j[k][cname][0] for k, _ in steps]
        bars = ax.bar(np.arange(3) + (i - 1) * w, v, w * 0.92, color=col, label=cname)
        for b_, x in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, x + 0.3, f"{x:.2f}", ha="center", fontsize=7, color=TXT)
    ax.set_xticks(range(3), [s for _, s in steps])
    ax.set_ylabel("giây (trung vị, 40 ảnh DEV)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    pd.DataFrame([dict(step=s, config=c, median_s=j[k][c][0], p90_s=j[k][c][1]) for k, s in steps for c in cfg]).to_csv(
        out / "fig_latency.csv", index=False)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_latency.{ext}", dpi=200)
    plt.close(fig)


def fig_async(out):
    off = pd.read_csv(H / "eval_runs/v6/explain_parity/off1.csv")
    on = pd.read_csv(H / "eval_runs/v6_timing_async/timing_on.csv")
    rows = [("cờ tắt", "tới kết luận", off.t_verdict_s), ("cờ tắt", "tới lời giải thích", off.t_explanation_s),
            ("cờ bật (phương án C)", "tới kết luận", on.t_verdict_s), ("cờ bật (phương án C)", "tới lời giải thích", on.t_explanation_s)]
    fig, ax = plt.subplots(figsize=(6, 2.9))
    w = 0.38
    for i, (cfg, col) in enumerate([("cờ tắt", C1), ("cờ bật (phương án C)", C2)]):
        v = [r[2].median() for r in rows if r[0] == cfg]
        b = ax.barh(np.arange(2) + (i - 0.5) * w, v, w * 0.9, color=col, label=cfg)
        for bb, x in zip(b, v):
            ax.text(x + 0.15, bb.get_y() + bb.get_height() / 2, f"{x:.2f} s", va="center", fontsize=8, color=TXT)
    ax.set_yticks(range(2), ["tới kết luận", "tới lời giải thích"])
    ax.invert_yaxis()
    ax.set_xlabel("giây (trung vị, 40 ảnh DEV)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 11.5)
    fig.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    pd.DataFrame([dict(config=c, metric=m, median_s=x.median(), p90_s=x.quantile(.9), n=len(x)) for c, m, x in rows]).to_csv(
        out / "fig_latency_async.csv", index=False)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_latency_async.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args().out
    o.mkdir(parents=True, exist_ok=True)
    fig_auc(o)
    fig_lat(o)
    fig_async(o)
    fig_thr(o)
    print("ok")
