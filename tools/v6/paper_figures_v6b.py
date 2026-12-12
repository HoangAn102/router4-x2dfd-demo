"""V6 việc 4: hai hình mới cho paper (chỉ số liệu đã có; không chấm lại mô hình).

fig_effects_router_data: ΔAUC frame (điểm, CI95 bootstrap theo video) của 4 tác dụng, mỗi tập một ô:
    Router = P0 − A30; dữ liệu SFT V3 = A30 − a (v5_a30/verdict.json);
    dữ liệu tác giả thay V3 = V6L1 − P0 (v6/v6l1/verdict.json); augmentation nén = V6L2 − V6L1 (v6/v6l2/verdict.json).
fig_fpr_fnr_tradeoff: FPR ảnh thật × FNR ảnh giả (frame) tại 4 ngưỡng chọn trên DEV (Youden, FPR_DEV 10/5/2 %)
    cho P0, V6L2, a, M4 (v6/fpr_op/metrics.csv), mỗi tập một ô.
Mỗi hình kèm CSV đúng số liệu vẽ.

    ~/hoangan/.venv-test/bin/python tools/v6/paper_figures_v6b.py --out paper/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import pandas as pd  # noqa: E402

V5, V6 = Path("/home/aiotlab/hoangan/eval_runs/v5_a30"), Path("/home/aiotlab/hoangan/eval_runs/v6")
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # slot 1–4, đã kiểm (validate_palette.js, light)
SETS = ["CDF", "DFDC", "DFDCP_val", "FFPP_test", "DFF_test"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "text.color": TXT, "axes.spines.top": False, "axes.spines.right": False})


def effects():
    a30 = json.loads((V5 / "verdict.json").read_text())["per_set"]
    l1 = json.loads((V6 / "v6l1/verdict.json").read_text())["per_set"]
    l2 = json.loads((V6 / "v6l2/verdict.json").read_text())["per_set"]
    rows = []
    for ds in SETS:
        rows += [
            dict(dataset=ds, effect="Router (P0 − A30)", d=a30[ds]["frame_router_dauc"], lo=a30[ds]["frame_router_lo"], hi=a30[ds]["frame_router_hi"]),
            dict(dataset=ds, effect="Dữ liệu SFT V3 (A30 − a)", d=a30[ds]["frame_data_dauc"], lo=a30[ds]["frame_data_lo"], hi=a30[ds]["frame_data_hi"]),
            dict(dataset=ds, effect="SFT tác giả thay V3 (V6L1 − P0)", d=l1[ds]["frame_V6L1-P0_d"], lo=l1[ds]["frame_V6L1-P0_lo"], hi=l1[ds]["frame_V6L1-P0_hi"]),
            dict(dataset=ds, effect="+ augmentation nén (V6L2 − V6L1)", d=l2[ds]["frame_V6L2-V6L1_d"], lo=l2[ds]["frame_V6L2-V6L1_lo"], hi=l2[ds]["frame_V6L2-V6L1_hi"]),
        ]
    df = pd.DataFrame(rows)
    df[["d", "lo", "hi"]] *= 100
    return df


def fig_effects(out):
    df = effects()
    df.to_csv(out / "fig_effects_router_data.csv", index=False)
    eff = list(dict.fromkeys(df.effect))
    lo, hi = df.lo.min() - 2, df.hi.max() + 6
    fig, axes = plt.subplots(1, len(SETS), figsize=(11, 3.0), sharey=True)
    for ax, ds in zip(axes, SETS):
        g = df[df.dataset == ds].set_index("effect").loc[eff]
        for k, (e, r) in enumerate(g.iterrows()):
            y = len(eff) - 1 - k
            ax.plot([r.lo, r.hi], [y, y], color=COL[k], lw=2, solid_capstyle="round")
            ax.plot(r.d, y, "o", ms=6, color=COL[k], mec="white", mew=1.5)
            ax.text(r.hi + 0.6, y, f"{r.d:+.1f}", va="center", fontsize=7.5, color=TXT)
        ax.axvline(0, color=TXT2, lw=1)
        ax.set_xlim(lo, hi)
        ax.set_title(ds.replace("_", " "), fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_yticks(range(len(eff)))
        ax.set_yticklabels(eff[::-1])
        ax.tick_params(axis="y", length=0)
    axes[len(SETS) // 2].set_xlabel("Δ AUC frame (điểm), CI95 bootstrap theo video")
    fig.suptitle("Tách tác dụng Router và dữ liệu SFT (cùng frame chấm; DFDC 300 video)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_effects_router_data.{ext}", dpi=200)
    plt.close(fig)


OPS = [("youden", "Youden", "o"), ("fpr10", "FPR_DEV 10%", "s"), ("fpr5", "FPR_DEV 5%", "^"), ("fpr2", "FPR_DEV 2%", "D")]
SYS = ["P0", "V6L2", "a", "M4"]
PANELS = ["CDF", "DFDC", "DFDCP_val", "FFPP_test"]


def fig_tradeoff(out):
    m = pd.read_csv(V6 / "fpr_op/metrics.csv")
    m = m[(m.level == "frame") & m.system.isin(SYS) & m.dataset.isin(PANELS)]
    rows = []
    for ds in PANELS:
        for s in SYS:
            for op, name, _ in OPS:
                g = m[(m.dataset == ds) & (m.system == s)].set_index("metric").value
                rows.append(dict(dataset=ds, system=s, op=name, fpr=100 * g[f"fpr_{op}"], fnr=100 * g[f"fnr_{op}"]))
    df = pd.DataFrame(rows)
    df.to_csv(out / "fig_fpr_fnr_tradeoff.csv", index=False)
    fig, axes = plt.subplots(1, len(PANELS), figsize=(11, 3.2), sharey=True, sharex=True)
    for ax, ds in zip(axes, PANELS):
        for k, s in enumerate(SYS):
            g = df[(df.dataset == ds) & (df.system == s)]
            ax.plot(g.fpr, g.fnr, color=COL[k], lw=1.5)
            for (_, name, mk), (_, r) in zip(OPS, g.iterrows()):
                ax.plot(r.fpr, r.fnr, mk, ms=6, color=COL[k], mec="white", mew=1.2)
            r = g.iloc[0]   # nhãn trực tiếp cạnh điểm Youden (lệch dọc nhẹ để P0/V6L2 không chồng nhau)
            ax.text(r.fpr + 0.8, r.fnr + {"P0": 2.5, "V6L2": -2.5}.get(s, 0), s, fontsize=7.5, color=TXT, va="center")
        ax.axvline(10, color=TXT2, lw=0.8, ls="--")
        ax.set_title(ds.replace("_", " "), fontsize=9)
        ax.grid(color=GRID, lw=0.6)
        ax.set_xlim(0, 36)
        ax.set_ylim(0, 80)
    axes[0].set_ylabel("FNR ảnh giả (%)")
    axes[len(PANELS) // 2].set_xlabel("FPR ảnh thật (%) — vạch đứt: 10%")
    hs = [Line2D([], [], color=COL[k], lw=1.5, label=s) for k, s in enumerate(SYS)]
    hs += [Line2D([], [], color=TXT2, marker=mk, ls="none", ms=6, label=name) for _, name, mk in OPS]
    fig.legend(handles=hs, loc="lower center", ncol=8, frameon=False, fontsize=8)
    fig.suptitle("Đánh đổi FPR/FNR tại các ngưỡng chọn trên DEV (frame)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_fpr_fnr_tradeoff.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args().out
    fig_effects(o)
    fig_tradeoff(o)
    print("ok")
