"""V7 Phase F: two new paper figures, drawn only from numbers already measured (no model is re-scored here).

fig_d2_robustness: frame AUC under social-media degradations (PREREG_V7_SERVER D2).
    Left:  P0 (server) on 4 sets, 300 real + 300 fake per set (eval_runs/v7/d2_degrade/server_metrics.csv).
    Right: addon tier 1 on DEV-máy, blending vs the C3 student (addon_metrics.csv / addon_metrics_student.csv).
fig_addon_student: addon tier 1, blending vs the C3 student.
    Panels: AUC on DEV-máy (c3_student/gate.json), Chromium WASM 1-thread latency
    (v6/tier1_dev/bench_summary.json, c3_student/bench_summary.json), and the share of frames decided on
    device (c3_two_tier/<tag>/result.json).
Each figure is written with a CSV of exactly the plotted numbers.

    ~/hoangan/.venv-test/bin/python tools/v7/paper_figures_v7.py --out paper/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

V6, V7 = Path("/home/aiotlab/hoangan/eval_runs/v6"), Path("/home/aiotlab/hoangan/eval_runs/v7")
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # same validated slots 1–4 as tools/v6/paper_figures_v6b.py
LEVELS = ["clean", "jpeg90", "jpeg70", "jpeg50", "resize05", "messenger2x", "screenshot"]
LEVEL_LABEL = {"clean": "sạch", "jpeg90": "JPEG 90", "jpeg70": "JPEG 70", "jpeg50": "JPEG 50", "resize05": "thu 0,5×",
               "messenger2x": "messenger 2×", "screenshot": "chụp màn hình"}
SERVER_SETS = ["FFPP_test", "DFF_test", "DFDC", "CDF"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "text.color": TXT, "axes.spines.top": False, "axes.spines.right": False})


def d2_rows():
    d = V7 / "d2_degrade"
    sv = pd.read_csv(d / "server_metrics.csv")
    rows = [dict(panel="P0 (máy chủ)", series=r.set, level=r.level, auc=r.auc)
            for r in sv[sv.set.isin(SERVER_SETS)].itertuples()]
    for tag, f in [("blending (tầng 1 cũ)", "addon_metrics.csv"), ("học trò C3 (tầng 1 mới)", "addon_metrics_student.csv")]:
        ad = pd.read_csv(d / f)
        rows += [dict(panel="Addon tầng 1 (DEV-máy)", series=tag, level=r.level, auc=r.auc)
                 for r in ad[ad.set == "DEV-máy"].itertuples()]
    return pd.DataFrame(rows)


def fig_d2(out):
    df = d2_rows()
    df.to_csv(out / "fig_d2_robustness.csv", index=False)
    panels = list(dict.fromkeys(df.panel))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, p in zip(axes, panels):
        g = df[df.panel == p]
        series = [x for x in SERVER_SETS if x in set(g.series)] or list(dict.fromkeys(g.series))
        n = len(series)
        for k, s in enumerate(series):
            gs = g[g.series == s].set_index("level").reindex(LEVELS)
            x = [i + (k - (n - 1) / 2) * 0.13 for i in range(len(LEVELS))]
            ax.plot(x, gs.auc, "o", ms=6, color=COL[k], mec="white", mew=1.2, label=s.replace("_", " "))
        ax.axhline(0.5, color=TXT2, lw=1, ls=(0, (3, 3)))
        ax.set_xticks(range(len(LEVELS)))
        ax.set_xticklabels([LEVEL_LABEL[lv] for lv in LEVELS], rotation=30, ha="right")
        ax.set_title(p, fontsize=9, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_ylim(0.3, 1.01)   # room under the 0.5 chance line for the legend
        ax.legend(frameon=False, fontsize=7.5, loc="lower left", ncol=2 if n > 2 else 1)
    axes[0].set_ylabel("AUC frame")
    fig.suptitle("Độ bền với suy giảm kiểu mạng xã hội (D2; ngưỡng/hiệu chuẩn từ DEV sạch; tập máy chủ đã xem ⇒ định hướng)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_d2_robustness.{ext}", dpi=200)
    plt.close(fig)


def addon_rows():
    gate = json.loads((V7 / "c3_student/gate.json").read_text())
    bl_bench = json.loads((V6 / "tier1_dev/bench_summary.json").read_text())["t1"]
    st_bench = json.loads((V7 / "c3_student/bench_summary.json").read_text())
    tt = {t: json.loads((V7 / f"c3_two_tier/{t}/result.json").read_text())["metrics"]["decided_on_device"]
          for t in ("blending_fp32", "student")}
    names = {"blending_fp32": "blending SwinV2-B (338 MB)", "student": "học trò EffNet-B0 (15 MB)"}
    return pd.DataFrame([
        dict(metric="AUC DEV-máy", model=names["blending_fp32"], value=gate["auc_blending"]),
        dict(metric="AUC DEV-máy", model=names["student"], value=gate["auc_student"]),
        dict(metric="Thời gian / ảnh, Chromium 1 luồng (ms)", model=names["blending_fp32"], value=bl_bench["ms_total"][0]),
        dict(metric="Thời gian / ảnh, Chromium 1 luồng (ms)", model=names["student"], value=st_bench["median_total_ms"]),
        dict(metric="Quyết trên máy, không gửi ảnh (%)", model=names["blending_fp32"], value=100 * tt["blending_fp32"]["value"]),
        dict(metric="Quyết trên máy, không gửi ảnh (%)", model=names["student"], value=100 * tt["student"]["value"]),
    ])


def fig_addon(out):
    df = addon_rows()
    df.to_csv(out / "fig_addon_student.csv", index=False)
    metrics = list(dict.fromkeys(df.metric))
    fmt = {metrics[0]: "{:.3f}", metrics[1]: "{:,.0f}", metrics[2]: "{:.1f}"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.6))
    for ax, m in zip(axes, metrics):
        g = df[df.metric == m].reset_index(drop=True)
        ax.barh(range(len(g))[::-1], g.value, height=0.55, color=COL[:len(g)])
        for i, r in g.iterrows():
            ax.text(r.value, len(g) - 1 - i, "  " + fmt[m].format(r.value).replace(",", ".").replace(".", ",", 1)
                    if m != metrics[1] else "  " + f"{r.value:,.0f}".replace(",", "."), va="center", fontsize=8)
        ax.set_yticks(range(len(g))[::-1])
        ax.set_yticklabels(g.model if ax is axes[0] else [""] * len(g))
        ax.tick_params(axis="y", length=0)
        ax.set_title(m, fontsize=9, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_xlim(0, g.value.max() * 1.3)
    fig.suptitle("Addon tầng 1: blending so với học trò chưng cất từ P0 (C3; DEV-máy 1.773 khung; số hai tầng trong mẫu)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_addon_student.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    o = Path(ap.parse_args().out)
    o.mkdir(parents=True, exist_ok=True)
    fig_d2(o)
    fig_addon(o)
