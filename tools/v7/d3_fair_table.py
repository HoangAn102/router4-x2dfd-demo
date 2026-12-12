"""PREREG_V7_SERVER D3: fair comparison a vs A30 vs P0 (no new runs). Source: eval_runs/v5_a30/metrics.csv
(frame level; FPR/FNR at each system's own DEV threshold 'tdev'). In-domain = FFPP_test, DFF_test; out-of-domain = CDF, DFDC, DFDCP_val.
Writes eval_runs/v7/d3_fair/{table.csv,tables.md}.
"""
from pathlib import Path
import pandas as pd

SRC = Path("/home/aiotlab/hoangan/eval_runs/v5_a30/metrics.csv")
OUT = Path("/home/aiotlab/hoangan/eval_runs/v7/d3_fair"); OUT.mkdir(parents=True, exist_ok=True)
SETS = [("FFPP_test", "trong miền"), ("DFF_test", "trong miền"), ("CDF", "ngoài miền"), ("DFDC", "ngoài miền"), ("DFDCP_val", "ngoài miền")]
m = pd.read_csv(SRC); m = m[m.level == "frame"]
rows = []
for s, dom in SETS:
    for c in ("a", "A30", "P0"):
        g = m[(m.dataset == s) & (m.col == c)].set_index("metric")
        if g.empty:
            continue
        rows.append(dict(set=s, domain=dom, system=c, **{f"{k}{suf}": g.loc[k, col] for k in ("auc", "fpr_tdev", "fnr_tdev") if k in g.index
                                                         for suf, col in (("", "value"), ("_lo", "lo"), ("_hi", "hi"))}))
t = pd.DataFrame(rows); t.to_csv(OUT / "table.csv", index=False)
f = lambda r, k, p=100: f"{p*r[k]:.1f} [{p*r[k+'_lo']:.1f}; {p*r[k+'_hi']:.1f}]" if p == 100 else f"{r[k]:.3f} [{r[k+'_lo']:.3f}; {r[k+'_hi']:.3f}]"
L = ["# D3 — so sánh công bằng (frame; nguồn `eval_runs/v5_a30/metrics.csv`, PREREG A30 `docs/PREREG_V5_A30.md`)", "",
     "- a = dữ liệu + câu hỏi tác giả; A30 = dữ liệu SFT V3 + câu hỏi tác giả (không Router); P0 = dữ liệu SFT V3 + Router.",
     "- A30 vs P0: cùng dữ liệu, khác định dạng. a vs A30: khác dữ liệu. FPR/FNR tại ngưỡng DEV của từng hệ.", "",
     "| Tập | Miền | Hệ | AUC [CI] | FPR % [CI] | FNR % [CI] |", "|---|---|---|---|---|---|"]
for r in t.to_dict("records"):
    L.append(f"| {r['set']} | {r['domain']} | {r['system']} | {f(r, 'auc', 1)} | {f(r, 'fpr_tdev')} | {f(r, 'fnr_tdev')} |")
(OUT / "tables.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
