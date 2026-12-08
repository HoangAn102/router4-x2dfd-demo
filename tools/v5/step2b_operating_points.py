"""V5 T2 — THĂM DÒ (post-hoc): điểm vận hành cố định trên DEV, áp lên test. Chỉ CPU.

Hệ: M2 (chỉ Router, điểm expert), M4 ((B+R)/2 expert), P0 (LLaVA V3), L4 ((P0+OR)/2 LLaVA), a (X2DFD gốc).
Ngưỡng chọn trên DEV gộp (FFPP_dev ∪ DFF_val, không trọng số), quy ước điểm ≥ t ⇒ giả:
  t_FPR5: ngưỡng nhỏ nhất có FPR_DEV ≤ 5%   ⇒ báo FNR (và FPR thực tế) trên test
  t_FNR5: ngưỡng lớn nhất có FNR_DEV ≤ 5%   ⇒ báo FPR (và FNR thực tế) trên test
Bootstrap 1.000 lần theo video như PREREG_V5_STEP1 (tools/v5/step1_analysis.py, import, không sửa).
L4 không có trên FFPP_test (thiếu ORACLE).

    ~/hoangan/.venv-test/bin/python tools/v5/step2b_operating_points.py --out ~/hoangan/eval_runs/v5_step2b_operating_points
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

COLS = ["M2", "M4", "P0", "L4", "a"]
SETS = ["CDF", "DFDC", "DFDCP_val", "FFPP_test", "DFF_test", "FFPP_dev", "DFF_val"]
TARGET = 0.05


def t_fpr(dev, col, target=TARGET):
    r = np.sort(dev.loc[dev.label == 0, col].to_numpy(float))[::-1]
    k = int(np.floor(target * len(r)))
    return float(np.nextafter(r[k], np.inf))  # reals strictly above r[k] (≤ k of them) are flagged


def t_fnr(dev, col, target=TARGET):
    f = np.sort(dev.loc[dev.label == 1, col].to_numpy(float))
    k = int(np.floor(target * len(f)))
    return float(f[k])  # fakes strictly below f[k] (≤ k of them) are missed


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
        f"{S.sha(p)}  {p}\n" for p in S.INPUTS + [Path(S.__file__), Path(__file__)]))
    df, _, _ = S.add_methods(S.load())
    df["L4"] = (df.P0 + df.OR) / 2
    dev = df[df.dev]
    thr = {"FPR5": {c: t_fpr(dev, c) for c in COLS}, "FNR5": {c: t_fnr(dev, c) for c in COLS}}
    chk = {}
    for op, tt in thr.items():
        for c, t in tt.items():
            p = dev[c].to_numpy(float) >= t
            y = dev.label.to_numpy(int)
            chk[f"{op}:{c}"] = dict(t=t, dev_fpr=float(p[y == 0].mean()), dev_fnr=float((~p[y == 1]).mean()))
    (a.out / "thresholds.json").write_text(json.dumps(dict(thresholds=thr, dev_check=chk, rule="score >= t => fake",
                                                           target=TARGET), indent=1))
    rows = []
    for ds in SETS:
        g = df[df.dataset == ds]
        cols = [c for c in COLS if g[c].notna().all()]
        for op, tt in thr.items():
            r = S.analyse(g, cols, set(), tt, "frame", S.REPS)
            for c in cols:
                for m, name in (("fnr_tdev", "FNR"), ("fpr_tdev", "FPR")):
                    b = r["boot"][(c, m)]
                    lo, hi = np.percentile(b, [2.5, 97.5])
                    rows.append(dict(dataset=ds, op=op, system=c, metric=name, value=r["point"][(c, m)],
                                     ci_lo=float(lo), ci_hi=float(hi), threshold=tt[c], n=r["n"], videos=r["videos"]))
        print(ds, f"{time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(a.out / "operating_points.csv", index=False)
    idx = res.set_index(["dataset", "op", "system", "metric"])
    L = ["# V5 T2 — điểm vận hành cố định trên DEV (THĂM DÒ, post-hoc)", "",
         "Ngưỡng chọn trên DEV gộp (FFPP_dev ∪ DFF_val) để FPR_DEV ≤ 5% (cột FPR5) hoặc FNR_DEV ≤ 5% (cột FNR5), "
         "rồi áp nguyên lên test. Bootstrap 1.000 lần theo video. FFPP_dev/DFF_val là DEV (đúng 5% theo cách chọn).",
         "Các tập test đều đã xem ở R6/E2/bước 1/2A ⇒ chỉ thăm dò.", "",
         "Ngưỡng: " + "; ".join(f"{c}: FPR5 {thr['FPR5'][c]:.4f}, FNR5 {thr['FNR5'][c]:.4f}" for c in COLS), ""]
    for op, main_m, other in (("FPR5", "FNR", "FPR"), ("FNR5", "FPR", "FNR")):
        L += [f"## Giữ {'FPR' if op == 'FPR5' else 'FNR'} = 5% trên DEV ⇒ {main_m} trên test (%; {other} thực tế trong ngoặc)",
              "", "| Tập | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
        for ds in SETS:
            cells = []
            for c in COLS:
                if (ds, op, c, main_m) not in idx.index:
                    cells.append("—")
                    continue
                r, o = idx.loc[(ds, op, c, main_m)], idx.loc[(ds, op, c, other)]
                cells.append(f"{100 * r.value:.1f} [{100 * r.ci_lo:.1f}, {100 * r.ci_hi:.1f}] ({100 * o.value:.1f})")
            L.append(f"|{ds}|" + "|".join(cells) + "|")
        L.append("")
    (a.out / "tables.md").write_text("\n".join(L))
    outs = sorted(p for p in a.out.iterdir() if p.name not in ("SHA256_outputs.txt", "run.log"))
    (a.out / "SHA256_outputs.txt").write_text("".join(f"{S.sha(p)}  {p.name}\n" for p in outs))
    print("\n".join(L))


if __name__ == "__main__":
    main()
