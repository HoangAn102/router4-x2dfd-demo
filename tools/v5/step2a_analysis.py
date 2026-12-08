"""V5 bước 2A (docs/PREREG_V5_STEP2A.md, commit 04c3c23): L4 = (P0_fake + OR_fake)/2 của LLaVA V3, điểm có sẵn E2.

Chỉ CPU. So với P0 (đối chứng, tiêu chí K1–K3) và a (chỉ báo); M4 bước 1 chỉ báo.
Dùng lại load / add_methods / t_dev / analyse / rows_for của tools/v5/step1_analysis.py (không sửa).

    ~/hoangan/.venv-test/bin/python tools/v5/step2a_analysis.py --out ~/hoangan/eval_runs/v5_step2a
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step1_analysis as S  # noqa: E402

OOD, IND, DEV = ["CDF", "DFDC", "DFDCP_val"], ["DFF_test"], ["FFPP_dev", "DFF_val"]
SETS = OOD + IND + DEV  # FFPP_test thiếu ORACLE (PREREG §0): không chấm
COLS = ["L4", "P0", "a", "M4"]
NAME = {"L4": "L4 = (P0+OR)/2 LLaVA", "P0": "P0 (đối chứng)", "a": "a (X2DFD gốc)", "M4": "M4 (B+R)/2 expert"}


def verdict(res):
    f = res[res.level == "frame"].set_index(["dataset", "col", "metric"])
    d = {ds: 100 * f.loc[(ds, "L4", "auc"), "d_vs_P0"] for ds in OOD}
    lo = {ds: 100 * f.loc[(ds, "L4", "auc"), "d_vs_P0_lo"] for ds in OOD}
    n_ok = sum(d[ds] >= 2.0 and lo[ds] > 0 for ds in OOD)
    k2 = 100 * f.loc[("DFF_test", "L4", "auc"), "d_vs_P0"]
    dfnr = {ds: 100 * f.loc[(ds, "L4", "fnr_tdev"), "d_vs_P0"] for ds in OOD}
    v = dict(K1=bool(n_ok >= 2), K1_delta_auc_pp=d, K1_ci_lo_pp=lo, K1_n_sets_ok=int(n_ok),
             K2=bool(k2 >= -2.0), K2_delta_dff_pp=k2, K3=bool(all(x <= 1.0 for x in dfnr.values())),
             K3_delta_fnr_pp=dfnr)
    v["DAT"] = bool(v["K1"] and v["K2"] and v["K3"])
    v["conclusion"] = "L4 ĐẠT" if v["DAT"] else "L4 không đạt"
    return v


def tables(res, thr, v, n_second):
    idx = res.set_index(["dataset", "level", "col", "metric"])

    def cell(ds, lv, c, m, pct=False, delta=None):
        if (ds, lv, c, m) not in idx.index:
            return "—"
        r = idx.loc[(ds, lv, c, m)]
        s, dd = (100, 1) if pct else (1, 3)
        t = f"{s * r.value:.{dd}f} [{s * r.ci_lo:.{dd}f}, {s * r.ci_hi:.{dd}f}]"
        if delta and pd.notna(r.get(f"d_vs_{delta}")):
            t += f"; Δ {100 * r[f'd_vs_{delta}']:+.1f} [{100 * r[f'd_vs_{delta}_lo']:+.1f}, {100 * r[f'd_vs_{delta}_hi']:+.1f}]"
        return t

    L = ["# V5 bước 2A: L4 = (P0 + ORACLE)/2 (PREREG docs/PREREG_V5_STEP2A.md, commit 04c3c23)", "",
         "t_dev (Youden, DEV gộp): " + ", ".join(f"{k} {x:.4f}" for k, x in thr.items()), "",
         "Δ so với P0 (điểm %). a và M4: chỉ báo. FFPP_test: thiếu ORACLE, không chấm. DEV: chỉ thông tin.", "",
         "Tỉ lệ frame L4 cần gọi LLaVA lần 2 (Router không chọn blending): "
         + ", ".join(f"{k} {100 * x:.1f}%" for k, x in n_second.items()), ""]
    for ds in SETS:
        L += [f"## {ds}", "", "| Hệ | AUC frame (Δ vs P0) | AUC video | FNR@t_dev % (Δ vs P0) | FPR@t_dev % (Δ vs P0) "
              "| FNR@0,5 % | FPR@0,5 % |", "|---|---|---|---|---|---|---|"]
        for c in COLS:
            L.append(f"|{NAME[c]}|{cell(ds, 'frame', c, 'auc', delta='P0')}|{cell(ds, 'video', c, 'auc')}|"
                     f"{cell(ds, 'frame', c, 'fnr_tdev', True, 'P0')}|{cell(ds, 'frame', c, 'fpr_tdev', True, 'P0')}|"
                     f"{cell(ds, 'frame', c, 'fnr_05', True)}|{cell(ds, 'frame', c, 'fpr_05', True)}|")
        L.append("")
    ok = lambda b: "✓" if b else "✗"  # noqa: E731
    L += ["## Tiêu chí K1–K3 (theo PREREG)", "", "| | Giá trị | Đạt |", "|---|---|---|",
          "|K1 ΔAUC CDF/DFDC/DFDCP (cận dưới CI)|" + " / ".join(
              f"{v['K1_delta_auc_pp'][d]:+.1f} ({v['K1_ci_lo_pp'][d]:+.1f})" for d in OOD)
          + f"; {v['K1_n_sets_ok']}/3 tập|{ok(v['K1'])}|",
          f"|K2 ΔAUC DFF_test|{v['K2_delta_dff_pp']:+.1f}|{ok(v['K2'])}|",
          "|K3 ΔFNR CDF/DFDC/DFDCP|" + " / ".join(f"{v['K3_delta_fnr_pp'][d]:+.1f}" for d in OOD) + f"|{ok(v['K3'])}|",
          "", f"**Kết luận (PREREG §3): {v['conclusion']}**", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        sys.exit(f"{a.out} đã có file — thư mục kết quả phải mới")
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    (a.out / "command.txt").write_text(" ".join([sys.executable] + sys.argv) + "\n")
    (a.out / "SHA256_inputs.txt").write_text("".join(
        f"{S.sha(p)}  {p}\n" for p in S.INPUTS + [Path(S.__file__), Path(__file__)]))
    df, _, err = S.add_methods(S.load())
    df["L4"] = (df.P0 + df.OR) / 2
    assert df[df.dataset.isin(SETS)][COLS].notna().all().all()
    n_second = {ds: float((df[df.dataset == ds].P0_expert != "blending").mean()) for ds in SETS}
    dev = df[df.dev]
    thr = {c: S.t_dev(dev, c) for c in COLS}
    chk = {k: abs(thr[k] - x) for k, x in S.E2_TDEV.items()}
    print("t_dev", {k: round(x, 6) for k, x in thr.items()}, "| vs E2", chk, flush=True)
    assert all(x < 1e-6 for x in chk.values()), chk
    (a.out / "thresholds.json").write_text(json.dumps(dict(t_dev=thr, check_vs_E2=chk, rule="score >= t => fake"),
                                                      indent=1))
    rows = []
    for ds in SETS:
        g = df[df.dataset == ds]
        for level in ("frame", "video") if not ds.startswith("DFF") else ("frame",):
            r = S.analyse(g, COLS, {"L4", "P0", "a", "M4"}, thr, level, S.REPS)
            rows += S.rows_for(ds, level, r, COLS, ["P0", "a"], "step2a")
            print(f"{ds} {level}: {r['n']} rows, {r['videos']} videos, valid {r['valid']}; {time.time() - t0:.0f}s",
                  flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(a.out / "results.csv", index=False)
    v = verdict(res)
    (a.out / "verdict.json").write_text(json.dumps(dict(v, frac_second_llava_call=n_second), indent=1,
                                                   ensure_ascii=False))
    (a.out / "tables.md").write_text(tables(res, thr, v, n_second))
    outs = sorted(p for p in a.out.iterdir() if p.name not in ("SHA256_outputs.txt", "run.log"))
    (a.out / "SHA256_outputs.txt").write_text("".join(f"{S.sha(p)}  {p.name}\n" for p in outs))
    print("verdict:", v["conclusion"], f"| {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
