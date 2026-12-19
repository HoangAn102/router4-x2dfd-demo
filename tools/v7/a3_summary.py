"""V7 A3: click→verdict before/after table from a3_click_to_verdict.mjs CSVs (median, p90, n; errors counted).

    ~/hoangan/.venv-test/bin/python tools/v7/a3_summary.py --before eval_runs/v7/a3_before \
        --after eval_runs/v7/a3_after_20261219 --out eval_runs/v7/a3_after_20261219
Before: render_<size>.csv (old FE ce9f91d via Render, N=2). After: direct_<size>.csv and viarender_<size>.csv (N=10).
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def stats(p):
    if not p.exists():
        return None
    d = pd.read_csv(p)
    err = d.error.notna() & (d.error.astype(str).str.len() > 0)
    ok = d[~err & d.click_to_verdict_ms.notna()]
    v = ok.click_to_verdict_ms.astype(float) / 1000
    st = {}
    for s in ok.server_timing.dropna().astype(str):
        for k, ms in re.findall(r"(\w+);dur=([\d.]+)", s):
            st.setdefault(k, []).append(float(ms))
    routes = ok.route.dropna().astype(str).value_counts().to_dict() if "route" in ok else {}
    return dict(n=int(len(ok)), errors=int(err.sum()), median_s=float(np.median(v)) if len(v) else None,
                p90_s=float(np.percentile(v, 90)) if len(v) else None, routes=routes,
                server_timing_median_ms={k: float(np.median(x)) for k, x in st.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    b, f, o = Path(a.before), Path(a.after), Path(a.out)
    res = {}
    for sz in ("12mp", "1mp"):
        res[sz] = dict(before_render=stats(b / f"render_{sz}.csv"), after_direct=stats(f / f"direct_{sz}.csv"),
                       after_viarender=stats(f / f"viarender_{sz}.csv"))
    (o / "a3_summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    fmt = lambda x: "—" if not x or x["median_s"] is None else f"{x['median_s']:.2f} s (p90 {x['p90_s']:.2f}; n={x['n']}, lỗi {x['errors']})".replace(".", ",")
    lines = ["| Ảnh | Trước (FE cũ, qua Render) | Sau: gọi thẳng tunnel | Sau: qua Render (`?direct=0`) |", "|---|---|---|---|"]
    for sz, r in res.items():
        lines.append(f"| {sz.upper()} | {fmt(r['before_render'])} | {fmt(r['after_direct'])} | {fmt(r['after_viarender'])} |")
    (o / "a3_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps({sz: {k: (v or {}).get("routes") for k, v in r.items()} for sz, r in res.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
