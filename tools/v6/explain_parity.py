"""V6 Task 2: gửi 40 ảnh DEV qua web, ghi verdict/điểm/lời giải thích và thời gian (docs/CHECK_V6_EXPLAIN_ASYNC.md).

    python tools/v6/explain_parity.py run --mode off|on --tag off1 --out DIR [--url http://127.0.0.1:8010]
    python tools/v6/explain_parity.py compare --out DIR
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

IMGS = "/home/aiotlab/hoangan/eval_runs/v5_timing_after_pad64/images.csv"


def run(a):
    rows = []
    for r in pd.read_csv(IMGS).itertuples():
        t0 = time.time()
        with open(r.image_path, "rb") as f:
            resp = requests.post(a.url + "/api/v1/analyze/image", files={"file": (Path(r.image_path).name, f)}, timeout=300)
        t_verdict = time.time() - t0
        d = resp.json()
        row = dict(image_path=r.image_path, http=resp.status_code, t_verdict_s=t_verdict)
        if resp.status_code == 200:
            fin = d["final"]
            row.update(request_id=d["request_id"], verdict=fin["verdict"], fake_probability=fin["fake_probability"],
                       expert=d["router"]["selected_expert"], explanation=fin.get("explanation"),
                       explanation_consistent=fin.get("explanation_consistent"),
                       explanation_status=d["provenance"].get("explanation_status", "inline"),
                       server_total_ms=d["timing_ms"].get("total"))
            if a.mode == "on":
                st = None
                while time.time() - t0 < 120:
                    g = requests.get(a.url + f"/api/v1/analyze/explanation/{d['request_id']}", timeout=30)
                    st = g.json() if g.status_code == 200 else {"status": f"http{g.status_code}"}
                    if st.get("status") in ("ready", "failed") or g.status_code != 200:
                        break
                    time.sleep(0.25)
                row.update(t_explanation_s=time.time() - t0, explanation=st.get("explanation"),
                           explanation_consistent=st.get("explanation_consistent"), explanation_status=st.get("status"),
                           async_verdict=st.get("verdict"))
            else:
                row["t_explanation_s"] = t_verdict
        rows.append(row)
        print(len(rows), row["http"], row.get("verdict"), round(t_verdict, 2), row.get("explanation_status"), flush=True)
    pd.DataFrame(rows).to_csv(a.out / f"{a.tag}.csv", index=False)


def compare(a):
    off1, on, off2 = (pd.read_csv(a.out / f"{t}.csv").set_index("image_path") for t in ("off1", "on", "off2"))
    n = len(off1)
    ok_http = int((on.http == 200).sum()), int((off1.http == 200).sum())
    c1 = int((on.verdict == off1.verdict).sum())
    dmax = float((on.fake_probability - off1.fake_probability).abs().max())
    c2 = int(((on.fake_probability - off1.fake_probability).abs() <= 1e-3).sum())
    e = lambda s: s.fillna("").astype(str).str.strip()
    nondet = e(off1.explanation) != e(off2.explanation)
    c3 = int(((e(on.explanation) == e(off1.explanation)) | (nondet & (e(on.explanation) == e(off2.explanation)))).sum())
    c4 = int((on.explanation_consistent.astype(str) == off1.explanation_consistent.astype(str)).sum())
    failed = int((on.explanation_status != "ready").sum())
    res = dict(n=n, http_ok_on_off1=ok_http, verdict_same=c1, score_within_1e3=c2, score_max_abs=dmax,
               explanation_same=c3, off1_vs_off2_nondeterministic=int(nondet.sum()), consistent_same=c4,
               on_not_ready=failed,
               off1_vs_off2_verdict_same=int((off1.verdict == off2.verdict).sum()))
    res["PASS"] = bool(c1 == n and c2 == n and c3 == n and c4 == n and failed == 0)
    tim = {t: dict(verdict_median=float(d.t_verdict_s.median()), verdict_p90=float(d.t_verdict_s.quantile(.9)),
                   explanation_median=float(d.t_explanation_s.median()), explanation_p90=float(d.t_explanation_s.quantile(.9)))
           for t, d in (("off1", off1), ("on", on), ("off2", off2))}
    res["timing_s"] = tim
    json.dump(res, open(a.out / "parity.json", "w"), indent=1)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0 if res["PASS"] else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "compare"])
    ap.add_argument("--mode", choices=["off", "on"], default="off")
    ap.add_argument("--tag", default="off1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8010")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sys.exit(run(a) if a.cmd == "run" else compare(a))
