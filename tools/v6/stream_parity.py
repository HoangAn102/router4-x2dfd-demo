"""V6 W2: 10 ảnh DEV qua web; ghi verdict/điểm/lời giải thích cuối, bản tạm và thời gian (docs/CHECK_V6_EXPLAIN_STREAM.md).

    python tools/v6/stream_parity.py run --tag stream_off|stream_on --out DIR [--url URL] [--n 10]
    python tools/v6/stream_parity.py compare --out DIR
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
    for r in pd.read_csv(IMGS).head(a.n).itertuples():
        t0 = time.time()
        with open(r.image_path, "rb") as f:
            resp = requests.post(a.url + "/api/v1/analyze/image", files={"file": (Path(r.image_path).name, f)}, timeout=300)
        t_verdict = time.time() - t0
        d = resp.json()
        row = dict(image_path=r.image_path, http=resp.status_code, t_verdict_s=t_verdict)
        if resp.status_code == 200:
            row.update(verdict=d["final"]["verdict"], fake_probability=d["final"]["fake_probability"])
            partials, t_first, st = [], None, {}
            while time.time() - t0 < 120:
                g = requests.get(a.url + f"/api/v1/analyze/explanation/{d['request_id']}", timeout=30)
                st = g.json() if g.status_code == 200 else {"status": f"http{g.status_code}"}
                if st.get("status") == "streaming" and st.get("partial"):
                    if t_first is None:
                        t_first = time.time() - t0
                    if not partials or partials[-1] != st["partial"]:
                        partials.append(st["partial"])
                if st.get("status") not in ("pending", "streaming"):
                    break
                time.sleep(0.1)
            final = st.get("explanation")
            row.update(t_explanation_s=time.time() - t0, t_first_text_s=t_first, explanation=final,
                       explanation_consistent=st.get("explanation_consistent"), explanation_status=st.get("status"),
                       n_partials=len(partials),
                       partials_prefix_of_final=bool(final) and all(final.startswith(p) for p in partials),
                       partials_json=json.dumps(partials, ensure_ascii=False))
        rows.append(row)
        print(len(rows), row["http"], row.get("verdict"), round(t_verdict, 2), row.get("explanation_status"),
              row.get("n_partials"), row.get("t_first_text_s"), flush=True)
    pd.DataFrame(rows).to_csv(a.out / f"{a.tag}.csv", index=False)


def compare(a):
    off, on = (pd.read_csv(a.out / f"{t}.csv").set_index("image_path") for t in ("stream_off", "stream_on"))
    n = len(off)
    e = lambda s: s.fillna("").astype(str)
    c1 = int(((on.verdict == off.verdict) & ((on.fake_probability - off.fake_probability).abs() <= 1e-3)).sum())
    c2 = int((e(on.explanation) == e(off.explanation)).sum())
    c3 = int((on.explanation_consistent.astype(str) == off.explanation_consistent.astype(str)).sum())
    failed = int((on.explanation_status != "ready").sum() + (off.explanation_status != "ready").sum())
    c4 = int((on.n_partials > 0).sum())
    res = dict(n=n, verdict_score_same=c1, score_max_abs=float((on.fake_probability - off.fake_probability).abs().max()),
               explanation_same=c2, consistent_same=c3, not_ready=failed, images_with_partials=c4,
               partials_prefix_of_final=int(on.partials_prefix_of_final.sum()),
               PASS=bool(c1 == n and c2 == n and c3 == n and failed == 0 and c4 >= 8))
    res["timing_s_median_p90"] = {
        t: {k: [round(float(d[k].median()), 3), round(float(d[k].quantile(.9)), 3)]
            for k in ("t_verdict_s", "t_first_text_s", "t_explanation_s") if d[k].notna().any()}
        for t, d in (("stream_off", off), ("stream_on", on))}
    json.dump(res, open(a.out / "parity.json", "w"), indent=1)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0 if res["PASS"] else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "compare"])
    ap.add_argument("--tag", default="stream_off")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8010")
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sys.exit(run(a) if a.cmd == "run" else compare(a))
