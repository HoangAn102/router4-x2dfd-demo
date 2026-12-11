"""V6 W3: 40 ảnh DEV qua web; ghi verdict/điểm/expert/điểm hiệu chuẩn/thời gian (docs/CHECK_V6_VRAM.md).

    python tools/v6/vram_parity.py run --tag base|vram --out DIR [--url URL]
    python tools/v6/vram_parity.py compare --out DIR      # cần base.csv, vram.csv, vram_peak_{base,vram}.json, hello_vram.json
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
        row = dict(image_path=r.image_path, P0_expert=r.P0_expert, http=resp.status_code, t_verdict_s=time.time() - t0)
        if resp.status_code == 200:
            d = resp.json()
            fin, rt, ex = d.get("final") or {}, d.get("router") or {}, d.get("expert") or {}
            row.update(verdict=fin.get("verdict"), fake_probability=fin.get("fake_probability"),
                       expert=rt.get("selected_expert"), expert_raw=ex.get("raw_score"), expert_cal=ex.get("calibrated_score"),
                       timing=json.dumps(d.get("timing_ms") or d.get("timing") or {}))
            st = {}
            while time.time() - t0 < 180:
                g = requests.get(a.url + f"/api/v1/analyze/explanation/{d['request_id']}", timeout=30)
                st = g.json() if g.status_code == 200 else {"status": f"http{g.status_code}"}
                if st.get("status") not in ("pending", "streaming"):
                    break
                time.sleep(0.2)
            row.update(explanation=st.get("explanation"), explanation_status=st.get("status"))
        rows.append(row)
        print(len(rows), row["http"], row.get("expert"), row.get("verdict"), round(row["t_verdict_s"], 2), flush=True)
    pd.DataFrame(rows).to_csv(a.out / f"{a.tag}.csv", index=False)


def compare(a):
    b, v = (pd.read_csv(a.out / f"{t}.csv").set_index("image_path") for t in ("base", "vram"))
    n = len(b)
    c1 = int(((v.verdict == b.verdict) & ((v.fake_probability - b.fake_probability).abs() <= 1e-3)).sum())
    c2 = int(((v.expert == b.expert) & ((v.expert_cal - b.expert_cal).abs() <= 1e-4)).sum())
    hello = json.load(open(a.out / "hello_vram.json"))
    fh = hello.get("frequency") or {}
    c3 = fh.get("freq_pad") == 8 and bool((fh.get("freq_selfcheck") or {}).get("pass"))
    pk = {t: json.load(open(a.out / f"vram_peak_{t}.json")) for t in ("base", "vram")}
    c4 = pk["vram"]["peak_total_mib"] < pk["base"]["peak_total_mib"]
    res = dict(n=n, verdict_score_same=c1, score_max_abs=float((v.fake_probability - b.fake_probability).abs().max()),
               expert_cal_same=c2, expert_cal_max_abs=float((v.expert_cal - b.expert_cal).abs().max()),
               expert_raw_max_abs_by_expert={e: float((v.expert_raw - b.expert_raw).abs()[b.expert == e].max())
                                             for e in sorted(b.expert.dropna().unique())},
               freq_pad8_selfcheck=fh, freq_pad8_applied=c3,
               vram_peak_total_mib={t: pk[t]["peak_total_mib"] for t in pk},
               vram_peak_by_proc_mib={t: pk[t]["peak_by_proc_mib"] for t in pk},
               explanation_same=int((v.explanation.fillna("") == b.explanation.fillna("")).sum()),
               t_verdict_s_median_p90_by_expert={t: {e: [round(float(g.t_verdict_s.median()), 3), round(float(g.t_verdict_s.quantile(.9)), 3)]
                                                     for e, g in d.groupby("expert")} for t, d in (("base", b), ("vram", v))})
    res["PASS"] = bool(c1 == n and c2 == n and c4)
    res["PASS_note"] = "điều 3 (độn 8) " + ("áp dụng" if c3 else "KHÔNG áp dụng (fallback 64)")
    json.dump(res, open(a.out / "parity.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0 if res["PASS"] else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "compare"])
    ap.add_argument("--tag", default="base")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8010")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sys.exit(run(a) if a.cmd == "run" else compare(a))
