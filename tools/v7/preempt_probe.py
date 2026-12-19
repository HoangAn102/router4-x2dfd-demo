"""V7 speed (19/12): does a verdict still wait behind a background explanation?

For each image pair (A, B): POST A (its explanation starts in the background), wait --gap s, POST B and record B's
latency + Server-Timing (queue = GPU lock wait). Then wait for A's explanation and compare it with A's reference
explanation generated alone (no concurrent request): the text must be identical (greedy regeneration).

    .venv-test/bin/python tools/v7/preempt_probe.py --base http://127.0.0.1:8010/api/v1 --images DIR --out OUT_DIR [--pairs 10]
"""
import argparse
import json
import re
import time
from pathlib import Path

import requests


def post(base, img):
    t = time.time()
    with open(img, "rb") as f:
        r = requests.post(f"{base}/analyze/image", files={"file": (img.name, f)}, timeout=300)
    ms = (time.time() - t) * 1000
    st = dict((k, float(v)) for k, v in re.findall(r"(\w+);dur=([\d.]+)", r.headers.get("Server-Timing", "")))
    return r.json(), ms, st


def wait_expl(base, rid, timeout=180):
    t = time.time()
    while time.time() - t < timeout:
        r = requests.get(f"{base}/analyze/explanation/{rid}", timeout=30)
        if r.status_code == 200 and r.json().get("status") in ("ready", "failed"):
            return r.json()
        time.sleep(0.3)
    return {"status": "timeout"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--gap", type=float, default=0.8)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    imgs = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    rows = []
    for i in range(a.pairs):
        A, B = imgs[(2 * i) % len(imgs)], imgs[(2 * i + 1) % len(imgs)]
        # reference: A alone, explanation to completion
        ra, _, _ = post(a.base, A); ref = wait_expl(a.base, ra["request_id"])
        rb0, _, _ = post(a.base, B); wait_expl(a.base, rb0["request_id"])
        # concurrent: A then B while A's explanation runs
        ra2, ms_a, _ = post(a.base, A)
        time.sleep(a.gap)
        rb, ms_b, st_b = post(a.base, B)
        ea = wait_expl(a.base, ra2["request_id"]); wait_expl(a.base, rb["request_id"])
        rows.append(dict(A=A.name, B=B.name, B_ms=round(ms_b, 1), B_queue_ms=st_b.get("queue"), B_server_ms=st_b.get("server"),
                         B_label=(rb.get("final") or {}).get("verdict"), B_label_alone=(rb0.get("final") or {}).get("verdict"),
                         B_score=(rb.get("final") or {}).get("fake_probability"), B_score_alone=(rb0.get("final") or {}).get("fake_probability"),
                         A_expl_same=ea.get("explanation") == ref.get("explanation"), A_expl_status=ea.get("status"),
                         A_expl_chars=len(ea.get("explanation") or "")))
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    q = sorted(r["B_queue_ms"] or 0 for r in rows); b = sorted(r["B_ms"] for r in rows)
    summ = dict(n=len(rows), B_queue_median_ms=q[len(q) // 2], B_queue_max_ms=q[-1], B_latency_median_ms=b[len(b) // 2],
                explanation_identical=sum(r["A_expl_same"] for r in rows),
                labels_same=sum(r["B_label"] == r["B_label_alone"] for r in rows),
                max_abs_score_diff=max(abs((r["B_score"] or 0) - (r["B_score_alone"] or 0)) for r in rows))
    (out / "preempt_probe.json").write_text(json.dumps(dict(summary=summ, rows=rows), indent=1, ensure_ascii=False))
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
