"""A4b §3 (thăm dò, post-hoc, chỉ DEV): độ nhạy điểm expert theo margin cắt mặt.

  crop   (env FFPPCrop): lấy FFPP_dev trong mẫu A4a (eval_runs/v6/a4a_flip/sample.csv), 2 frame/video (seed 20261211);
         giải mã đúng frame từ video FF++ c23 (đọc tuần tự), cắt bằng hàm của ffpp_final/run.py với scale
         1.25 / 1.30 / 1.35 (1.30 phải trùng crop gốc — kiểm), ghi ~/hoangan/datasets/DEV_CROPVAR_V6/s<scale>/...
  score  (env X2DFD): 4 expert qua ExpertClient của web trên CPU (như A4a; so sánh giữa các biến thể cùng CPU).
  analyse (.venv-test): AUC blending raw và M2 (cal của expert P0 đã chọn, Router giữ nguyên) theo biến thể;
         bootstrap theo video; |Δ cal| so với 1.30.

    python tools/v6/a4b_crop_variants.py crop|score|analyse --out DIR
"""
import argparse
import asyncio
import csv
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VAR = Path("/home/aiotlab/hoangan/datasets/DEV_CROPVAR_V6")
SRC = Path("/home/aiotlab/hoangan/datasets/FaceForensicsC23/FaceForensics++_C23")
SCALES = ["1.25", "1.30", "1.35"]
EXPERTS = ["blending", "diffusion", "frequency", "texture"]


def var_path(scale, p):
    return VAR / f"s{scale}" / Path(p).relative_to("/home/aiotlab/hoangan/datasets/FaceForensicsC23/FFPP_X2DFD32_CROPPED")


def video_of(p):
    m = re.search(r"FFPP_X2DFD32_CROPPED/([^/]+)/(real__(\d{3})|fake__(\w+?)__(\d{3}_\d{3}))/(\d+)\.png$", p)
    if m.group(3):
        return SRC / "real" / f"{m.group(3)}.mp4", int(m.group(6))
    return SRC / "fake" / m.group(4) / f"{m.group(5)}.mp4", int(m.group(6))


def crop(o):
    import cv2
    import numpy as np
    sys.argv = ["x"]
    sys.path.insert(0, str(REPO / "tools/v6"))
    import author_sft_frames as A
    s = [r for r in csv.DictReader(open("/home/aiotlab/hoangan/eval_runs/v6/a4a_flip/sample.csv")) if r["dataset"] == "FFPP_dev"]
    groups = {}
    for r in s:
        groups.setdefault(r["video"], []).append(r)
    rng = np.random.default_rng(20261211)
    sel = []
    for v in sorted(groups):
        g = groups[v]
        sel += [g[i] for i in np.sort(rng.choice(len(g), min(2, len(g)), replace=False))]
    by_video = {}
    for r in sel:
        vp, idx = video_of(r["image_path"])
        by_video.setdefault(vp, []).append((idx, r))
    rows = []
    for vp, items in sorted(by_video.items()):
        want = {i: r for i, r in items}
        cap, idx = cv2.VideoCapture(str(vp)), 0
        while want:
            ret, frame = cap.read()
            if not ret:
                break
            if idx in want:
                r = want.pop(idx)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                faces = A.detector(rgb, 1)
                st = {}
                if faces:
                    face = max(faces, key=lambda f: f.width() * f.height())
                    lm = A.get_keypts(rgb, face)
                    for sc in SCALES:
                        c = cv2.cvtColor(A.align_crop(rgb, lm, outsize=(256, 256), scale=float(sc)), cv2.COLOR_RGB2BGR)
                        q = var_path(sc, r["image_path"])
                        q.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(q), c)
                        st[sc] = str(q)
                    ref = cv2.imread(r["image_path"])
                    st["d130"] = int(np.abs(cv2.imread(st["1.30"]).astype(int) - ref.astype(int)).max())
                rows.append(dict(image_path=r["image_path"], video=r["video"], label=r["label"], P0_expert=r["P0_expert"],
                                 **{f"p{k}": st.get(k, "") for k in SCALES}, d130=st.get("d130", "")))
            idx += 1
        cap.release()
    with open(o / "variants.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    d = [r["d130"] for r in rows if r["d130"] != ""]
    print(len(rows), "no_face", sum(r["p1.30"] == "" for r in rows), "1.30 vs stored max|Δ| =", max(d) if d else None)


def score(o):
    os.environ.update(EXPERT_PERSISTENT_WORKERS="true", EXPERT_WORKER_DEVICE="cpu",
                      EXPERT_CPU_THREADS=os.environ.get("A4B_THREADS", "8"), RUN_MODE="live")
    sys.path.insert(0, str(REPO))
    from web.model_worker.expert_client import ExpertClient
    rows = [r for r in csv.DictReader(open(o / "variants.csv")) if r["p1.30"]]
    out = o / "scores.csv"
    done = {(r["expert"], r["path"]) for r in csv.DictReader(open(out))} if out.exists() else set()
    fh = open(out, "a", newline="")
    w = csv.writer(fh)
    if not done:
        w.writerow(["expert", "path", "raw", "cal"])
    ec = ExpertClient()

    async def go():
        for e in EXPERTS:
            todo = [r[f"p{s}"] for r in rows for s in SCALES if (e, r[f"p{s}"]) not in done]
            for i in range(0, len(todo), 64):
                res = await ec.compute_expert_scores_batch(e, [Path(p) for p in todo[i:i + 64]])
                for p, (raw, cal) in res.items():
                    w.writerow([e, str(p), raw, cal])
                fh.flush()
                print(e, i + len(todo[i:i + 64]), "/", len(todo), flush=True)
        await ExpertClient.stop_persistent_workers()
    asyncio.run(go())


def analyse(o):
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(REPO / "tools/v5"))
    import step1_analysis as S
    v = pd.read_csv(o / "variants.csv").dropna(subset=["p1.30"])
    sc = pd.read_csv(o / "scores.csv").drop_duplicates(["expert", "path"], keep="last")
    cols = []
    for s in SCALES:
        for e in EXPERTS:
            g = sc[sc.expert == e].set_index("path")
            v[f"{e}_raw_{s}"], v[f"{e}_cal_{s}"] = v[f"p{s}"].map(g.raw), v[f"p{s}"].map(g.cal)
        v[f"M2_{s}"] = np.choose(v.P0_expert.map(EXPERTS.index).to_numpy(), [v[f"{e}_cal_{s}"].to_numpy() for e in EXPERTS])
        cols += [f"blending_raw_{s}", f"M2_{s}"]
    res = S.analyse(v, cols, {}, {c: 0.5 for c in cols}, "frame")
    out = {"n": len(v), "videos": int(v.video.nunique())}
    L = ["# A4b độ nhạy margin cắt mặt (thăm dò, post-hoc; FFPP_dev, CPU)", "", f"{out}", "",
         "| Điểm | margin | AUC | Δ so với ×1,30 [CI95] | median / p95 \\|Δ cal\\| so với ×1,30 |", "|---|---|---|---|---|"]
    for b in ("blending_raw", "M2"):
        for s in SCALES:
            c, r = f"{b}_{s}", f"{b}_1.30"
            d = res["boot"][(c, "auc")] - res["boot"][(r, "auc")]
            lo, hi = np.percentile(d, [2.5, 97.5])
            calc = f"M2_{s}" if b == "M2" else f"blending_cal_{s}"
            calr = "M2_1.30" if b == "M2" else "blending_cal_1.30"
            dc = (v[calc] - v[calr]).abs()
            out[c] = dict(auc=res["point"][(c, "auc")], d=res["point"][(c, "auc")] - res["point"][(r, "auc")], lo=float(lo), hi=float(hi),
                          dcal_median=float(dc.median()), dcal_p95=float(dc.quantile(.95)))
            L.append(f"| {b} | ×{s} | {res['point'][(c, 'auc')] * 100:.2f} | {out[c]['d'] * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}] | "
                     f"{dc.median():.4f} / {dc.quantile(.95):.4f} |")
    (o / "result.json").write_text(json.dumps(out, indent=1))
    (o / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["crop", "score", "analyse"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"crop": crop, "score": score, "analyse": analyse}[a.cmd](a.out)
