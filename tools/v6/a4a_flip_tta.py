"""A4a (thăm dò, chọn chỉ trên DEV): TTA lật ngang cho 4 expert — điểm = trung bình (ảnh gốc, ảnh lật).

  select (.venv-test): mẫu DEV = FFPP_dev 4 frame/video (seed 20261211) ∪ DFF_val (mọi ảnh); ghi sample.csv
                       và ảnh lật (PNG, ImageOps.mirror) vào ~/hoangan/datasets/DEV_FLIP_V6/.
  score  (env X2DFD):  ExpertClient của web, worker persistent trên CPU (EXPERT_WORKER_DEVICE=cpu, CUDA ẩn) ⇒ raw và
                       cal y như web; chấm cả ảnh gốc và ảnh lật (cùng thiết bị ⇒ so sánh công bằng); ghi scores.csv.
  analyse (.venv-test): AUC từng expert (raw gốc vs trung bình raw) và hệ M2 (cal của expert Router P0 chọn:
                       gốc vs trung bình cal); bootstrap 1.000 lần theo video, seed 20261001.
P0 (LLaVA) không TTA: cần GPU lớn.

    python tools/v6/a4a_flip_tta.py select|score|analyse --out DIR
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FLIP = Path("/home/aiotlab/hoangan/datasets/DEV_FLIP_V6")
EXPERTS = ["blending", "diffusion", "frequency", "texture"]


def flip_path(p):
    return FLIP / p.lstrip("/")


def select(o):
    import numpy as np
    import pandas as pd
    from PIL import Image, ImageOps
    sys.path.insert(0, str(REPO / "tools/v5"))
    import step1_analysis as S
    d = S.load()
    d = d[d.dev].drop_duplicates("image_path")
    rng = np.random.default_rng(20261211)
    ff = d[d.dataset == "FFPP_dev"]
    keep = []
    for v, g in ff.groupby("video", sort=True):
        keep += g.image_path.iloc[np.sort(rng.choice(len(g), min(4, len(g)), replace=False))].tolist()
    s = pd.concat([ff[ff.image_path.isin(keep)], d[d.dataset == "DFF_val"]])
    s = s[["dataset", "video", "label", "image_path", "P0_expert", "P0_cal"]].reset_index(drop=True)
    for p in s.image_path:
        q = flip_path(p)
        if not q.exists():
            q.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(p) as im:
                ImageOps.mirror(im.convert("RGB")).save(q)
    s["flip_path"] = [str(flip_path(p)) for p in s.image_path]
    s.to_csv(o / "sample.csv", index=False)
    print(len(s), s.dataset.value_counts().to_dict())


def score(o):
    os.environ.update(EXPERT_PERSISTENT_WORKERS="true", EXPERT_WORKER_DEVICE="cpu",
                      EXPERT_CPU_THREADS=os.environ.get("A4A_THREADS", "6"), RUN_MODE="live")
    sys.path.insert(0, str(REPO))
    import csv
    from web.model_worker.expert_client import ExpertClient
    rows = list(csv.DictReader(open(o / "sample.csv")))
    out = o / "scores.csv"
    done = set()
    if out.exists():
        done = {(r["expert"], r["path"]) for r in csv.DictReader(open(out))}
    fh = open(out, "a", newline="")
    w = csv.writer(fh)
    if not done:
        w.writerow(["expert", "path", "raw", "cal"])
    ec = ExpertClient()

    async def go():
        for e in EXPERTS:
            todo = [p for r in rows for p in (r["image_path"], r["flip_path"]) if (e, p) not in done]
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
    s = pd.read_csv(o / "sample.csv")
    sc = pd.read_csv(o / "scores.csv").drop_duplicates(["expert", "path"], keep="last")
    for e in EXPERTS:
        g = sc[sc.expert == e].set_index("path")
        for k in ("raw", "cal"):
            s[f"{e}_{k}"] = s.image_path.map(g[k])
            s[f"{e}_{k}_flip"] = s.flip_path.map(g[k])
            s[f"{e}_{k}_tta"] = (s[f"{e}_{k}"] + s[f"{e}_{k}_flip"]) / 2
    pick = lambda suf: np.choose(s.P0_expert.map(EXPERTS.index).to_numpy(), [s[f"{e}_cal{suf}"].to_numpy() for e in EXPERTS])
    s["M2"], s["M2_tta"] = pick(""), pick("_tta")
    s["M2_check"] = (s.M2 - s.P0_cal).abs()
    cols = [f"{e}_raw" for e in EXPERTS] + [f"{e}_raw_tta" for e in EXPERTS] + ["M2", "M2_tta"]
    res_all = {"n": len(s), "missing": int(s[cols].isna().sum().sum()), "M2_vs_P0_cal_max_abs": float(s.M2_check.max())}
    L = ["# A4a TTA lật ngang (thăm dò, post-hoc; DEV)", "", f"{res_all}", "",
         "| Tập | Điểm | AUC gốc | AUC TTA | Δ [CI95] |", "|---|---|---|---|---|"]
    for ds in ["FFPP_dev", "DFF_val"]:
        g = s[s.dataset == ds].dropna(subset=cols)
        lvl = "frame"
        res = S.analyse(g, cols, {}, {c: 0.5 for c in cols}, lvl)
        for base in [f"{e}_raw" for e in EXPERTS] + ["M2"]:
            t = base + "_tta" if base != "M2" else "M2_tta"
            d = res["boot"][(t, "auc")] - res["boot"][(base, "auc")]
            lo, hi = np.percentile(d, [2.5, 97.5])
            a0, a1 = res["point"][(base, "auc")], res["point"][(t, "auc")]
            res_all[f"{ds}|{base}"] = dict(auc=a0, auc_tta=a1, d=a1 - a0, lo=float(lo), hi=float(hi))
            L.append(f"| {ds} | {base} | {a0 * 100:.2f} | {a1 * 100:.2f} | {(a1 - a0) * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}] |")
    (o / "result.json").write_text(json.dumps(res_all, indent=1))
    (o / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "score", "analyse"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"select": select, "score": score, "analyse": analyse}[a.cmd](a.out)
