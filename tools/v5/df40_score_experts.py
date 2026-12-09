"""PREREG_V5_CONFIRM_DF40 §2: cắt mặt + Router V3 + 4 expert cho DF40 bằng ĐÚNG code của web (commit hiện tại).

  cắt mặt: FaceCropper.crop_face_file_with_detector (FACE_CROP_BACKEND=dlib; dlib → YuNet → Haar), PNG vào
           ~/hoangan/datasets/DF40_unknown/crops/<dataset>/<label>/<stt>.png; NO_FACE ⇒ loại, ghi lại
  Router:  RouterClient.route_image (top-1, confidence, xác suất 4 expert)
  expert:  ExpertClient.compute_expert_scores_batch, EXPERT_PERSISTENT_WORKERS=true, lô 64 (frequency độn 64)
Bỏ các ảnh có trong leak_check.json. Kết quả theo bước, có thể chạy lại tiếp (crops.csv, router.csv, scores.csv).

    cd repo && RUN_MODE=live FACE_CROP_BACKEND=dlib EXPERT_PERSISTENT_WORKERS=true \
      x2python -u tools/v5/df40_score_experts.py --out ~/hoangan/eval_runs/v5_df40
"""
import argparse
import asyncio
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
assert os.environ.get("FACE_CROP_BACKEND") == "dlib" and os.environ.get("EXPERT_PERSISTENT_WORKERS") == "true"
from web.backend.app.config import settings  # noqa: E402
from web.backend.app.services.face_cropper import FaceCropper  # noqa: E402
from web.backend.app.services.media_validator import MediaValidationError  # noqa: E402
from web.model_worker.expert_client import ExpertClient  # noqa: E402
from web.model_worker.router_client import RouterClient  # noqa: E402

EXPERTS = ["blending", "diffusion", "frequency", "texture"]
CROPS = Path("/home/aiotlab/hoangan/datasets/DF40_unknown/crops")


def crop_one(job):
    src, dst = job
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    try:
        _, det = FaceCropper.crop_face_file_with_detector(Path(src), Path(dst))
        return dict(image_path=src, crop_path=dst, detector=det)
    except MediaValidationError:
        return dict(image_path=src, crop_path="", detector="NO_FACE_DETECTED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    assert settings.EXPERT_PERSISTENT_WORKERS and settings.FACE_CROP_BACKEND == "dlib"
    df = pd.read_csv(a.out / "sample.csv")
    leak = json.loads((a.out / "leak_check.json").read_text())
    df = df[~df.image_path.isin({r[2] for r in leak["leaks"]})].reset_index(drop=True)
    rep = {"excluded_leaks": int(leak["n_leaks"]), "input_frames": int(len(df))}

    # 1) cắt mặt (song song, cùng hàm web; mỗi tiến trình nạp dlib riêng)
    cf = a.out / "crops.csv"
    if not cf.exists():
        jobs = [(r.image_path, str(CROPS / r.dataset / str(r.label) / f"{i:06d}.png")) for i, r in df.iterrows()]
        rows, t0 = [], time.time()
        with Pool(a.procs) as pool:
            for k, row in enumerate(pool.imap(crop_one, jobs, chunksize=16)):
                rows.append(row)
                if k % 2000 == 0:
                    print("crop", k, len(jobs), round(time.time() - t0), flush=True)
        pd.DataFrame(rows).to_csv(cf, index=False)
    crops = pd.read_csv(cf).fillna({"crop_path": ""})
    df = df.merge(crops, on="image_path")
    rep["detector"] = {f"{k[0]}/{k[1]}": g.detector.value_counts().to_dict() for k, g in df.groupby(["dataset", "label"])}
    df = df[df.detector != "NO_FACE_DETECTED"].reset_index(drop=True)

    # 2) Router
    rf = a.out / "router.csv"
    if not rf.exists():
        rc, rows = RouterClient(), []
        for i, p in enumerate(df.crop_path):
            e, _alias, conf, margin = rc.route_image(Path(p))
            pr = rc.last_route_diagnostics["probabilities"]
            rows.append(dict(crop_path=p, P0_expert=e, router_conf=conf, margin=margin,
                             **{f"p_{x}": v for x, v in zip(EXPERTS, pr)}))
            if i % 2000 == 0:
                print("router", i, len(df), flush=True)
        pd.DataFrame(rows).to_csv(rf, index=False)
    df = df.merge(pd.read_csv(rf), on="crop_path")

    # 3) 4 expert (lô 64)
    sf = a.out / "scores_raw.csv"
    if not sf.exists():
        ec = ExpertClient()
        out = {}

        async def run():
            try:
                for e in EXPERTS:
                    t0, res = time.time(), {}
                    paths = list(df.crop_path)
                    for i in range(0, len(paths), 64):
                        res.update(await ec.compute_expert_scores_batch(e, [Path(p) for p in paths[i:i + 64]]))
                    out[e] = res
                    print("expert", e, len(res), round(time.time() - t0, 1), flush=True)
            finally:
                await ExpertClient.stop_persistent_workers()

        asyncio.run(run())
        rows = []
        for p in df.crop_path:
            rp = str(Path(p).resolve())
            rows.append(dict(crop_path=p, **{f"score_{e}": out[e][rp][0] for e in EXPERTS},
                             **{f"c_{e}": out[e][rp][1] for e in EXPERTS}))
        pd.DataFrame(rows).to_csv(sf, index=False)
    df = df.merge(pd.read_csv(sf), on="crop_path")
    df["P0_cal"] = np.choose(df.P0_expert.map(EXPERTS.index).to_numpy(), [df[f"c_{e}"].to_numpy() for e in EXPERTS])
    df["split"] = "test"
    df.to_csv(a.out / "scores.csv", index=False)
    rep["scored_frames"] = int(len(df))
    rep["router_dist"] = {d: g.P0_expert.value_counts().to_dict() for d, g in df.groupby("dataset")}
    (a.out / "scores_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
