"""PREREG_V7_ADDON §2: inputs of P0 for the 30k V3 SFT images, computed with the web's own code.

Router V3 (RouterClient.route_image) → only the routed expert (ExpertClient.compute_expert_scores_batch,
persistent workers, batch 64) → calibrator V3. Images are already crops (as in SFT), so no face crop.
--input CSV (image_path,label,dataset,video) scores any list instead (PREREG_V7_SERVER D2 degraded crops).
Writes OUT/frames_train.csv (or --name) in tools/v3/r6_batched.py format (split=test so that --splits test selects all):
  split,dataset,video,label,image_path,V3_expert,V3_cal
Resumable: router.csv, then experts.csv.

  cd repo && RUN_MODE=live FACE_CROP_BACKEND=dlib EXPERT_PERSISTENT_WORKERS=true \
    x2python -u tools/v7/c3_teacher_frames.py --out ~/hoangan/eval_runs/v7/c3_teacher_p0
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
assert os.environ.get("EXPERT_PERSISTENT_WORKERS") == "true"
from web.model_worker.expert_client import ExpertClient  # noqa: E402
from web.model_worker.router_client import RouterClient  # noqa: E402

SFT = Path("/home/aiotlab/hoangan/outputs/ROUTER4_V3_20261030/05_sft/router4_x2dfd_V3_SFT.json")
EXPERTS = ["blending", "diffusion", "frequency", "texture"]


def sft_table():
    rows = {}
    for x in json.loads(SFT.read_text()):
        ans = x["conversations"][1]["value"]
        m = re.match(r"This image is (real|fake)", ans)
        p = x["image"]
        parts = p.split("/")
        ds = "/".join(parts[5:6]) if len(parts) > 6 else "?"
        video = str(Path(p).parent)
        rows[p] = dict(split="test", dataset=ds, video=video, label=int(m.group(1) == "fake"), image_path=p)
    return pd.DataFrame(rows.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--input", type=Path, help="CSV with image_path,label,dataset,video (default: the 30k V3 SFT images)")
    ap.add_argument("--name", default="frames_train.csv")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.input:
        df = pd.read_csv(a.input)[["image_path", "label", "dataset", "video"]].assign(split="test")
    else:
        df = sft_table()
    rf = a.out / "router.csv"
    if not rf.exists():
        rc, rows, t0 = RouterClient(), [], time.time()
        for i, p in enumerate(df.image_path):
            e, _alias, conf, margin = rc.route_image(Path(p))
            rows.append(dict(image_path=p, V3_expert=e, router_conf=conf))
            if i % 2000 == 0:
                print("router", i, len(df), round(time.time() - t0), flush=True)
        pd.DataFrame(rows).to_csv(rf, index=False)
    df = df.merge(pd.read_csv(rf), on="image_path")
    ef = a.out / "experts.csv"
    if not ef.exists():
        ec, out = ExpertClient(), {}

        async def run():
            try:
                for e in EXPERTS:
                    paths = list(df[df.V3_expert == e].image_path)
                    t0 = time.time()
                    for i in range(0, len(paths), 64):
                        out.update({(e, k): v for k, v in (await ec.compute_expert_scores_batch(e, [Path(p) for p in paths[i:i + 64]])).items()})
                    print("expert", e, len(paths), round(time.time() - t0, 1), flush=True)
            finally:
                await ExpertClient.stop_persistent_workers()

        asyncio.run(run())
        rows = [dict(image_path=p, raw=out[(e, str(Path(p).resolve()))][0], V3_cal=out[(e, str(Path(p).resolve()))][1])
                for p, e in zip(df.image_path, df.V3_expert)]
        pd.DataFrame(rows).to_csv(ef, index=False)
    df = df.merge(pd.read_csv(ef), on="image_path")
    df[["split", "dataset", "video", "label", "image_path", "V3_expert", "V3_cal"]].to_csv(a.out / a.name, index=False)
    rep = dict(n=int(len(df)), by_label=df.label.value_counts().to_dict(), router=df.V3_expert.value_counts().to_dict(),
               by_dataset=df.dataset.value_counts().to_dict())
    (a.out / "frames_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
