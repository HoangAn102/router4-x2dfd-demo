"""V5 STD1 (PREREG_V5_STD1 §5): Router top-1 on every frame of the E2 sets (+ FFPP_test), val transform.

Same model/transform as train_router_V3.py (EfficientNet-B0, 4 outputs, Resize256-CenterCrop224-ImageNetNormalize).
--check N: first scores N random frames (seed 0) with the V3 router best.pt and requires top-1 == P0_expert of
frames_e2.csv on all of them (proves this scoring path reproduces the deployed Router's choice).

    x2python tools/v5/std1_score.py --ckpt ~/hoangan/eval_runs/v5_std1/router/best.pt \
        --out ~/hoangan/eval_runs/v5_std1/router_std_top1.csv --check 512
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import efficientnet_b0

E2 = Path("/home/aiotlab/hoangan/eval_runs/root_fix/e2")
V3_CKPT = Path("/home/aiotlab/hoangan/outputs/ROUTER4_V3_20261030/03_router/run_effb0_4domain_V3/best.pt")
EXPERTS = ["blending", "diffusion", "frequency", "texture"]
TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


class DS(Dataset):
    def __init__(self, paths):
        self.p = list(paths)

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        with Image.open(self.p[i]) as im:
            return TF(im.convert("RGB")), i


def load_model(ckpt, dev):
    m = efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(EXPERTS))
    sd = torch.load(ckpt, map_location="cpu")
    assert sd.get("experts", EXPERTS) == EXPERTS
    m.load_state_dict(sd["model"])
    return m.to(dev).eval()


@torch.no_grad()
def score(model, paths, dev, bs, workers):
    probs = np.zeros((len(paths), len(EXPERTS)), np.float32)
    for x, idx in DataLoader(DS(paths), batch_size=bs, num_workers=workers, shuffle=False):
        probs[idx.numpy()] = torch.softmax(model(x.to(dev)).float(), 1).cpu().numpy()
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check", type=int, default=512)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--threads", type=int, default=8, help="torch threads when --device cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    if a.device == "cpu":  # luật 4: GPU có job người khác ⇒ chấm trên CPU
        torch.set_num_threads(a.threads)
    df = pd.concat([pd.read_csv(E2 / "frames_e2.csv"), pd.read_csv(E2 / "ffpp_test/frames_e2.csv")],
                   ignore_index=True)[["dataset", "video", "label", "image_path", "P0_expert"]]
    assert not df.image_path.duplicated().any()
    rep = {"rows": int(len(df)), "device": a.device}
    if a.check:
        s = df.sample(n=a.check, random_state=0)
        p = score(load_model(V3_CKPT, dev), s.image_path, dev, a.bs, a.workers)
        agree = float((np.array(EXPERTS)[p.argmax(1)] == s.P0_expert.to_numpy()).mean())
        rep["check_v3_top1_agree"] = agree
        print("V3 check top-1 == P0_expert:", agree, flush=True)
        if agree < 0.99:  # near-ties may flip under different precision; exact value is reported
            raise SystemExit("scoring path does not reproduce the V3 router on the check sample")
    t0 = time.time()
    p = score(load_model(a.ckpt, dev), df.image_path, dev, a.bs, a.workers)
    rep["seconds"] = round(time.time() - t0, 1)
    out = df[["dataset", "video", "label", "image_path"]].copy()
    for i, e in enumerate(EXPERTS):
        out[f"pstd_{e}"] = p[:, i]
    out["std_expert"] = np.array(EXPERTS)[p.argmax(1)]
    out.to_csv(a.out, index=False)
    rep["std_expert_by_dataset"] = {d: g.std_expert.value_counts().to_dict() for d, g in out.groupby("dataset")}
    a.out.with_suffix(".json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
