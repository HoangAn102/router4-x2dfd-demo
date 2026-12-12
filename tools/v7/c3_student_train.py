"""PREREG_V7_ADDON §2 (+ amendment): distil P0 into torchvision EfficientNet-B0 (IMAGENET1K_V1).

  train  --teacher results_P0_train.csv --frames frames_train.csv --out DIR   (checkpoint by DEV-dlib AUC)
  export --ckpt DIR/best.pt --out DIR/student.onnx
Input: crop → resize 224, ImageNet norm. Loss BCE(logit, P0 soft label). Seed 20261001.
Run with X2DFD python (torch 2.1.2, torchvision 0.16.2; read-only use of the env).
"""
import argparse, io, json, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

SEED = 20261001
DEV_FRAMES = "/home/aiotlab/hoangan/eval_runs/v6/v6l2/frames.csv"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class JpegResize:
    """JPEG q 50-95 (p 0.5); downscale 0.5-1 then upscale back (p 0.3)."""
    def __init__(self, rng=random): self.rng = rng  # global `random`: torch seeds it per DataLoader worker
    def __call__(self, im):
        if self.rng.random() < 0.3:
            k = self.rng.uniform(0.5, 1.0); w, h = im.size
            im = im.resize((max(1, int(w * k)), max(1, int(h * k))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
        if self.rng.random() < 0.5:
            b = io.BytesIO(); im.save(b, "JPEG", quality=self.rng.randint(50, 95)); b.seek(0); im = Image.open(b).convert("RGB")
        return im


class DS(Dataset):
    def __init__(self, paths, targets, train):
        self.p, self.t, self.train = list(paths), np.asarray(targets, np.float32), train
        self.aug = T.Compose([JpegResize(), T.RandomResizedCrop(224, scale=(0.8, 1.0)), T.RandomHorizontalFlip(),
                              T.ToTensor(), T.Normalize(MEAN, STD)])
        self.ev = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        im = Image.open(self.p[i]).convert("RGB")
        return (self.aug if self.train else self.ev)(im), self.t[i]


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True); r = (np.bincount(inv, r) / cnt)[inv]
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def model():
    m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    return m


@torch.no_grad()
def predict(m, loader, dev):
    m.eval(); out = []
    for x, _ in loader:
        out.append(torch.sigmoid(m(x.to(dev, non_blocking=True)).float().squeeze(1)).cpu().numpy())
    return np.concatenate(out)


def train(a):
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tea = pd.read_csv(a.teacher); fr = pd.read_csv(a.frames)
    d = fr.merge(tea[["image_path", "V3_fake"]], on="image_path")
    d = d[d.V3_fake.notna()]
    dv = pd.read_csv(DEV_FRAMES); dv = dv[dv.dataset.isin(["FFPP_dev", "DFF_val"])]
    assert not set(dv.image_path) & set(d.image_path), "DEV leak"
    dev = "cuda"
    tl = DataLoader(DS(d.image_path, d.V3_fake, True), batch_size=128, shuffle=True, num_workers=8, pin_memory=True, drop_last=True,
                    generator=torch.Generator().manual_seed(SEED))
    vl = DataLoader(DS(dv.image_path, dv.label, False), batch_size=256, shuffle=False, num_workers=8, pin_memory=True)
    m = model().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(tl))
    lossf = nn.BCEWithLogitsLoss(); scaler = torch.cuda.amp.GradScaler()
    hist, best = [], -1
    for ep in range(a.epochs):
        m.train(); t0 = time.time(); tot = 0.0
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(m(x).squeeze(1).float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        s = predict(m, vl, dev); a_dev = auc(dv.label.values, s)
        hist.append(dict(epoch=ep + 1, loss=tot / len(tl), dev_auc=a_dev, sec=round(time.time() - t0, 1),
                         vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
        print(json.dumps(hist[-1]), flush=True)
        if a_dev > best:
            best = a_dev; torch.save(m.state_dict(), out / "best.pt")
            pd.DataFrame(dict(image_path=dv.image_path, label=dv.label, dataset=dv.dataset, video=dv.video, student=s)).to_csv(out / "dev_dlib_scores.csv", index=False)
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    (out / "train_report.json").write_text(json.dumps(dict(n_train=int(len(d)), best_dev_auc=best,
                                                           best_epoch=int(max(hist, key=lambda h: h["dev_auc"])["epoch"])), indent=1))


def export(a):
    m = model(); m.load_state_dict(torch.load(a.ckpt, map_location="cpu")); m.eval()

    class Wrap(nn.Module):  # output logits [N, 2] = [0, z] so softmax[1] = sigmoid(z) (same contract as blending.onnx)
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x):
            z = self.m(x); return torch.cat([torch.zeros_like(z), z], 1)
    torch.onnx.export(Wrap(m), torch.zeros(1, 3, 224, 224), a.out, input_names=["input"], output_names=["logits"],
                      opset_version=17, dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}})
    print(a.out, Path(a.out).stat().st_size)


ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
p = sp.add_parser("train"); p.add_argument("--teacher", required=True); p.add_argument("--frames", required=True)
p.add_argument("--out", required=True); p.add_argument("--epochs", type=int, default=12)
p = sp.add_parser("export"); p.add_argument("--ckpt", required=True); p.add_argument("--out", required=True)
a = ap.parse_args(); {"train": train, "export": export}[a.cmd](a)
