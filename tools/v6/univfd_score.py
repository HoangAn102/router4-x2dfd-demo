"""V6 3b: chấm ảnh bằng UnivFD (Ojha et al., CVPR 2023; repo WisconsinAIVision/UniversalFakeDetect @030495a, MIT).

CLIP ViT-L/14 (openai, sha256 b8cca3fd…) cố định + lớp tuyến tính pretrained_weights/fc_weights.pth (sha256 47710074…),
tiền xử lý như validate.py của repo: CenterCrop(224) → ToTensor → Normalize(CLIP mean/std). Điểm = sigmoid(logit) = P(giả).
Chạy trong ~/hoangan/.venv-univfd (system-site-packages từ X2DFD + ftfy riêng).

    ~/hoangan/.venv-univfd/bin/python tools/v6/univfd_score.py --frames F.csv --out OUT.csv [--col image_path] [--bs 64]
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

REPO = Path("/home/aiotlab/hoangan/projects/ext/UniversalFakeDetect")
CLIP_ROOT = "/home/aiotlab/hoangan/weights/clip"
MEAN, STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
TF = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def load_model(device="cuda"):
    sys.path.insert(0, str(REPO))
    from models.clip import clip  # vendored openai CLIP
    import torch.nn as nn
    clip_model, _ = clip.load("ViT-L/14", device="cpu", download_root=CLIP_ROOT)
    fc = nn.Linear(768, 1)
    fc.load_state_dict(torch.load(REPO / "pretrained_weights/fc_weights.pth", map_location="cpu"))

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.model, self.fc = clip_model, fc

        def forward(self, x):
            return self.fc(self.model.encode_image(x))

    return M().eval().to(device)


class DS(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return TF(Image.open(self.paths[i]).convert("RGB")), i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--col", default="image_path")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    paths = pd.read_csv(a.frames)[a.col].drop_duplicates().tolist()
    model = load_model()
    dl = torch.utils.data.DataLoader(DS(paths), batch_size=a.bs, num_workers=a.workers)
    out, t0 = [None] * len(paths), time.time()
    with torch.no_grad():
        for k, (x, idx) in enumerate(dl):
            s = torch.sigmoid(model(x.cuda()).float()).flatten().cpu().tolist()
            for i, v in zip(idx.tolist(), s):
                out[i] = v
            if k % 50 == 0:
                print(k * a.bs, len(paths), round(time.time() - t0, 1), flush=True)
    pd.DataFrame({a.col: paths, "score_univfd": out}).to_csv(a.out, index=False)
    print("done", len(paths), round(time.time() - t0, 1), "peak MiB", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    main()
