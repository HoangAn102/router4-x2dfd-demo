"""Persistent expert worker (V5): keeps expert models loaded between requests.

Replaces one-subprocess-per-request (router8_x2crop/run_{x2,frequency,texture}.py) with one long-lived
process per expert runtime (the experts live in three different conda envs):

    x2python   expert_worker_cli.py --experts blending  --root X2DFD_PROJECT_ROOT   (one process per expert:
    x2python   expert_worker_cli.py --experts diffusion --root X2DFD_PROJECT_ROOT    sharing changes numerics)
    freqpython expert_worker_cli.py --experts frequency          --root DFFREQ_PROJECT_ROOT
    texpython  expert_worker_cli.py --experts texture            --root TEXTURE_PROJECT_ROOT

Model loading and preprocessing are copied from the subprocess wrappers (same weights, transforms, batch
sizes, output head); DataLoader workers are not used (num_workers=0), which does not change the tensors.

Protocol (one JSON object per line):
    stdin : {"expert": "blending", "paths": ["/abs/a.png", ...]}
    stdout: {"ok": true, "scores": {"/abs/a.png": 0.123, ...}}  |  {"ok": false, "error_type": ..., "error": ...}
On start the worker loads every listed expert, then prints {"ok": true, "ready": [...], "load_s": {...}}.
Anything the models print goes to stderr (fd 1 is redirected); only protocol lines go to stdout.
Python 3.8 compatible (TextureExpert env).
--device cpu (V5, EXPERT_WORKER_DEVICE): same models/preprocessing on CPU; the client also hides the GPU
(CUDA_VISIBLE_DEVICES=""). Default cuda keeps the original code path.
"""
import argparse
import json
import os
import sys
import time
import traceback
import types
from pathlib import Path

# protocol stream = original stdout; everything else printed (Python or C level) -> stderr
PROTO = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr


def send(obj):
    PROTO.write(json.dumps(obj) + "\n")
    PROTO.flush()


class X2Expert:
    """blending / diffusion: X2DFD utils.model_scoring providers, args as run_x2.py."""

    def __init__(self, name, root, device="cuda"):
        self.pin = device != "cpu"
        dev = "cuda:0" if device != "cpu" else "cpu"
        if "utils" not in sys.modules:  # run_x2.py: avoid the LLaVA import in utils/__init__.py
            pkg = types.ModuleType("utils")
            pkg.__path__ = [str(Path(root) / "utils")]
            sys.modules["utils"] = pkg
        from utils.model_scoring import get_provider
        if name == "blending":
            self.bs = 32
            self.provider = get_provider("blending", model_name="swinv2_base_window16_256",
                                         weights_path="weights/blending_models/best_gf.pth", img_size=256,
                                         num_class=2, device=dev, batch_size=32, num_workers=0, pin_memory=self.pin)
        else:
            self.bs = 8
            self.provider = get_provider("diffusion_detector", weights_dir="weights", model="ours-sync",
                                         device=dev, batch_size=8, num_workers=0, pin_memory=self.pin,
                                         compile_model=False)

    def score(self, paths):
        res = self.provider.compute_scores(paths, batch_size=self.bs, num_workers=0, pin_memory=self.pin)
        out = {}
        for p in paths:
            obj = res.get(p)
            if obj is not None and obj.score is not None:
                out[p] = float(obj.score)
        return out


class FrequencyExpert:
    """DFFreq ResNet-50, as run_frequency.py."""

    def __init__(self, root, device="cuda", pad_to=64):
        import torch
        from torchvision import transforms
        sys.path.insert(0, str(root))
        from networks.resnet import resnet50
        model = resnet50(num_classes=1)
        state = torch.load("checkpoints/model_epoch_last.pth", map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
        self.cpu = device == "cpu"
        self.model = (model if self.cpu else model.cuda()).eval()
        self.tfm = transforms.Compose([
            transforms.CenterCrop(256), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.torch = torch
        self.PAD_TO = 64
        self.selfcheck = None
        if int(pad_to) != 64:
            self.selfcheck = self.check_pad(int(pad_to))
            if self.selfcheck["pass"]:
                self.PAD_TO = int(pad_to)
            if not self.cpu:
                # the pad-64 reference pass of the self-check leaves batch-64 blocks in the caching allocator
                torch.cuda.empty_cache()

    # V6 VRAM: batch >= 8 already uses the same cuFFT regime as 64 (eval_runs/v5_freq_batch: pad8 vs pad64 max
    # |Δ raw| 5.5e-5, |Δ calibrated| 1.6e-10 on 40 DEV images) at ~1/8 of the activation memory. Self-check at start:
    # 16 seeded synthetic images scored one by one padded to `pad_to` vs padded to 64; any |Δ sigmoid| > tol ⇒ keep 64.
    SELFCHECK_TOL = 1e-4
    PAD_TO = 64  # class default (instances may lower it to 8 after a passing self-check)

    def _synthetic(self, n=16, size=256, seed=20261211):
        import numpy as np
        from PIL import Image
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:size, 0:size] / size
        ims = []
        for _ in range(n):
            a, b, c = rng.uniform(0, 1, 3)
            base = np.stack([np.sin(2 * np.pi * (a * xx + b * yy) + k) for k in range(3)], -1) * 0.35 + 0.5
            img = np.clip(base + rng.normal(0, c * 0.15, (size, size, 3)), 0, 1)
            ims.append(Image.fromarray((img * 255).astype("uint8")))
        return ims

    def _score_tensors(self, xs, pad_to):
        torch, out = self.torch, []
        with torch.no_grad():
            for x in xs:
                b = x.unsqueeze(0)
                b = torch.cat([b, b.new_zeros((pad_to - 1,) + tuple(b.shape[1:]))])
                b = b if self.cpu else b.cuda(non_blocking=True)
                out.append(float(torch.sigmoid(self.model(b)).flatten()[0].cpu()))
        return out

    def check_pad(self, pad_to):
        xs = [self.tfm(im) for im in self._synthetic()]
        a, b = self._score_tensors(xs, pad_to), self._score_tensors(xs, 64)
        d = max(abs(u - v) for u, v in zip(a, b))
        return {"pad_to": pad_to, "n": len(xs), "max_abs": d, "tol": self.SELFCHECK_TOL, "pass": d <= self.SELFCHECK_TOL}

    # V5 F1/P1: DFFreq's phase attention makes the k=0 / k=W/2 spectrum columns non-Hermitian, and cuFFT's irfft2
    # treats them differently for batch < 8 vs >= 8 (score difference up to 0.09). Calibrator V3, the Router
    # teacher and R6/E2 were all scored by run_frequency.py in batches of 64, so every chunk is zero-padded to 64
    # (scores of the padding are dropped). Padded single images reproduce the batch-64 scores exactly
    # (eval_runs/v5_freq_batch/FINDINGS.md).
    def pad(self, x):
        n = x.shape[0]
        if n < self.PAD_TO:
            x = self.torch.cat([x, x.new_zeros((self.PAD_TO - n,) + tuple(x.shape[1:]))])
        return x

    def score(self, paths):
        from PIL import Image
        torch, out = self.torch, {}
        with torch.no_grad():
            for i in range(0, len(paths), self.PAD_TO):
                chunk = paths[i:i + self.PAD_TO]
                x = torch.stack([self.tfm(Image.open(p).convert("RGB")) for p in chunk])
                x = self.pad(x)
                x = x if self.cpu else x.cuda(non_blocking=True)
                scores = torch.sigmoid(self.model(x)).flatten().cpu().tolist()
                for p, s in zip(chunk, scores[:len(chunk)]):
                    out[p] = float(s)
        return out


class TextureExpert:
    """Gram-Net (stylegan-ffhq.pth), as run_texture.py: the model is the pickled module demo.py loads
    with torch.load('stylegan-ffhq.pth'); cv2 BGR, resize 512 linear, float32, no normalisation; class 0 = fake."""

    def __init__(self, root, device="cuda"):
        import torch
        sys.path.insert(0, str(root))
        import resnet18_gram  # noqa: F401  (class of the pickled model)
        self.cpu = device == "cpu"
        model = torch.load("stylegan-ffhq.pth", map_location="cpu") if self.cpu else torch.load("stylegan-ffhq.pth")
        if not isinstance(model, torch.nn.Module):
            raise RuntimeError("stylegan-ffhq.pth is not a pickled nn.Module")
        self.model = (model if self.cpu else model.cuda()).eval()
        self.torch = torch

    def score(self, paths):
        import cv2
        import numpy as np
        import torch.nn.functional as F
        torch, out = self.torch, {}
        with torch.no_grad():
            for i in range(0, len(paths), 16):
                chunk, arrs = paths[i:i + 16], []
                for p in chunk:
                    im = cv2.imread(p, cv2.IMREAD_COLOR)
                    if im is None:
                        raise RuntimeError(p)
                    im = cv2.resize(im, (512, 512), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                    arrs.append(torch.from_numpy(np.transpose(im, (2, 0, 1))))
                x = torch.stack(arrs)
                o = self.model(x if self.cpu else x.cuda(non_blocking=True))
                if isinstance(o, (tuple, list)):
                    o = o[0]
                s = F.softmax(o, dim=1)[:, 0] if (o.ndim == 2 and o.shape[1] >= 2) else torch.sigmoid(o.reshape(-1))
                for p, v in zip(chunk, s.detach().cpu().tolist()):
                    out[p] = float(v)
        return out


def build(name, root, device="cuda", freq_pad=64):
    if name in ("blending", "diffusion"):
        return X2Expert(name, root, device)
    if name == "frequency":
        return FrequencyExpert(root, device, freq_pad)
    if name == "texture":
        return TextureExpert(root, device)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", required=True, help="comma list, all from one runtime")
    ap.add_argument("--root", required=True, help="expert project root (cwd of the subprocess wrapper)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (cpu device; 0 = torch default)")
    ap.add_argument("--freq-pad", type=int, default=64, choices=[8, 64], help="frequency batch padding (8 needs self-check)")
    a = ap.parse_args()
    if a.device == "cpu" and a.threads > 0:
        import torch
        torch.set_num_threads(a.threads)
    os.chdir(a.root)
    sys.path.insert(0, a.root)
    experts, load_s = {}, {}
    try:
        for name in a.experts.split(","):
            t0 = time.time()
            experts[name] = build(name, a.root, a.device, a.freq_pad)
            load_s[name] = round(time.time() - t0, 3)
    except Exception as e:
        traceback.print_exc()
        send({"ok": False, "error_type": type(e).__name__, "error": str(e)})
        return 1
    hello = {"ok": True, "ready": sorted(experts), "load_s": load_s, "pid": os.getpid(), "device": a.device}
    if "frequency" in experts:
        hello["freq_pad"] = experts["frequency"].PAD_TO
        hello["freq_selfcheck"] = experts["frequency"].selfcheck
    send(hello)
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            name, paths = req["expert"], [str(p) for p in req["paths"]]
            if name not in experts:
                raise KeyError(f"expert {name} not loaded here ({sorted(experts)})")
            t0 = time.time()
            scores = experts[name].score(paths)
            send({"ok": True, "scores": scores, "seconds": round(time.time() - t0, 4)})
        except Exception as e:
            traceback.print_exc()
            send({"ok": False, "error_type": type(e).__name__, "error": str(e)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
