"""V6 Task 4: xuất tầng 1 (Router EfficientNet-B0 + expert blending SwinV2-B) sang ONNX, kiểm tương đương trên CPU.

- Router: checkpoint V3 (web config ROUTER_CHECKPOINT), tiền xử lý Resize(256) → CenterCrop(224) → ImageNet norm.
- blending: X2DFD weights/blending_models/best_gf.pth (timm swinv2_base_window16_256), cv2 RGB → Resize((256,256)) → ImageNet norm;
  điểm = softmax[:, 1]. Calibrator isotonic V3 blending xuất ra JSON (X_thresholds_, y_thresholds_, clip).
- Kiểm: cùng tensor đầu vào, PyTorch CPU fp32 so với onnxruntime CPU (fp32 và int8 động) trên 40 ảnh DEV (v5_timing_after_pad64/images.csv).
Chạy trong ~/hoangan/.venv-onnx (system-site-packages X2DFD + onnx 1.17, onnxruntime 1.20.1 riêng). Không dùng GPU.

    ~/hoangan/.venv-onnx/bin/python tools/v6/onnx_tier1_export.py --out ~/hoangan/eval_runs/v6/onnx_tier1
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0

ROUTER = "/home/aiotlab/hoangan/outputs/ROUTER4_V3_20261030/03_router/run_effb0_4domain_V3/best.pt"
BLEND = "/home/aiotlab/hoangan/projects/X2DFD/weights/blending_models/best_gf.pth"
CAL = "/home/aiotlab/hoangan/outputs/ROUTER4_V3_20261030/01_calibrators/calibrators_V3.joblib"
IMGS = "/home/aiotlab/hoangan/eval_runs/v5_timing_after_pad64/images.csv"
EXPERTS = ["blending", "diffusion", "frequency", "texture"]
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
T_ROUTER = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), NORM])
T_BLEND = transforms.Compose([transforms.ToPILImage(), transforms.Resize((256, 256)), transforms.ToTensor(), NORM])


def router_model():
    m = efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 4)
    ck = torch.load(ROUTER, map_location="cpu")
    m.load_state_dict(ck.get("model", ck))
    return m.eval()


def blend_model():
    import timm
    m = timm.create_model("swinv2_base_window16_256", pretrained=False, num_classes=2)
    sd = torch.load(BLEND, map_location="cpu")
    if next(iter(sd)).startswith("module."):
        sd = {k[7:]: v for k, v in sd.items()}
    m.load_state_dict(sd)
    return m.eval()


def export(model, x, path, opset=17):
    torch.onnx.export(model, x, str(path), input_names=["input"], output_names=["logits"], opset_version=opset,
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, do_constant_folding=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args().out
    o.mkdir(parents=True, exist_ok=True)
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    torch.set_num_threads(8)
    paths = pd.read_csv(IMGS).image_path.tolist()
    xr = torch.stack([T_ROUTER(Image.open(p).convert("RGB")) for p in paths])
    xb = torch.stack([T_BLEND(cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)) for p in paths])
    np.save(o / "parity_inputs_router.npy", xr.numpy())
    np.save(o / "parity_inputs_blending.npy", xb.numpy())
    rep = {}
    for name, mk, x in (("router", router_model, xr), ("blending", blend_model, xb)):
        m = mk()
        with torch.no_grad():
            ref = m(x).numpy()
        f32 = o / f"{name}.onnx"
        t0 = time.time()
        export(m, x[:1], f32)
        rep[name] = dict(export_s=round(time.time() - t0, 1), onnx_mb=round(f32.stat().st_size / 2**20, 1))
        q8 = o / f"{name}.int8.onnx"
        quantize_dynamic(str(f32), str(q8), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])  # ConvInteger: không có trên CPU EP
        rep[name]["int8_mb"] = round(q8.stat().st_size / 2**20, 1)
        for tag, f in (("fp32", f32), ("int8", q8)):
            s = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
            t0 = time.time()
            got = np.concatenate([s.run(None, {"input": x[i:i + 1].numpy()})[0] for i in range(len(x))])
            dt = (time.time() - t0) / len(x)
            if name == "router":
                pr, pg = torch.softmax(torch.tensor(ref), 1).numpy(), torch.softmax(torch.tensor(got), 1).numpy()
                d = dict(top1_agree=int((pr.argmax(1) == pg.argmax(1)).sum()),
                         max_abs_prob=float(np.abs(pr - pg).max()))
            else:
                pr, pg = torch.softmax(torch.tensor(ref), 1).numpy()[:, 1], torch.softmax(torch.tensor(got), 1).numpy()[:, 1]
                d = dict(max_abs_score=float(np.abs(pr - pg).max()), mean_abs_score=float(np.abs(pr - pg).mean()),
                         side_agree_0p5=int(((pr >= .5) == (pg >= .5)).sum()))
            rep[name][tag] = dict(n=len(x), ort_cpu_ms_per_img=round(dt * 1000, 1), max_abs_logit=float(np.abs(ref - got).max()), **d)
        np.save(o / f"parity_ref_{name}.npy", ref)
        print(name, json.dumps(rep[name]), flush=True)
    cal = joblib.load(CAL)["experts"]["blending"]
    json.dump(dict(x=[float(v) for v in cal.X_thresholds_], y=[float(v) for v in cal.y_thresholds_],
                   out_of_bounds=cal.out_of_bounds, increasing=bool(cal.increasing_)),
              open(o / "calibrator_blending.json", "w"))
    json.dump(dict(experts=EXPERTS, router_preprocess="Resize(256 shorter side, bilinear)+CenterCrop(224)+ImageNet norm",
                   blending_preprocess="Resize((256,256), bilinear)+ImageNet norm", images=[str(p) for p in paths]),
              open(o / "meta.json", "w"), indent=1)
    json.dump(rep, open(o / "parity_cpu.json", "w"), indent=1)


if __name__ == "__main__":
    main()
