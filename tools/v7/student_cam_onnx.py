"""Addon 0.4.0: student.onnx + a 'cam' output (class activation map), WEIGHTS UNCHANGED.

The student head is GlobalAveragePool -> Flatten -> Gemm(w [1,1280], b) = z (fake logit). A 1x1 Conv with the same w on the
pre-pool feature map F [1,1280,7,7] gives cam[i,j] = w . F[:, i, j], so mean(cam) + b == z exactly (for GAP + linear heads
CAM equals Grad-CAM up to a constant). Nothing else in the graph changes, so 'logits' is bit-identical.

    .venv-onnx/bin/python tools/v7/student_cam_onnx.py --in student.onnx --out student_cam.onnx [--check-dir DIR_OF_JPG]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def build(src, dst):
    m = onnx.load(src)
    g = m.graph
    gemm = [n for n in g.node if n.op_type == "Gemm"]
    assert len(gemm) == 1, "expected one Gemm (classifier)"
    prod = {o: n for n in g.node for o in n.output}
    flat = prod[gemm[0].input[0]]
    gap = prod[flat.input[0]]
    assert flat.op_type == "Flatten" and gap.op_type == "GlobalAveragePool", (flat.op_type, gap.op_type)
    gap = [gap]                                   # head GAP (the SE blocks have their own GAPs)
    feat = gap[0].input[0]
    init = {i.name: i for i in g.initializer}
    w = numpy_helper.to_array(init[gemm[0].input[1]])
    assert w.shape == (1, 1280), w.shape
    g.initializer.append(numpy_helper.from_array(w.reshape(1, 1280, 1, 1).astype(np.float32), "cam_w"))
    g.node.append(helper.make_node("Conv", [feat, "cam_w"], ["cam"], name="cam_conv", kernel_shape=[1, 1]))
    g.output.append(helper.make_tensor_value_info("cam", onnx.TensorProto.FLOAT, ["n", 1, 7, 7]))
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    return float(numpy_helper.to_array(init[gemm[0].input[2]])[0])


def check(src, dst, bias, img_dir):
    import onnxruntime as ort
    a = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    xs = [rng.normal(size=(1, 3, 224, 224)).astype(np.float32) for _ in range(8)]
    if img_dir:
        from PIL import Image
        mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
        for p in sorted(Path(img_dir).glob("*"))[:40]:
            im = np.asarray(Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR), np.float32) / 255
            xs.append(((im - mean) / std).transpose(2, 0, 1)[None].astype(np.float32))
    worst_logit, worst_cam = 0.0, 0.0
    for x in xs:
        la = a.run(["logits"], {"input": x})[0]
        lb, cam = b.run(["logits", "cam"], {"input": x})
        worst_logit = max(worst_logit, float(np.abs(la - lb).max()))
        worst_cam = max(worst_cam, float(abs(cam.mean() + bias - lb[0, 1])))
    return dict(n_inputs=len(xs), max_abs_logit_diff=worst_logit, max_abs_mean_cam_plus_b_minus_z=worst_cam)


ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--check-dir")
a = ap.parse_args()
bias = build(a.src, a.out)
r = check(a.src, a.out, bias, a.check_dir)
r.update(out=a.out, size=Path(a.out).stat().st_size, sha256=hashlib.sha256(Path(a.out).read_bytes()).hexdigest())
print(json.dumps(r, indent=1))
assert r["max_abs_logit_diff"] == 0.0 and r["max_abs_mean_cam_plus_b_minus_z"] < 1e-3
