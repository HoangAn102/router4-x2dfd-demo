# Thử nghiệm ONNX tầng 1 trong trình duyệt (V6 Task 4, THĂM DÒ)

- Xuất mô hình: `tools/v6/onnx_tier1_export.py` (repo main), chạy trong `~/hoangan/.venv-onnx`, chỉ CPU ⇒ `~/hoangan/eval_runs/v6/onnx_tier1/`.
- Đo trong trình duyệt: `node serve_and_run.mjs ONNX_DIR OUT.json`. Dùng onnxruntime-web 1.20.1 (wasm, 4 luồng) trên chrome-headless-shell 1243. Thư viện hệ thống lấy từ `BROWSER_LIBS` (không sudo).
- Tầng 1 ở đây = **Router (EfficientNet-B0) + expert blending (SwinV2-B)**. Ba expert còn lại chưa xuất: frequency (DFFreq, có FFT), diffusion, texture.
- Kết quả 40 ảnh DEV (10/12/2026): xem `eval_runs/v6/REPORT_20261210.md`.
