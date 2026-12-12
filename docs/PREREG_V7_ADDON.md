# PREREG V7 — Addon: nhỏ, nhanh, chính xác hơn (Phase C2–C3)

Viết và commit 12/12/2026, **trước khi** lượng tử hoá, chưng cất hay chấm.
- Gate do chủ dự án đặt; tài liệu này cố định dữ liệu, cách tính và số lần thử.
- Mọi phân tích khác ghi "thăm dò (post-hoc)".
- Deepfake-Eval-2024 **không** dùng ở đây: chỉ để đánh giá, cấm train.
- DF40 đã xem nhiều lần nên chỉ báo cáo tham khảo, không làm bằng chứng.

## 0. Dữ liệu chung
- **DEV-máy** (`eval_runs/v6/tier1_dev/`):
  - 1.400 frame nguyên khung FFPP_dev (mẫu A4b) + 400 ảnh DFF_val, cắt bằng pipeline trên máy: YuNet → căn 5 điểm → 256;
  - chỉ ảnh thấy mặt.
  - Là thước đo chính của addon, vì addon chạy đúng pipeline này.
- **DEV-dlib:** crop dlib của FFPP_dev ∪ DFF_val trong `eval_runs/v6/v6l2/frames.csv`. Chỉ dùng để chọn checkpoint ở C3(i).
- AUC = frame, gộp FFPP_dev ∪ DFF_val, nhãn gốc. Bootstrap 1.000 lần theo video (DFF: theo ảnh), seed 20261001.
- **Giới hạn đã biết:** checkpoint chọn trên DEV và gate cũng đo trên DEV (DEV-máy ≠ DEV-dlib về cách cắt, nhưng cùng video) ⇒ số lạc quan. Xác nhận cuối nằm ở Phase E (chờ duyệt).

## 1. C2 — tốc độ trên máy
### 1a. ONNX int8 (blending SwinV2-B, `extension/safevision/tier1/blending.onnx` 338 MB)
- Cách 1: `onnxruntime.quantization.quantize_dynamic`, weight QInt8, per_channel = True (`.venv-onnx`, onnxruntime 1.20.1).
- Cách 2 (chỉ khi cách 1 trượt hoặc không chạy): như trên, per_channel = False. Không thử thêm.
- **Gate:** trên DEV-máy, điểm B (isotonic V3 sau softmax[1]) giữa fp32 và int8:
  - AUC_int8 ≥ AUC_fp32 − 0,005;
  - Pearson r ≥ 0,99.
- Đo: dung lượng; ms/ảnh trong Chromium headless (onnxruntime-web WASM, 1 và 4 luồng, 30 crop).
  - Máy chủ không có GPU cho Chromium ⇒ WebGPU chỉ cài làm đường thử (WASM dự phòng), ghi "[chưa đo]" nếu không đo được.

### 1b. Dò mặt nhẹ trên trình duyệt (YuNet 2023mar, đang dùng)
- 200 ảnh đầu của DEV-máy theo thứ tự xáo trộn seed 20261001.
- So bbox YuNet (score ≥ 0,9, mặt lớn nhất) với bbox dlib `get_frontal_face_detector()(rgb, 1)` (mặt lớn nhất).
- **Gate:** median IoU ≥ 0,8 trên các ảnh cả hai đều thấy mặt. Báo thêm: tỉ lệ ảnh IoU ≥ 0,8 và số ảnh chỉ một bên thấy mặt.
- Ghi chú trước khi đo: hộp dlib và YuNet có quy ước khác nhau (dlib hẹp, không lấy trán), nên IoU có thể thấp dù cả hai đúng. Không chỉnh gì sau khi đo.

### Mục tiêu
- ≤ 500 ms/ảnh trên CPU laptop. Máy chủ ≠ laptop ⇒ báo số đo Chromium trên máy chủ, ghi rõ.

## 2. C3(i) — mô hình học trò (chưng cất từ P0)
- **Nhãn mềm:** điểm P0 của hệ đang chạy cho 30.000 ảnh SFT V3 (`ROUTER4_V3_20261030/05_sft/router4_x2dfd_V3_SFT.json`; đã kiểm: 0 video FFPP_dev, 0 ảnh DFF_val). Tính bằng đúng code web:
  - Router V3 + expert Router chọn + calibrator V3: theo cách `tools/v5/df40_score_experts.py`, bỏ bước cắt mặt vì ảnh đã là crop;
  - rồi `tools/v3/r6_batched.py --system V3` với LoRA `router4_x2dfd_V3_full30k`.
- **Học trò:** timm 0.6.13 `efficientnet_b0`, khởi tạo ImageNet.
  - Đầu vào: crop 256 → resize 224, chuẩn hoá ImageNet.
  - Loss: BCE với nhãn mềm P0.
  - Tăng cường: lật ngang; RandomResizedCrop(224, scale 0,8–1); JPEG q 50–95 (p 0,5); thu nhỏ 0,5–1 rồi phóng lại (p 0,3).
  - AdamW lr 3e-4, wd 1e-4, cosine, 12 epoch, batch 128, seed 20261001. GPU ≤ 16 GB, chạy song song với web.
- **Chọn checkpoint:** AUC trên DEV-dlib sau mỗi epoch, lấy epoch tốt nhất. Không xem tập nào khác.
- Xuất ONNX fp32 opset 17 (≤ 30 MB).
- **Gate:** trên DEV-máy (crop YuNet, đúng pipeline addon):
  - AUC_học trò ≥ AUC_blending-ONNX + 0,02. Blending-ONNX = bản tầng 1 dùng ở 0.3.0: int8 nếu 1a đạt, ngược lại fp32;
  - median ms/ảnh (Chromium WASM 1 luồng, máy chủ) ≤ 500;
  - tệp ≤ 30 MB.
  - Đạt ⇒ thay tầng 1. Trượt ⇒ giữ blending, ghi lại; không train lần 2 với cấu hình khác.
- Ngưỡng cảnh báo trên máy = FPR_DEV 5% của hệ tầng 1 được chọn, tính trên DEV-máy.

## 3. C3(ii) — hai tầng (theo `docs/DESIGN_V5_TWO_TIER.md`)
- Tầng 1 trên máy (hệ chọn ở §2), ba nhãn trên DEV-máy:
  - t_low = ngưỡng lớn nhất có FNR_DEV ≤ 5%; t_high = FPR_DEV 5%;
  - điểm ≥ t_high ⇒ Giả, < t_low ⇒ Thật.
- Ảnh "không chắc":
  - người dùng bật "gửi server" ⇒ API web (P0, nhãn web hiện hành);
  - không bật ⇒ hiện KHÔNG CHẮC.
- Báo trên DEV-máy, có CI:
  - % ảnh kết luận ngay trên máy;
  - FPR và FNR tổng cho 2 trường hợp: (A) không gửi server; (B) gửi server.
  - Điểm P0 lấy từ crop dlib cùng frame trong `frames.csv` (`crop_ref`). P0 hai nhãn tại 0,4610168, và ba nhãn B2 (0,11757214 / 0,8976953) nếu B2 bật.
  - KHÔNG CHẮC cuối cùng tính riêng, không gộp vào FPR/FNR.
- DF40 (crop trong `v6l2/jobs_df40.csv`): báo AUC/FPR/FNR học trò và blending, **chỉ tham khảo**.

## 4. Đầu ra
- `eval_runs/v7/c2_int8/`, `c2_face/`, `c3_teacher_p0/`, `c3_student/`, `c3_two_tier/`.
- Mỗi thư mục có csv, json, tables.md, SHA256.txt, command.txt.

## Sửa đổi trước khi chạy (12/12, trước khi có nhãn mềm hay train)
- §2: dùng `torchvision.models.efficientnet_b0` khởi tạo `IMAGENET1K_V1` (đã có trong cache máy, cùng loại Router V3 đang dùng) thay cho timm (trọng số timm không có sẵn, phải tải từ mạng). Mọi điều khác giữ nguyên.
- §1a: "cách 1" không chạy được (onnxruntime 1.20 không có kernel CPU cho `ConvInteger` QInt8 ở lớp patch-embed). Lần thử thứ 2, cũng là lần cuối: QInt8 per-channel, chỉ lượng tử MatMul/Gemm, Conv giữ fp32 (`--matmul-only`). Gate giữ nguyên.

