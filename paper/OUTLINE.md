# Paper — dàn ý (chỉ tiêu đề mục + bảng/hình đặt đâu)

> Bản 12/12/2026. **Chốt số liệu: không train thêm.**
> - Số liệu lấy từ `docs/RESULTS_SUMMARY_V5.md` (ghi §) và `paper/figures/` (CSV đi kèm mỗi hình).
> - Loại kết quả giữ đúng nhãn PREREG / ĐỊNH HƯỚNG / THĂM DÒ.
> - Tập chuẩn đã xem nhiều lần ⇒ mọi so sánh trên đó chỉ là định hướng; xác nhận cần Deepfake-Eval-2024 (A5, chưa chấm).

Tiêu đề tạm: *Router chọn chuyên gia cho mô hình thị giác–ngôn ngữ phát hiện deepfake: tác dụng của Router, dữ liệu SFT và ngưỡng vận hành*

## 1. Mở đầu
- Bài toán: ảnh/video mặt người bị làm giả trên mạng xã hội. Cần kết luận nhanh, lời giải thích, ít báo nhầm ảnh thật.
- Đóng góp (mỗi ý gắn một bảng/hình bên dưới):
  1. hệ Router4 × X²-DFD (§2–3);
  2. tách tác dụng Router và dữ liệu SFT (**Hình 2**);
  3. phân tích báo nhầm ở các ngưỡng chọn trên DEV (**Hình 3**, **Bảng 4**);
  4. triển khai web (kết luận trước, giải thích streaming) và extension tầng 1 trên máy (**Bảng 5**, **Bảng 6**).

## 2. Liên quan
- X²-DFD (Chen et al., NeurIPS 2025); các expert: blending SwinV2-B, diffusion, frequency DFFreq, texture Gram-Net.
- DeepfakeBench (cắt mặt), DF40.

## 3. Phương pháp
- 3.1 Pipeline:
  - cắt mặt dlib DeepfakeBench;
  - Router4 (EfficientNet-B0) chọn expert top-1;
  - hiệu chuẩn isotonic;
  - prompt X²-DFD có điểm expert;
  - read-out teacher-forced ("This image is");
  - ngưỡng chọn trên DEV.
  - (CLAUDE.md §3; `final_audit/WORKFLOW_SPEC.md`.)
- 3.2 Các hệ so sánh:
  - a (X²-DFD gốc); P0 (V3, đang chạy trên web); A30 (dữ liệu V3, câu hỏi tác giả, không Router);
  - V6L1 (SFT tác giả + Router); V6L2 (V6L1 + augmentation nén);
  - M4 / B (chỉ điểm expert).
- 3.3 Giao thức:
  - DEV = FFPP_dev ∪ DFF_val; ngưỡng chỉ từ DEV;
  - bootstrap theo video (1.000, seed 20261001);
  - PREREG commit trước khi chấm (`docs/PREREG_*.md`).

## 4. Thí nghiệm
- 4.1 Dữ liệu: FFPP, CDF, DFDC (300 video), DFDCP_val, DFF; DF40 unknown 8 tập (§9).
  - **Bảng 1:** số frame/video theo tập.
- 4.2 AUC tổng quát:
  - **Hình 1** `fig_auc_heatmap` (hệ × tập, gồm DF40 nhóm theo loại giả mạo);
  - **Bảng 2:** AUC frame của a / P0 / A30 / V6L1 / V6L2 (§10, §11, §11b).
- 4.3 Tách tác dụng Router và dữ liệu SFT (PREREG A30 + V6-lite):
  - **Hình 2** `fig_effects_router_data`;
  - **Bảng 3:** Δ với CI (§10, §11, §11b).
- 4.4 DF40 unknown (PREREG, rồi dùng lại làm chẩn đoán):
  - **Bảng 3b:** AUC 8 tập DF40 (§9, §11, §11b; ghi số lần đã dùng).
- 4.5 Báo nhầm ảnh thật và ngưỡng vận hành (thăm dò):
  - **Hình 3** `fig_fpr_fnr_tradeoff`;
  - **Hình 3b** `fig_fpr_fnr_threshold` (FPR/FNR theo ngưỡng);
  - **Bảng 4:** FPR/FNR ở Youden / FPR_DEV 10–5–2% và 3 nhãn (§13).
- 4.6 Thăm dò độ nhạy:
  - TTA lật ngang (A4a) và margin cắt mặt (A4b) (§12): một đoạn văn, không bảng riêng.

## 5. Triển khai
- 5.1 Web:
  - **Bảng 5** thời gian (§5: worker thường trực, kết luận trước, streaming, giảm VRAM 21.022 → 17.530 MiB, đo lại 17.410 MiB ngày 12/12);
  - **Hình 4** `fig_latency`, **Hình 4b** `fig_latency_async`.
  - V7 (§15.1): dlib trên ≤ 1024 px + PNG mức 1 ⇒ 12 MP 9,35 → 5,70 s (local). FE thu nhỏ trượt gate 2 lần ⇒ nêu như kết quả âm.
  - Ba nhãn (§15.2).
- 5.2 Extension:
  - Kiểu 1 (menu chuột phải);
  - Kiểu 3 (tầng 1 trên máy, chỉ cảnh báo khi B ≥ ngưỡng FPR_DEV 5%).
  - **Bảng 6:** máy so với máy chủ trên DEV + thời gian/CPU (§14).
  - 0.3.0 (§15.3): học trò EfficientNet-B0 chưng cất từ P0 thay blending. **Hình 5** `fig_addon_student`. Hai tầng: 70% ảnh quyết trên máy.
  - Kết quả âm (gate PREREG trượt): int8, YuNet thay dlib.
- 5.3 Đời thực (D2, §15.5): **Hình 6** `fig_d2_robustness`.
  - P0 dễ vỡ với JPEG (bỏ sót giả) và ảnh thu nhỏ (FPR 82–94%).
  - Học trò bền hơn blending ở 7/7 mức.

## 6. Giới hạn
- Tập chuẩn đã xem nhiều lần; DF40 dùng lần thứ ba.
- Ngưỡng DEV trong miền không giữ FPR ngoài miền (§13).
- Video chưa có giao thức tổng hợp trên web.
- Tầng 1 blending không bắt được ảnh diffusion. Học trò 0.3.0 bắt được: DFF_val AUC 0,992.
- P0 vỡ dưới nén/thu nhỏ kiểu mạng xã hội (D2); chưa train lại (khóa số liệu).
- Chưa có xác nhận trên tập chưa dùng (Deepfake-Eval-2024: PREREG viết khi có quyền tải, chưa chấm).

## 7. Kết luận
- Một đoạn; chỉ nhắc các số đã có trong Bảng 2–6.

## Phụ lục
- A: PREREG (danh sách commit).
- B: kiểm tương đương web (`docs/CHECK_V6_*.md`).
- C: SHA-256 artifact.
