# PREREG V7 — Độ chính xác server + kiểm "đời thực" (Phase D), KHÔNG deploy

Viết và commit 12/12/2026, **trước khi** chạy bất kỳ phần nào dưới đây.
- Không train lại. Ngưỡng chỉ chọn trên DEV = FFPP_dev ∪ DFF_val.
- Tập đã xem (CDF, DFDC 300 video, DFDCP_val, FFPP_test, DFF_test, DF40 8 tập) chỉ là định hướng/tham khảo.
- Bằng chứng xác nhận cho D1 = Deepfake-Eval-2024: **CHỜ DUYỆT**; chỉ dùng để đánh giá, cấm train.
- Mọi phân tích ngoài tài liệu này ghi "thăm dò (post-hoc)".

## D1. Ghép P0 + X²-DFD gốc (a)
- `a_cal` = isotonic (`out_of_bounds="clip"`, như calibrator V3) trên điểm a của DEV:
  - 5-fold theo video (DFF theo ảnh), seed 20261001; điểm DEV dùng để chọn ngưỡng là điểm OOF;
  - áp cho tập khác = isotonic fit trên toàn DEV.
- **s_D1 = (P0 + a_cal) / 2.**
- Ngưỡng trên DEV (điểm OOF): Youden (2 nhãn); ba nhãn t_low (FNR_DEV ≤ 5%, lớn nhất) / t_high (FPR_DEV 5%), như `tools/v6/fpr_operating_points.py`.
- **Tiêu chí đạt (chấm sau, trên Deepfake-Eval-2024, khi được duyệt):** ở 2 nhãn tại Youden DEV của từng hệ, so với P0 tại 0,4610168; bootstrap 1.000 theo ảnh, seed 20261001:
  - "giả bị gọi Thật" (FNR) **giảm**: cận trên CI95 của ΔFNR (D1 − P0) < 0;
  - **và** "thật bị gọi Giả" (FPR) **không tăng**: cận dưới CI95 của ΔFPR ≤ 0, tức không tăng có ý nghĩa.
  - Báo thêm, không phải luật: ba nhãn, AUC.
- **Bây giờ (định hướng):** tính s_D1 trên các tập đã xem + DF40 từ điểm a/P0 đã có (`tools/v5/step1_analysis.load()`, `fpr_op`); ghi rõ "định hướng, tập đã xem".
- **VRAM + độ trễ multi-adapter:**
  - nạp 1 base LLaVA + 2 LoRA (V3 cho P0, adapter tác giả cho a) bằng peft `load_adapter`/`set_adapter`;
  - đo VRAM đỉnh và thời gian đọc điểm (teacher-forced) của mỗi adapter + chuyển adapter trên 40 ảnh DEV;
  - so với 1 adapter. Cần dừng web (ghi giờ, chạy lại theo CLAUDE.md §2).

## D2. Suy giảm kiểu mạng xã hội (P0 và addon), không train lại
- **Mẫu (seed 20261001):** mỗi tập trong DEV (FFPP_dev, DFF_val) và tập đã xem (CDF, DFDC, DFDCP_val, FFPP_test, DFF_test) lấy 300 frame thật + 300 frame giả (ngẫu nhiên đều, cho phép nhiều frame/video) từ `eval_runs/v6/v6l2/frames.csv`.
- **Suy giảm**, áp lên crop mặt 256 là đầu vào của pipeline (các tập này chỉ có crop):
  1. `jpeg90`, 2. `jpeg70`, 3. `jpeg50`: PIL JPEG 4:2:0;
  4. `resize05`: thu 0,5× (bilinear) rồi phóng về 256 (bilinear);
  5. `messenger2x`: JPEG q85 rồi JPEG q70, tức nén 2 lần;
  6. `screenshot`: thu về 192 (bicubic), viền 12 px màu #f0f2f5 mỗi cạnh (216), phóng về 256 (bicubic), lưu PNG.
- **P0 trên ảnh suy giảm:** đúng code web, gồm Router V3 → expert Router chọn → calibrator V3 (cách `tools/v7/c3_teacher_frames.py`), rồi `tools/v3/r6_batched.py --system V3`. Ảnh sạch dùng điểm P0 đã có của chính các ảnh đó.
- **Addon trên ảnh suy giảm:** 1.800 ảnh DEV-máy nguyên khung (`eval_runs/v6/tier1_dev`). Suy giảm áp lên ảnh nguyên khung, cùng 6 kiểu; screenshot áp trên toàn khung. Sau đó chạy pipeline addon (YuNet → căn → hệ tầng 1 được chọn ở C3) bằng code Python tham chiếu (`tools/v6/tier1_device_ref.py`, đã khớp JS).
- **Báo cáo:** theo tập × mức suy giảm: AUC, FNR và FPR tại ngưỡng DEV của ảnh sạch:
  - P0: 2 nhãn tại 0,4610168 và ba nhãn B2;
  - addon: ngưỡng cảnh báo + ba nhãn trên máy.
  - CI95 bootstrap theo video.
  - Không chọn hay đổi ngưỡng theo ảnh suy giảm.

## D3. Bảng so sánh công bằng cho paper
- **a** (dữ liệu + câu hỏi tác giả), **A30** (dữ liệu SFT V3, câu hỏi tác giả, không Router; PREREG `docs/PREREG_V5_A30.md`), **P0** (dữ liệu SFT V3 + Router).
- A30 so với P0 = cùng dữ liệu, khác định dạng câu hỏi; a so với A30 = khác dữ liệu.
- Số lấy từ `eval_runs/v5_a30/` và `fpr_op`, không chạy mới.
- Mỗi tập ghi rõ "trong miền" (FFPP_test, DFF_test: cùng nguồn với dữ liệu train) hay "ngoài miền" (CDF, DFDC, DFDCP_val, DF40).

## Đầu ra
- `eval_runs/v7/d1_fusion/`, `d1_multiadapter/`, `d2_degrade/`, `d3_fair/`.
- Mỗi thư mục có csv, json, tables.md, SHA256.txt, command.txt.
