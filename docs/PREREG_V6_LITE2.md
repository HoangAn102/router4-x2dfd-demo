# PREREG V6-lite lần 2 (A3): như V6L1 + augmentation nén/thu nhỏ kiểu mạng xã hội

Viết 11/12/2026, sau kết quả A2. Commit **trước khi tạo ảnh augmentation, trước khi train và trước khi chấm**. Sau commit không đổi luật; mọi phân tích khác ghi "thăm dò (post-hoc)".
- Điều kiện chạy (PREREG_V6_LITE1 §5): V6L1 ≥ P0 trên ≥ 2/3 tập ngoài miền. **Đã thỏa 3/3** (CDF +4,58, DFDC +2,15, DFDCP +1,57; `eval_runs/v6/v6l1/verdict.json`).
- Các tập chuẩn **đã xem** (E2, A30, A2); DF40 unknown dùng **lần thứ ba**. Kết quả là chẩn đoán, không phải xác nhận.

## 1. Câu hỏi

Ảnh thật ngoài đời (mạng xã hội, Zalo) bị nén và thu nhỏ (CLAUDE.md §6.3). Thêm augmentation nén/thu nhỏ vào SFT của V6L1 có kéo hệ gần a hơn ngoài miền không, và có làm mất trong miền không?

## 2. Hệ V6L2

Giống V6L1 (`docs/PREREG_V6_LITE1.md` §2) ở mọi điểm, trừ ảnh SFT:
- Cùng 28.760 mẫu, cùng câu trả lời.
- **Ảnh:** `tools/v6/v6l2_augment.py`, seed 20261212, cố định trước, không chọn trên test.
  - Với xác suất 0,5, mẫu giữ nguyên.
  - Còn lại chọn đều 1 trong 3 kiểu:
    - JPEG chất lượng q ~ đều {30..90};
    - thu nhỏ hệ số f ~ U[0,4; 0,9] (INTER_AREA) rồi phóng lại 256 (INTER_LINEAR);
    - cả hai (thu nhỏ trước, nén sau).
  - Ảnh kết quả lưu PNG.
- **Câu hỏi:** Router V3 top-1 và điểm 4 expert **chấm lại trên ảnh đã augmentation**, giống lúc chạy thật khi người dùng tải ảnh nén lên.
  - Cùng script `ffpp_final/run_*.py` và cùng env, chấm vào thư mục mới `eval_runs/v6/a3_scores/`.
  - Hiệu chuẩn bằng bộ V3 cuối; định dạng câu hỏi V3.
- Recipe `train_LORA_V3.sh` không đổi. Smoke 20 bước trước.
- Script: `tools/v6/v6l1_build_sft.py --name V6L2`.

## 3. Chấm

- Đúng frame và câu hỏi P0 như A2: `eval_runs/v6/v6l2/frames.csv` và `jobs_df40.csv`, chép y từ `eval_runs/v6/v6l1/`, cùng sha256.
- `r6_batched.py --system V3 --lora <V6L2>`.
- Dừng web tối đa 14 giờ (hạn chót cứng 13 giờ 45 phút); điều kiện GPU như A2.
- Xong chạy lại web theo `WEB_FLAGS` và kiểm.

## 4. Luật (giống PREREG_V6_LITE1 §5, áp cho V6L2)

**V6L2 ĐẠT** khi cả ba điều sau thỏa:
1. AUC frame (V6L2) ≥ AUC frame (a) trên ≥ 2/3 tập ngoài miền (CDF, DFDC mẫu, DFDCP_val);
2. cận dưới CI95 của Δ(V6L2 − a) > 0 trên ≥ 1 tập ngoài miền;
3. FFPP_test: AUC frame (V6L2) ≥ AUC frame (P0) − 2,00 điểm.

- Báo cáo cùng bảng (không có luật): Δ(V6L2 − V6L1) với CI ghép cặp trên mọi tập; DFF; 8 tập DF40 (số tập ≥ a / ≥ P0 / ≥ V6L1 đếm trong code).
- Bootstrap 1.000 lần theo video, seed 20261001. t_dev V6L2: Youden trên DEV. Script: `tools/v6/v6l2_analysis.py` (chạy thử với điểm V6L1 thay chỗ V6L2: Δ = 0, kiểm code).
- V6L2 **không triển khai** dù ĐẠT; triển khai cần xác nhận trên tập chưa dùng (A5) và quyết định của chủ dự án.
- **Không có lần 3:** dù kết quả thế nào, tôi dừng nhánh V6-lite ở đây và báo cáo.

## 5. Đầu ra

- `~/hoangan/datasets/X2DFD_AUTHOR_SFT_FFPP_AUG/` (ảnh, `frames_0.csv`).
- `eval_runs/v6/a3_scores/`.
- `~/hoangan/outputs/ROUTER4_V6L2_20261211/` (`00_sft`, `01_lora`, `command.txt`).
- `eval_runs/v6/v6l2/` (`results_V6L2*.csv`, `verdict.json`, `metrics.csv`, `tables.md`).
