# V5: tổng hợp kết quả (bảng + ghi chú ngắn)

- Đơn vị: %, hoặc AUC dạng 0,xxx. Trong ngoặc vuông là CI95 bootstrap 1.000 lần theo video (seed 20261001), trừ khi ghi khác.
- **Loại:**
  - **PREREG** = luật commit trước khi chấm.
  - **ĐỊNH HƯỚNG** = theo PREREG nhưng trên tập test đã xem.
  - **THĂM DÒ** = post-hoc.
- **Ký hiệu hệ:**
  - P0 = V3 đang deploy (LLaVA, prompt expert Router chọn);
  - OR = LLaVA V3 với prompt blending;
  - L4 = (P0 + OR)/2;
  - a = X2DFD gốc;
  - M2 = điểm calibrated của expert Router chọn;
  - M1 = B = blending calibrated;
  - M4 = (B + M2)/2.

| Mục | Loại | Nguồn |
|---|---|---|
| Bước 1 (ghép điểm expert) | ĐỊNH HƯỚNG (PREREG `docs/PREREG_V5_STEP1.md`) | `eval_runs/v5_step1/tables.md`, `verdict.json` |
| Bước 2A (L4) | ĐỊNH HƯỚNG (PREREG `docs/PREREG_V5_STEP2A.md`) | `eval_runs/v5_step2a/tables.md`, `verdict.json` |
| Bước 2B (điểm vận hành FPR/FNR 5%) | THĂM DÒ | `eval_runs/v5_step2b_operating_points/tables.md` |
| Bước 2C (ngưỡng theo nhánh, 3 nhãn) | ĐỊNH HƯỚNG (PREREG `docs/PREREG_V5_STEP2C.md`) | `eval_runs/v5_step2c/tables.md` |
| Thời gian web | Đo trực tiếp | `eval_runs/v5_timing_before/`, `v5_timing_after/`, `v5_timing_after_pad64/compare.md` |
| STD1 (giao thức chuẩn, bảng phụ) | ĐỊNH HƯỚNG (PREREG `docs/PREREG_V5_STD1.md`) | `eval_runs/v5_std1/tables.md` |
| Cổng 0 (a so với bài báo) | THĂM DÒ | `eval_runs/v5_standard/REPORT_GATE0.md` |
| Frequency phụ thuộc lô (F1) | THĂM DÒ | `eval_runs/v5_freq_batch/FINDINGS.md`, `v5_freq_bs1/tables.md`, `v5_freq_pad64/compare_pad64.json` |
| DF40 (xác nhận) | **PREREG** (`docs/PREREG_V5_CONFIRM_DF40.md`, `abbcf28`) | `eval_runs/v5_df40/` |
| A30 cùng dữ liệu | PREREG (chưa chạy) | `docs/PLAN_V5_SAME_DATA_BASELINE.md` |

## 1. Bước 1: M4 so với M2 (AUC frame; Δ ghép cặp)

| Tập | M2 | M1 = B | M4 | Δ M4 − M2 |
|---|---|---|---|---|
| CDF | 0,772 | 0,877 | 0,851 | +7,9 [+6,7, +9,1] |
| DFDC | 0,776 | 0,831 | 0,817 | +4,1 [+3,7, +4,6] |
| DFDCP_val | 0,817 | 0,861 | 0,855 | +3,8 [+2,8, +4,9] |
| FFPP_test | 0,917 | 0,861 | 0,901 | −1,6 [−2,6, −0,7] |
| DFF_test | 0,989 | 0,473 | 0,976 | −1,3 [−1,7, −1,0] |

- Tiêu chí C1–C4 (M4): **ĐẠT**.
- M3 = max(B, R) trượt C3 (FFPP −4,3).

## 2. Bước 2A: L4 so với P0 (AUC frame)

| Tập | P0 | L4 | Δ L4 − P0 | a | M4 |
|---|---|---|---|---|---|
| CDF | 0,748 | 0,831 | +8,3 [+6,9, +9,8] | 0,870 | 0,851 |
| DFDC | 0,759 | 0,816 | +5,7 [+5,2, +6,2] | 0,818 | 0,817 |
| DFDCP_val | 0,808 | 0,867 | +5,9 [+4,6, +7,4] | 0,877 | 0,855 |
| DFF_test | 0,996 | 0,983 | −1,3 [−1,8, −0,9] | 0,899 | 0,976 |
| FFPP_dev (DEV) | 0,928 | 0,920 | −0,8 [−1,5, −0,0] | 0,900 | 0,905 |

- K1–K3: **ĐẠT**.
- L4 gọi LLaVA lần 2 cho 22–84% frame (frame Router không chọn blending).
- FFPP_test thiếu ORACLE nên không chấm.

## 3. Bước 2B: giữ FPR_DEV = 5% ⇒ FNR trên test (thăm dò)

| Tập | M2 | M4 | P0 | L4 | a |
|---|---|---|---|---|---|
| CDF | 60,0 | 54,1 | 59,3 | 61,8 | 57,9 |
| DFDC | 56,1 | 53,8 | 48,4 | 49,3 | 47,5 |
| DFDCP_val | 47,0 | 44,7 | 40,4 | 42,8 | 44,0 |
| FFPP_test | 37,3 | 38,1 | 25,9 | — | 36,9 |
| DFF_test | 5,7 | 11,4 | 4,7 | **74,8** | 34,3 |

- L4 hỏng ở FPR thấp trên DFF: FNR 74,8 so với 4,7 của P0.
- Điều này dẫn tới K4 trong PREREG DF40.

## 4. Bước 2C: 3 nhãn G3, ngưỡng chung (t_low = FNR_DEV 5%, t_high = FPR_DEV 5%)

Bảng giả→Thật / thật→Giả / Không chắc, mức frame:

| Tập | M2 | M4 | P0 | L4 | a |
|---|---|---|---|---|---|
| CDF | 20,0 / 12,0 / 36,0 | 12,4 / 5,4 / 38,1 | 25,8 / 12,1 / 29,7 | 17,6 / 3,8 / 38,9 | 8,1 / 2,1 / 48,4 |
| DFDC | 25,6 / 12,3 / 28,7 | 12,0 / 8,2 / 41,0 | 22,7 / 16,2 / 25,1 | 13,4 / 8,9 / 35,8 | 8,7 / 9,5 / 43,3 |
| DFDCP_val | 19,4 / 14,2 / 26,4 | 7,0 / 10,5 / 38,2 | 15,9 / 15,5 / 23,6 | 8,2 / 7,7 / 35,1 | 5,1 / 5,7 / 41,9 |
| FFPP_test | 4,2 / 6,7 / 31,8 | 3,6 / 8,6 / 38,4 | 4,5 / 7,5 / 21,7 | — | 4,0 / 5,5 / 36,6 |
| DFF_test | 3,4 / 1,9 / 5,7 | 1,3 / 2,8 / 22,2 | 1,9 / 1,6 / 3,2 | 0,9 / 0,5 / 54,6 | 0,2 / 8,6 / 46,4 |

- Mẫu số của "giả→Thật" là số ảnh giả; của "thật→Giả" là số ảnh thật; "Không chắc" tính trên toàn tập.
- Ngưỡng theo nhánh (B3) không tốt hơn G3 rõ rệt; chi tiết ở nguồn.

## 5. Thời gian web (40 ảnh DEV, gửi tuần tự; giây, trung vị / p90)

| Đo | Trước V5 (subprocess) | Worker thường trực (08/12) | + pad64 (09/12) |
|---|---|---|---|
| total | 22,37 / 36,77 | 9,68 / 13,53 | 9,74 / 13,67 |
| expert_inference | 17,02 / 24,53 | 0,07 / 0,11 | 0,14 / 0,23 |
| x2dfd_inference | 9,47 / 13,38 | 9,48 / 13,40 | 9,50 / 13,42 |

- VRAM web: ~19,0 GB (08/12) và ~21,0 GB sau pad64 (worker frequency 382 → 2.296 MiB).

## 6. STD1: giao thức chuẩn, bảng phụ (AUC frame; KHÔNG ĐẠT theo PREREG)

| Tập | M4std | B | M2std | a | P0 | Δ M4std − a |
|---|---|---|---|---|---|---|
| CDF | 0,863 | 0,879 | 0,792 | 0,870 | 0,748 | −0,67 [−1,62, +0,28] |
| DFDC | 0,832 | 0,833 | 0,818 | 0,818 | 0,759 | +1,41 [+0,82, +1,92] |
| DFDCP_val | 0,855 | 0,862 | 0,829 | 0,877 | 0,808 | −2,17 [−3,40, −0,95] |
| FFPP_test | 0,872 | 0,863 | 0,878 | 0,895 | 0,929 | −2,28 [−3,38, −1,29] |

## 7. Cổng 0: a của mình so với bài báo X²-DFD (frame / video)

| Tập | Bài báo | Mình | Ghi chú |
|---|---|---|---|
| CDF | 90,4 / 95,4 | 87,0 / 91,7 | Cùng 518 video; danh sách frame chỉ giải thích ~0,2 điểm; prompt 1 hay 2 expert đã loại trừ (G0-4) |
| DFDCP | 87,3 / 89,3 | 87,7 / 89,6 | Khớp |
| DFDC | 83,7 / 86,0 | 81,8 / 83,4 | Lệch −1,9 / −2,6 |

- Chưa kiểm được hai nguồn: crop CDF của tác giả và checkpoint. Đang chờ email tác giả (Q13).

## 8. Frequency phụ thuộc lô (F1)

| Đo | Kết quả |
|---|---|
| Nguyên nhân | `FreqLCBlock` chạy attention trên pha `rfft2` ⇒ phổ không Hermitian; cuFFT `irfft2` cho kết quả khác nhau giữa lô < 8 và lô ≥ 8 |
| Lệch điểm 1 ảnh, web cũ so với tham chiếu | tới 0,093 (raw) |
| Lô 1 so với lô ≥ 8 trên 35.824 frame (`v5_freq_bs1`) | AUC M2/M4 đổi ≤ 0,02 điểm; FNR@t_dev tăng tối đa +0,24 (M2, CDF); 40/5.464 frame đổi nhãn M2 (CDF) |
| Sửa (main `eb76545`) | Độn lô lên 64 ⇒ khớp tham chiếu tới 1e-28; `.3f` khác 0/40 |

## 9. DF40 "unknown" (PREREG, xác nhận)

_Đang chạy. Điền khi xong; xem `eval_runs/v5_df40/tables.md`, `verdict.json`._

## 10. A30 cùng dữ liệu

_Chưa chạy._
