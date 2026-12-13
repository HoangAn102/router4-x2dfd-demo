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
| A30 cùng dữ liệu | **PREREG** (`docs/PREREG_V5_A30.md`) | `eval_runs/v5_a30/` |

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

Phương án C (`EXPLANATION_ASYNC=true`, main `6387181`, 10/12; `eval_runs/v6/explain_parity/parity.json`, `eval_runs/v6_timing_async/summary.json`), 40 ảnh DEV, giây trung vị / p90:

| | tới kết luận | tới lời giải thích |
|---|---|---|
| cờ tắt | 9,81 / 13,81 | 9,81 / 13,81 |
| cờ bật | **0,39 / 0,44** | 9,81 / 13,65 |

- Kiểm tương đương (tiêu chí chốt trước, `docs/CHECK_V6_EXPLAIN_ASYNC.md`): verdict 40/40, điểm lệch 0, lời giải thích trùng 40/40 ⇒ ĐẠT.

Bật trên web thật (11/12, main `e31f697`, `eval_runs/v6/timing_async_live/summary.json`), 40 ảnh DEV, giây trung vị / p90:

| Đường | tới kết luận | tới lời giải thích |
|---|---|---|
| local | 0,38 / 0,45 | 9,86 / 13,75 |
| Render công khai | 1,33 / 1,74 | 11,10 / 15,42 |

Streaming lời giải thích (`EXPLANATION_STREAM`, `3d26c24`; tiêu chí `docs/CHECK_V6_EXPLAIN_STREAM.md`; `eval_runs/v6/stream_parity/parity.json`):
- Kiểm 10 ảnh DEV: verdict/điểm 10/10 (Δ 0); lời giải thích cuối trùng từng ký tự 10/10 ⇒ ĐẠT.
- Thời gian tới chữ đầu tiên (giây, trung vị / p90): local 0,96 / 4,10; Render 2,18 / 2,39.

Giảm VRAM (`e6513d4`; tiêu chí `docs/CHECK_V6_VRAM.md`; `eval_runs/v6/vram_parity/run2/parity.json`):
- blending/texture chạy CPU, frequency độn 8 kèm tự kiểm so với độn 64.
- Kiểm 40 ảnh DEV: verdict, điểm, expert, điểm hiệu chuẩn trùng 40/40 (Δ 0) ⇒ ĐẠT.
- VRAM web 21.022 → **17.530 MiB**. Tới kết luận chậm thêm ≤ 0,3 s ở blending/texture.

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

- Dữ liệu: 18.615 frame, 8 tập (e4e bị loại); 55 ảnh không thấy mặt bị loại; 0 ảnh rò rỉ. Chấm 09/12, web commit `eb76545`.
- Nguồn: `eval_runs/v5_df40/tables.md`, `verdict.json`, `p3_tables.md`.

**Kết luận PREREG:**
- **H1 (L4 so với P0): KHÔNG ĐẠT.** K1 4/8 (cần ≥ 6); K4 5/8 (cần ≥ 6); K2 và K3 đạt.
- **H2 (M4 so với M2): KHÔNG ĐẠT.** C1 5/8, Δ âm ở whichfaceisreal và heygen; C2–C4 đạt.

AUC frame (%):

| Tập | giả/thật | L4 | P0 | M4 | M2 | B | a |
|---|---|---|---|---|---|---|---|
| stargan | 1.483/1.493 | 92,9 | 91,2 | 83,3 | 70,7 | 83,5 | 95,6 |
| starganv2 | 1.495/1.495 | 66,2 | 73,2 | 43,1 | 41,2 | 45,2 | 74,5 |
| styleclip | 1.500/988 | 96,8 | 93,5 | 90,2 | 67,0 | 93,3 | 92,4 |
| whichfaceisreal | 1.001/995 | 60,5 | 65,9 | 59,0 | 65,3 | 37,7 | 55,8 |
| MidJourney | 626/1.000 | 85,8 | 78,6 | 92,7 | 87,0 | 80,7 | 78,8 |
| CollabDiff | 999/998 | 91,6 | 92,9 | 84,1 | 77,2 | 81,4 | 92,2 |
| heygen | 1.014/999 | 85,8 | 82,8 | 79,4 | 80,6 | 75,4 | 91,2 |
| deepfacelab | 1.500/1.029 | 80,5 | 73,3 | 78,3 | 71,1 | 79,5 | 85,9 |

Tiêu chí theo tập (điểm %):

| Tập | ΔAUC L4−P0 [CI] | FNR@FPR5 L4 / P0 (K4) | ΔAUC M4−M2 [CI] |
|---|---|---|---|
| stargan | +1,8 [+1,1, +2,6] | 78,0 / 77,5 | +12,7 [+11,2, +14,2] |
| starganv2 | −7,1 [−8,4, −5,8] | 96,3 / 96,8 | +1,9 [+1,1, +2,8] |
| styleclip | +3,3 [+2,5, +4,1] | 85,1 / 88,4 | +23,2 [+21,0, +25,3] |
| whichfaceisreal | −5,4 [−6,7, −3,9] | **74,2 / 56,3** | **−6,3 [−7,9, −4,8]** |
| MidJourney | +7,2 [+5,4, +8,9] | **76,0 / 32,9** | +5,7 [+4,4, +6,9] |
| CollabDiff | −1,3 [−2,1, −0,4] | **81,5 / 66,2** | +6,9 [+5,7, +8,1] |
| heygen | +3,0 [+0,1, +6,3] | 53,4 / 56,7 | −1,2 [−4,9, +2,7] |
| deepfacelab | +7,2 [+3,6, +11,2] | 48,6 / 47,5 | +7,2 [+4,3, +10,4] |

Thăm dò (post-hoc):
- starganv2 lặp ảnh (chỉ ~510 ảnh khác nhau mỗi lớp). Gom theo SHA-256 thì CI rộng hơn, nhưng kết luận theo tập không đổi.
- Các expert gần như đảo trên starganv2 (AUC 41–45) và blending đảo trên whichfaceisreal (37,7).

P3: 3 nhãn G3, ngưỡng chung từ DEV (thăm dò), % ảnh giả bị gọi "Thật":

| Tập | M2 | M4 | P0 | L4 | B | a |
|---|---|---|---|---|---|---|
| stargan | 72,8 | 21,4 | 28,5 | 14,8 | 5,9 | 0,3 |
| starganv2 | 87,1 | 77,1 | 68,8 | 66,6 | 44,4 | 0,0 |
| styleclip | 81,3 | 6,4 | 39,2 | 6,3 | 0,0 | 0,5 |
| whichfaceisreal | 35,6 | 2,1 | 36,6 | 6,9 | 0,0 | 0,0 |
| MidJourney | 26,0 | 0,2 | 23,8 | 5,0 | 0,0 | 0,0 |
| CollabDiff | 44,1 | 23,1 | 46,0 | 30,8 | 3,4 | 0,2 |
| heygen | 39,4 | 10,7 | 23,4 | 8,8 | 2,2 | 0,7 |
| deepfacelab | 21,9 | 8,9 | 14,4 | 8,0 | 1,3 | 3,4 |

- Tỉ lệ "thật bị gọi Giả" và "Không chắc" của từng hệ: xem `p3_tables.md`.
- a và B gần như không bỏ lọt ảnh giả, nhưng đổi lại có nhiều "Không chắc" hoặc báo nhầm ảnh thật.

Theo nhóm giả mạo (THĂM DÒ, `tools/v6/df40_diagnose.py` ⇒ `eval_runs/v6/diag_df40/`; blending…texture = expert calibrated đứng riêng; B = blending):

| Nhóm (README DF40) | Tập | a | P0 | L4 | M4 | M2 | blending | diffusion | frequency | texture |
|---|---|---|---|---|---|---|---|---|---|---|
| đổi mặt | deepfacelab | 85,9 | 73,3 | 80,5 | 78,2 | 71,1 | 79,5 | 49,4 | 41,5 | 50,0 |
| đổi biểu cảm | heygen | 91,2 | 82,7 | 85,8 | 79,4 | 80,6 | 75,4 | 48,9 | 80,7 | 50,0 |
| tạo nguyên mặt | MidJourney | 78,8 | 78,6 | 85,8 | 92,7 | 87,0 | 80,7 | 74,8 | 92,5 | 56,5 |
| tạo nguyên mặt | whichfaceisreal | 55,8 | 65,9 | 60,5 | 59,0 | 65,3 | 37,7 | 51,0 | 85,1 | 71,5 |
| **tạo nguyên mặt: trung bình** | (2 tập) | **67,3** | **72,2** | **73,1** | **75,8** | **76,1** | **59,2** | **62,9** | **88,8** | **64,0** |
| chỉnh sửa | CollabDiff | 92,2 | 92,9 | 91,6 | 84,1 | 77,2 | 81,4 | 98,1 | 63,1 | 52,1 |
| chỉnh sửa | stargan | 95,6 | 91,1 | 92,9 | 83,3 | 70,7 | 83,5 | 51,7 | 48,6 | 49,6 |
| chỉnh sửa | starganv2 | 74,5 | 73,2 | 66,2 | 43,1 | 41,2 | 45,2 | 48,9 | 46,3 | 52,0 |
| chỉnh sửa | styleclip | 92,4 | 93,5 | 96,8 | 90,2 | 67,0 | 93,3 | 59,6 | 1,3 | 51,6 |
| **chỉnh sửa: trung bình** | (4 tập) | **88,7** | **87,7** | **86,9** | **75,2** | **64,0** | **75,8** | **64,6** | **39,8** | **51,3** |

- texture ≈ 50 trên 7/8 tập. frequency đảo trên styleclip (1,3), nhưng mạnh ở nhóm tạo nguyên mặt (88,8 trung bình). diffusion chỉ mạnh ở CollabDiff (98,1).
- Router V3 chọn expert khác nhau giữa ảnh thật và ảnh giả trong cùng tập (styleclip: thật → blending 58,6%, giả → frequency 48,9%). Chi tiết `diag.md`.
- **Quyết định 10/12 (D2):** dừng L4/M4 làm ứng viên deploy, giữ làm phát hiện; web giữ V3-P0, 2 nhãn.

Hình (`paper/figures/`, `tools/v6/paper_figures.py`; mỗi hình kèm CSV số liệu):
- `fig_auc_heatmap`: AUC frame hệ × tập (đã xem vs DF40 theo nhóm). L4 không có trên FFPP_test (OR chưa chấm).
- `fig_fpr_fnr_threshold`: FPR thật / FNR giả theo ngưỡng cho P0, L4, a. Hàng 1: CDF ∪ DFDC ∪ DFDCP_val gộp frame; hàng 2: DF40 gộp. Vạch = t_dev DEV.
- `fig_latency`: thời gian web trung vị theo bước (trước / worker / worker + pad64).
- `fig_latency_async`: tới kết luận / tới lời giải thích, cờ tắt so với phương án C.

## 10. A30 cùng dữ liệu (PREREG `docs/PREREG_V5_A30.md`, `c31a55f`)

- A30 = LoRA train trên ảnh và câu trả lời SFT V3, nhưng câu hỏi 2 điểm raw của tác giả (không Router). Train 15.000 bước (09/12 15:07–23:43 UTC); chấm 93.693 frame (DFDC 300 video, seed 20261208); read-out teacher-forced.
- Kiểm read-out batched và single: 63 ảnh, |Δ| trung bình 6,0e-4, lớn nhất 3,6e-3.
- Nguồn: `eval_runs/v5_a30/tables.md`, `verdict.json`, `metrics.csv`.

**Kết luận PREREG:**
- **Tác dụng Router (P0 − A30): GIÚP.** Tăng có ý nghĩa ở CDF và DFDCP_val; DFDC không kết luận.
- **Tác dụng dữ liệu V3 (A30 − a): HẠI.** Giảm có ý nghĩa ở cả 3 tập ngoài miền.

| Tập | AUC A30 | AUC P0 | AUC a | Δ P0−A30 [CI] | Δ A30−a [CI] | FNR / FPR A30 @t_dev |
|---|---|---|---|---|---|---|
| CDF | 70,10 | 74,79 | 86,96 | +4,68 [+0,92; +8,29] | −16,85 [−20,78; −13,11] | 73,5 / 4,5 |
| DFDC (300 video) | 74,33 | 75,06 | 84,19 | +0,73 [−4,00; +5,52] | −9,86 [−14,37; −5,51] | 61,0 / 10,3 |
| DFDCP_val | 72,77 | 80,79 | 87,66 | +8,03 [+4,14; +11,48] | −14,89 [−18,05; −11,56] | 59,6 / 8,1 |
| FFPP_test | 82,55 | 92,94 | 89,53 | +10,38 [+7,99; +12,78] | −6,97 [−9,56; −4,55] | 36,5 / 10,5 |
| DFF_test | 99,82 | 99,59 | 89,87 | −0,24 [−0,38; −0,10] | +9,95 [+8,88; +11,10] | 2,4 / 1,2 |

- t_dev A30 = 0,457137 (DEV).
- Diễn giải: khoảng cách giữa V3 và X²-DFD gốc ngoài miền **đến từ dữ liệu và câu trả lời SFT V3, không phải từ Router**. Router còn bù lại một phần.
- ⇒ A30 thua P0 trên tập chuẩn ⇒ **không chấm A30 trên DF40** (điều kiện của việc 1 không thỏa); V6 không dùng nền A30.

## 11. V6-lite lần 1 (A2): SFT của tác giả + câu hỏi Router V3 (PREREG `docs/PREREG_V6_LITE1.md`, `8803959`)

- V6L1 = LoRA mới, recipe V3, trên 28.760 ảnh SFT FF++ của tác giả X²-DFD.
  - Ảnh dựng lại từ video, cắt mặt đúng chuẩn; bỏ DiffFace vì không có ảnh.
  - Câu hỏi: expert Router V3 + điểm hiệu chuẩn V3. Câu trả lời: "This image is real|fake." + giải thích gốc của tác giả.
  - ⇒ So với P0 **chỉ khác dữ liệu SFT**.
- Train 14.380 bước (11/12 06:28–14:54 UTC); chấm đúng 93.693 frame của A30 + 18.615 frame DF40 (lần dùng thứ hai). Verify 63 frame: verdict 63/63.
- Nguồn: `eval_runs/v6/v6l1/tables.md`, `verdict.json`, `metrics.csv`.

**Kết luận PREREG: KHÔNG ĐẠT** (AUC ≥ a ở 0/3 tập ngoài miền). Nhưng **V6L1 > P0 ở cả 3 tập ngoài miền với CI > 0**, và trong miền không thua.

| Tập | AUC V6L1 | P0 | a | A30 | Δ V6L1−a [CI] | Δ V6L1−P0 [CI] | FNR / FPR V6L1 @t_dev |
|---|---|---|---|---|---|---|---|
| CDF | 79,37 | 74,79 | 86,96 | 70,10 | −7,59 [−9,91; −5,45] | +4,58 [+3,47; +5,76] | 24,9 / 30,9 |
| DFDC (300 video) | 77,21 | 75,06 | 84,19 | 74,33 | −6,98 [−9,86; −4,11] | +2,15 [+0,92; +3,51] | 28,4 / 33,5 |
| DFDCP_val | 82,37 | 80,79 | 87,66 | 72,77 | −5,29 [−7,40; −3,23] | +1,57 [+0,76; +2,40] | 20,6 / 31,9 |
| FFPP_test | 93,49 | 92,94 | 89,53 | 82,55 | +3,96 [+2,37; +5,64] | +0,55 [+0,08; +1,02] | 7,5 / 20,4 |
| DFF_test | 99,25 | 99,59 | 89,87 | 99,82 | +9,38 [+8,27; +10,53] | −0,34 [−0,47; −0,20] | 3,3 / 7,1 |

- t_dev V6L1 = 0,763484 (Youden trên DEV). FPR ngoài miền tại t_dev cao (31–34%). Ngưỡng Youden trên DEV chưa đủ để triển khai; cần hiệu chuẩn ngưỡng nếu dùng.
- DF40 unknown (chỉ báo cáo): V6L1 ≥ P0 ở 2/8, ≥ a ở 2/8 tập. Giảm mạnh ở starganv2 (−17,4 so với P0) và CollabDiff (−10,5); tăng ở deepfacelab (+3,7) và MidJourney (+3,3).
- Diễn giải: SFT của tác giả (chỉ mặt FF++ cắt chuẩn) giúp các tập ghép mặt kiểu FF++/CDF/DFDC. Nhưng nó mất phần ảnh GAN/diffusion mà SFT V3 có (GANGen, DFF). Không hệ nào thắng cả hai nhóm.

## 11b. V6-lite lần 2 (A3): V6L1 + augmentation nén/thu nhỏ (PREREG `docs/PREREG_V6_LITE2.md`, `e785d2c`)

- Cùng 28.760 mẫu; 50% ảnh bị làm xấu (JPEG q30–90 / thu nhỏ ×0,4–0,9 / cả hai, seed 20261212). Router + expert chấm lại trên ảnh mới.
- Train 11/12 19:34 – 12/12 03:55 UTC; cùng frame chấm. Verify 63/63.
- Nguồn: `eval_runs/v6/v6l2/tables.md`, `verdict.json`.

**Kết luận PREREG: KHÔNG ĐẠT** (AUC ≥ a ở 0/3 tập ngoài miền). Hơn P0 và V6L1 ở các tập ghép mặt.

| Tập | AUC V6L2 | V6L1 | P0 | a | Δ V6L2−a [CI] | Δ V6L2−P0 [CI] | FNR / FPR @t_dev |
|---|---|---|---|---|---|---|---|
| CDF | 81,35 | 79,37 | 74,79 | 86,96 | −5,60 [−7,62; −3,70] | +6,57 [+4,64; +8,55] | 29,8 / 23,1 |
| DFDC (300 video) | 78,76 | 77,21 | 75,06 | 84,19 | −5,43 [−7,76; −3,07] | +3,70 [+1,32; +6,12] | 28,4 / 29,7 |
| DFDCP_val | 85,86 | 82,37 | 80,79 | 87,66 | −1,80 [−3,42; −0,19] | +5,07 [+3,28; +6,78] | 16,7 / 30,7 |
| FFPP_test | 94,65 | 93,49 | 92,94 | 89,53 | +5,13 [+3,53; +6,77] | +1,72 [+0,94; +2,65] | 8,5 / 17,5 |
| DFF_test | 97,66 | 99,25 | 99,59 | 89,87 | +7,78 [+6,69; +8,87] | −1,93 [−2,34; −1,55] | 9,1 / 6,2 |

- t_dev V6L2 = 0,685949.
- DF40 unknown (lần dùng thứ ba, chỉ báo cáo): V6L2 ≥ P0 ở 3/8 (stargan, deepfacelab +9,3, MidJourney), ≥ a ở 1/8. Thua nặng whichfaceisreal −18,0 và CollabDiff −13,1 so với P0.
- Tóm tắt nhánh V6-lite: đổi dữ liệu SFT kéo hệ lên rõ ở deepfake ghép mặt; augmentation nén thêm 1,5–3,5 điểm. Nhưng hệ mất ảnh GAN/diffusion tạo nguyên mặt và chưa vượt X²-DFD gốc. Dừng theo PREREG.

## 12. Thăm dò A4 (post-hoc, chỉ DEV)

- **A4a TTA lật ngang** (`eval_runs/v6/a4a_flip/tables.md`; 6.258 ảnh DEV, chấm CPU): AUC M2 +0,46 [+0,12; +0,81] trên FFPP_dev, +0,14 [+0,07; +0,21] trên DFF_val. Expert đơn lẻ: |Δ| ≤ 0,4.
  - ⇒ Lợi rất nhỏ, thời gian expert gấp đôi ⇒ không đưa vào web.
- **A4b cắt mặt** (`docs/V6_FACECROP_PIPELINES.md`, `eval_runs/v6/a4b_crop/tables.md`; 1.400 frame FFPP_dev): margin ×1,25 / ×1,35 so với ×1,30 đổi AUC M2 +0,72 [−0,18; +1,59] / +0,08 [−0,76; +0,91].
  - ⇒ Cách cắt không giải thích khoảng cách ngoài miền.
  - Phát hiện kèm theo: 16.000/30.000 ảnh SFT V3 không phải mặt đã cắt (TextureDomain 512 JPEG, GANGen 128).

## 13. Báo nhầm ảnh thật ở các ngưỡng chọn trên DEV (THĂM DÒ, 12/12; `tools/v6/fpr_operating_points.py`, `eval_runs/v6/fpr_op/`)

- DEV = FFPP_dev ∪ DFF_val (gộp). Ngưỡng: Youden; FPR_DEV 10 / 5 / 2%; 3 nhãn t_low (FNR_DEV 5%) / t_high (FPR_DEV 5%). Youden tính lại khớp ngưỡng đã dùng (Δ 0).
- Bảng đầy đủ (6 hệ P0, V6L1, V6L2, a, M4, B; 5 tập chuẩn + 8 tập DF40; mức frame, video gộp, video DEV cân bằng; CI95) nằm ở `eval_runs/v6/fpr_op/tables.md`.

**FPR / FNR (%) mức frame:**

| Tập | P0 Youden (web) | P0 FPR_DEV 5% | P0 FPR_DEV 2% | V6L2 FPR_DEV 5% | a FPR_DEV 5% | M4 FPR_DEV 5% |
|---|---|---|---|---|---|---|
| CDF | 19,9 / 45,8 | 12,1 / 59,3 | 8,9 / 73,2 | 4,0 / 61,3 | 2,1 / 57,9 | 5,4 / 54,1 |
| DFDC | 25,7 / 34,3 | 18,0 / 51,3 | 11,8 / 64,0 | 11,6 / 47,3 | 7,5 / 49,7 | 10,5 / 54,1 |
| DFDCP_val | 23,9 / 25,6 | 15,5 / 40,4 | 10,7 / 55,7 | 8,9 / 38,5 | 5,7 / 44,0 | 10,5 / 44,7 |
| FFPP_test | 16,9 / 10,4 | 7,5 / 25,9 | 4,0 / 43,7 | 4,9 / 26,9 | 5,5 / 36,9 | 8,6 / 38,1 |
| DFF_test | 2,4 / 3,8 | 1,6 / 4,7 | 0,9 / 6,0 | 1,3 / 26,9 | 8,6 / 34,3 | 2,8 / 11,4 |
| DF40 deepfacelab | 34,4 / 27,8 | 17,8 / 47,5 | 9,8 / 75,2 | 11,4 / 47,6 | 6,2 / 57,8 | 15,4 / 48,2 |
| DF40 whichfaceisreal | 25,9 / 48,0 | 15,3 / 56,3 | 10,8 / 64,2 | 1,8 / 95,9 | 31,4 / 64,1 | 21,4 / 57,2 |

**3 nhãn P0 (t_low 0,1176 / t_high 0,8977), thật→Giả / giả→Thật / Không chắc (%):**
- CDF 12,1 / 25,8 / 29,7; DFDC 18,0 / 22,5 / 26,1; DFDCP_val 15,5 / 15,9 / 23,6; FFPP_test 7,5 / 4,5 / 21,7; DFF_test 1,6 / 1,9 / 3,2.

**Nhận xét:**
- Ngưỡng FPR_DEV 5% cho FPR ngoài miền cao hơn 5% ở mọi hệ (P0 12–18%, V6L2 4–12%, a 2–8%). Ngưỡng chọn trên DEV trong miền không giữ được FPR khi đổi miền.
- Mức video với DEV gộp bị DFF chi phối (1.169 ảnh thật DFF so với 140 video thật FFPP) ⇒ cần DEV cân bằng.
- Hình: `paper/figures/fig_fpr_fnr_tradeoff.*`.

## 14. Tầng 1 trên máy cho extension Kiểu 3 (THĂM DÒ, chỉ DEV, 12/12; `tools/v6/tier1_device_ref.py`, `eval_runs/v6/tier1_dev/`)

- Pipeline: YuNet → căn mặt DeepfakeBench bằng 5 điểm YuNet → blending fp32 → isotonic V3 = B. Cảnh báo khi B ≥ 0,68471 (FPR_DEV 5% của B).
- Ảnh DEV nguyên khung: 1.400 frame FFPP_dev (mẫu A4b) + 400 ảnh DFF_val gốc.

| Tập | thấy mặt | báo nhầm ảnh thật: máy / máy chủ | bắt ảnh giả: máy / máy chủ | cảnh báo trùng |
|---|---|---|---|---|
| FFPP_dev | 1.395/1.400 | 1,8 / 14,6 | 42,7 / 70,2 | 75,5% |
| DFF_val | 378/400 | 1,0 / 1,0 | 1,5 / 3,0 | 99,2% |

- JS (onnxruntime-web, Chromium 153) so với Python, 300 ảnh: thấy mặt trùng 300/300, |ΔB| p95 0,031, cảnh báo trùng 288/295.
- Thời gian mỗi ảnh (CPU máy chủ): 1 luồng 2,14 s, 2,16 giây CPU; 4 luồng 0,80 s, 3,37 giây CPU. Tải mô hình 4,1 s. Gói extension 311 MB.


## 15. V7 (12/12, "ULTIMATE PROMPT") — tốc độ, ba nhãn, addon 0.3.0, đời thực
> Nhãn: **PREREG** = luật viết trước (`docs/GATE_V7_SPEED.md`, `docs/PREREG_V7_ADDON.md`, `docs/PREREG_V7_SERVER.md`); **ĐỊNH HƯỚNG** = tập đã xem/DF40; số "trong mẫu" ghi rõ.

### 15.1 Tốc độ web (PREREG gate; curl, trung vị 10 lần)

| Đường | 1 MP trước | 1 MP sau sửa 2 | 12 MP trước | 12 MP sau sửa 2 |
|---|---|---|---|---|
| local | 1,37 s | 1,28 s | 9,35 s | 5,70 s |
| tunnel | 1,69 s | 1,58 s | 9,75 s | 6,02 s |
| Render | 2,90 s | 2,74 s | 12,25 s | 8,65 s |

Nguồn: `eval_runs/v7/a1_before_main/summary.json`, `a2_branch/summary_d1024.json`.

- **Theo bước** (12 MP, trước): decode 4,58 s (trong đó ghi PNG mức 6 mất 4,1 s), dlib 4,06 s, router 0,10 s, expert 0,16 s, LLaVA 0,21 s.
- **Gate các sửa:**

  | Sửa | Kết quả | Chi tiết |
  |---|---|---|
  | Sửa 2: dlib trên bản ≤ 1024 | **đạt** | nhãn 90/90 |
  | Sửa 2b: PNG mức 1 | đạt | không mất dữ liệu, pixel trùng |
  | Sửa 1: FE thu nhỏ 1600 | **trượt** | x4 36/40, exif 9/10 |
  | Sửa 1: FE thu nhỏ 2048 | **trượt** | x4 39/40; một ảnh thật bị gọi Giả 0,97 |

  ⇒ Bỏ hướng FE thu nhỏ. Sửa 3 (FE gọi thẳng tunnel) chờ Render deploy.
- **Click→verdict thật**, Chromium, trang Render, backend `b0241bc`: 12 MP 5,00 s (p90 5,82); 1 MP 2,21 s (`eval_runs/v7/a3_before/`).
  - Mục tiêu ≤ 1,5 s cho 12 MP chưa đạt.
- Edge tunnel: Cloudflare SIN.

### 15.2 Ba nhãn P0 (luật B2, PREREG; DF40 = định hướng)
- t_low 0,1176 (FNR_DEV 5%), t_high 0,8977 (FPR_DEV 5%). Đạt 8/8 DF40 ⇒ bật trên web (`b0241bc`).
- Bảng đủ: `eval_runs/v7/b2_three_label/tables.md`.
- Ví dụ (thật→Giả / giả→Thật, 2 nhãn → 3 nhãn):

  | Tập | thật→Giả | giả→Thật | Không chắc |
  |---|---|---|---|
  | deepfacelab | 34,4 → 17,8 | 27,8 → 14,4 | 33,8% |
  | CDF | 19,9 → 12,1 | 45,8 → 25,8 | 29,7% |

### 15.3 Addon 0.3.0 (PREREG_V7_ADDON; DEV-máy = 1.800 khung)
- **int8** (gate: AUC giảm ≤ 0,5 điểm, r ≥ 0,99): **trượt**.
  - MatMul int8: AUC 0,801 → 0,756, r = 0,914; ConvInteger không chạy được.
  - ⇒ Giữ fp32.
- **YuNet vs dlib** (IoU ≥ 0,8): **trượt**, trung vị 0,712 ⇒ giữ YuNet (pipeline tầng 1 đã có số riêng).
- **Gói:** 311 MB → **3,23 MB**; mô hình tải lần đầu, kiểm SHA-256. E2E 17/17 (`eval_runs/v7/ext_030_e2e/`).
- **Hai tầng với blending fp32** (trong mẫu, `eval_runs/v7/c3_two_tier/blending_fp32/`):
  - quyết trên máy 32,1% (FPR 1,5%, FNR 3,1%);
  - phần còn lại gửi P0, 3 nhãn ⇒ FPR 5,6%, FNR 7,7%, không chắc 17,3%.
- **Học trò C3(i)** (EfficientNet-B0 chưng cất từ P0; PREREG §2): **gate ĐẠT** ⇒ thay tầng 1 (`eval_runs/v7/c3_student/gate.json`).

  | | blending | học trò | gate |
  |---|---|---|---|
  | AUC DEV-máy (1.773) | 0,801 | **0,928** (Δ +12,6 [+10,2; +15,3]) | ≥ +2 điểm |
  | Kích thước | 338 MB | **15,3 MB** | ≤ 30 MB |
  | Chromium WASM 1 luồng, trung vị | ≈ 2,15 s | **144 ms** (p90 151) | ≤ 500 ms |

  - Train 30.000 khung, 4 miền train; trùng video/ảnh với DEV-máy = 0.
  - Chọn epoch theo DEV-dlib: epoch 9, AUC 0,923.
  - JS so với Python: AUC 0,944 / 0,942; trùng 3 nhãn 97,6%.
- **Hai tầng với học trò** (trong mẫu, `eval_runs/v7/c3_two_tier/student/`):
  - quyết trên máy **70,2%** (blending: 32,1%);
  - chỉ trên máy: FPR 4,9%, FNR 5,0%;
  - có server, 3 nhãn: FPR 7,1%, FNR 7,4%, không chắc 10,0%.
- **Gói 0.3.0 cuối:** 3,22 MB + mô hình 16 MB tải lần đầu; E2E 17/17; cảnh báo đầu tiên sau 1,9 s (`eval_runs/v7/ext_030s_e2e/`).

### 15.4 Server: ghép P0 + a (D1, ĐỊNH HƯỚNG; xác nhận = Deepfake-Eval-2024, chưa chấm)
- s = (P0 + a_cal)/2:
  - AUC tăng ở 11/13 tập;
  - FNR giảm ở 13/13 tập;
  - FPR tăng có ý nghĩa ở 9/13 tập.
  - ⇒ Đạt cả 2 tiêu chí ở 4/13 (`eval_runs/v7/d1_fusion/tables.md`).
- **Multi-adapter** (1 base + 2 LoRA, 40 ảnh DEV; `eval_runs/v7/d1_multiadapter/`):

  | | VRAM đỉnh | Thời gian |
  |---|---|---|
  | Multi-adapter | 13,53 GiB | P0 179 ms + a 179 ms = 375 ms/ảnh; đổi adapter 12 ms |
  | 1 LoRA (web hiện tại) | 13,90 GiB | 176 ms |

  - Khớp R6: |Δ| ≤ 0,0066, 40/40 đúng khuôn.

### 15.5 Suy giảm kiểu mạng xã hội (D2, PREREG; ngưỡng từ DEV sạch)
Addon tầng 1 (DEV-máy):

| Mức | AUC | giả→Thật | thật→Giả |
|---|---|---|---|
| sạch | 0,801 | 3,1% | 1,5% |
| JPEG q50 | 0,697 | 17,7% | — |
| messenger 2× | 0,710 | 16,5% | — |
| thu 0,5× | — | — | **10,0%** |

- Nguồn: `eval_runs/v7/d2_degrade/tables.md`.
- **Học trò** (cùng khung, ngưỡng chọn trên DEV-máy sạch; `tables_student.md`): AUC cao hơn blending ở **7/7 mức** (đếm bằng code).
  - sạch 0,928;
  - JPEG q50 0,871;
  - messenger 2× 0,886;
  - thu 0,5× 0,874.

**P0 (server)**: 300 thật + 300 giả mỗi tập, ngưỡng 0,461; tập đã xem ⇒ định hướng; `eval_runs/v7/d2_degrade/tables.md`.

| Mức | FFPP_test FPR / FNR % | CDF FPR / FNR % | AUC FFPP_test / CDF |
|---|---|---|---|
| sạch | 16,3 / 11,7 | 18,0 / 42,0 | 0,918 / 0,769 |
| JPEG q90 | 3,0 / 40,0 | 5,7 / 67,3 | 0,857 / 0,705 |
| JPEG q50 | 14,0 / 56,7 | 10,3 / 75,0 | 0,708 / 0,610 |
| thu 0,5× | **94,0** / 3,3 | **82,0** / 4,7 | 0,614 / 0,578 |
| messenger 2× | 9,7 / 61,0 | 12,3 / 76,0 | 0,710 / 0,586 |
| screenshot | 27,7 / 9,0 | 24,0 / 43,0 | 0,893 / 0,767 |

- Nén JPEG ⇒ P0 bỏ sót giả (FNR ×3–5).
- Ảnh bị thu nhỏ rồi phóng lại ⇒ gọi gần hết ảnh thật là Giả.
- DFF (diffusion) bền nhất: AUC ≥ 0,95, trừ thu 0,5× (0,87–0,89).
- **Hạn chế chính cho triển khai đời thực.**

### 15.6 So sánh công bằng a / A30 / P0 (D3; nguồn §10)
`eval_runs/v7/d3_fair/tables.md`.

- **Trong miền** (FFPP_test, DFF_test): P0 tốt nhất hoặc gần tốt nhất về AUC.
- **Ngoài miền** (CDF, DFDC, DFDCP): a tốt nhất.
- A30 (cùng dữ liệu SFT với P0, không Router) có FNR 60–74%. Router + định dạng câu hỏi giúp P0 giảm FNR, đổi lại FPR cao hơn.
