# PREREG V5 – BƯỚC 2C: NGƯỠNG THEO NHÁNH ROUTER, ĐẦU RA 3 NHÃN, MỨC VIDEO (CHỈ CPU, ĐỊNH HƯỚNG)

Viết 08/12/2026 theo quyết định Q2 của chủ dự án; thêm mục (c) mức video theo yêu cầu cùng ngày. **Duyệt 08/12/2026** (3 quyết định của chủ dự án ghi trong §2.2, §2.3, §2.4).

- Mọi tập test dưới đây **đã xem** ở R6/E2/bước 1/2A/2B ⇒ kết quả chỉ mang tính **định hướng**.
- Không có tiêu chí đạt/trượt.
- Không dùng kết quả này để chọn hệ hay ngưỡng cho web. Việc đó phải qua `PREREG_V5_CONFIRM` trên tập chưa đụng.

## 1. Dữ liệu và hệ

- **Điểm có sẵn:** `tools/v5/step1_analysis.py::load()` + `add_methods()` (import, không sửa). Đầu vào và SHA-256 như bước 1/2A.
- **Hệ** (quy ước điểm ≥ t ⇒ giả):

  | Hệ | Định nghĩa |
  |---|---|
  | M2 | Điểm calibrated của expert Router chọn |
  | M4 | (c_blending + M2)/2 |
  | P0 | LLaVA V3, đang deploy |
  | L4 | (P0 + OR)/2 |
  | a | X2DFD gốc |

- **Nhánh** = cột `P0_expert` (expert Router V3 top-1). Có ở mọi tập; không có giá trị thiếu (đã kiểm).
- **DEV** = FFPP_dev ∪ DFF_val (`dev=True`), gộp, không trọng số, như bước 1/2A/2B.
- **Tập báo cáo:** CDF, DFDC, DFDCP_val, FFPP_test, DFF_test. L4 không có trên FFPP_test (thiếu ORACLE). DEV báo riêng, ghi là "trong mẫu".

## 2. Ngưỡng (chỉ chọn trên DEV)

### 2.1 Ngưỡng chung (G)

- **t_dev** = Youden trên DEV gộp (`step1_analysis.t_dev`). Giá trị đã có ở `v5_step1/thresholds.json` và `v5_step2a/thresholds.json`.
- **t_low** = ngưỡng **lớn nhất** có FNR_DEV ≤ 5%.
- **t_high** = ngưỡng **nhỏ nhất** có FPR_DEV ≤ 5%.
- t_low và t_high tính đúng như `tools/v5/step2b_operating_points.py` (`t_fnr`, `t_fpr`; import, không sửa). Với ngưỡng chung, các giá trị này đã có ở `v5_step2b_operating_points/thresholds.json`, và t_low < t_high ở cả 5 hệ.

### 2.2 Ngưỡng theo nhánh (B) — mục (a) của Q2

- Với mỗi hệ và mỗi nhánh e: tính t_dev(e), t_low(e), t_high(e) giống §2.1, nhưng chỉ trên frame DEV có `P0_expert = e`.
- **Nhánh nào có < 200 frame DEV ở BẤT KỲ lớp nào (thật hoặc giả) thì dùng ngưỡng chung** của §2.1 cho nhánh đó, áp dụng cả t_dev, t_low, t_high (quyết định 1 của chủ dự án).
- Số frame DEV theo nhánh (thật / giả), đếm 08/12 bằng `load()` + `add_methods()`. Đây chỉ là số đếm, chưa tính chỉ số nào:

  | Nhánh | Thật | Giả | Tổng | Lớp nào < 200? | Ngưỡng |
  |---|---|---|---|---|---|
  | blending | 3.395 | 14.676 | 18.071 | không | riêng |
  | diffusion | 457 | 2.155 | 2.612 | không | riêng |
  | frequency | 445 | 3.175 | 3.620 | không | riêng |
  | texture | 1.349 | **162** | 1.511 | **giả** | **chung** |

  - ⇒ blending, diffusion, frequency dùng ngưỡng riêng; **texture dùng ngưỡng chung** (162 frame giả < 200).
- **Quy tắc kỹ thuật** (không phải lựa chọn theo kết quả): nếu một nhánh không có frame của một lớp trên DEV thì ngưỡng đó không xác định ⇒ dùng ngưỡng chung. Hiện không xảy ra.

### 2.3 Đầu ra 3 nhãn — mục (b) của Q2

- Thứ tự gán nhãn:
  - điểm ≥ t_high ⇒ **"Giả"**;
  - nếu không, điểm < t_low ⇒ **"Thật"**;
  - còn lại ⇒ **"Không chắc"**.
- Nếu một nhánh có t_low > t_high thì vùng "Không chắc" rỗng. Thứ tự trên khi đó tương đương nhãn 2 lớp tại t_high. Ghi lại nhánh nào gặp trường hợp này.
- Thứ tự này đã được duyệt (quyết định 2).

### 2.4 Mức video — mục (c)

- **Điểm video** = trung bình điểm các frame của video. Video lấy theo cột `video`; mọi video chỉ có 1 nhãn (đã kiểm: 0 video lẫn nhãn).
  - DFF_val/DFF_test mỗi "video" là 1 ảnh ⇒ mức video trùng mức frame.
  - FFPP/CDF/DFDC: 32 frame/video (DFDCP_val: trung vị 32, tối đa 60).
- **Ngưỡng video** chọn trên **DEV ở mức video**: video DEV gộp FFPP_dev ∪ DFF_val, mỗi video 1 điểm, không trọng số. Ba ngưỡng như §2.1:
  - t_dev,v = Youden;
  - t_low,v = lớn nhất có FNR_DEV,video ≤ 5%;
  - t_high,v = nhỏ nhất có FPR_DEV,video ≤ 5%.
  - Không dùng lại ngưỡng frame.
- **Chỉ báo G2v và G3v** (ngưỡng video chung). **Không làm** ngưỡng video theo nhánh (quyết định 3).
- Thông tin (lý do bỏ B2v/B3v): số video DEV theo nhánh đa số (thật / giả), chỉ đếm:

  | Nhánh | Thật | Giả | Tổng |
  |---|---|---|---|
  | blending | 628 | 498 | 1.126 |
  | diffusion | 189 | 2.071 | 2.260 |
  | frequency | 136 | 277 | 413 |
  | texture | 356 | **5** | 361 |

  - Nhánh texture chỉ có 5 video giả DEV.

## 3. Các cấu hình được báo

| Mã | Ngưỡng | Đầu ra |
|---|---|---|
| G2 | t_dev chung | 2 nhãn (đối chứng: cách hiện tại) |
| B2 | t_dev theo nhánh | 2 nhãn (Q2a) |
| G3 | t_low / t_high chung | 3 nhãn (Q2b) |
| B3 | t_low / t_high theo nhánh | 3 nhãn (Q2a + Q2b) |
| G2v | t_dev,v chung (mức video) | 2 nhãn trên video (Q2c) |
| G3v | t_low,v / t_high,v chung (mức video) | 3 nhãn trên video (Q2c) |

## 4. Chỉ số (mức frame cho G2/B2/G3/B3; mức video cho G2v/G3v)

- **2 nhãn:**
  - FNR = tỉ lệ ảnh giả bị báo "Thật";
  - FPR = tỉ lệ ảnh thật bị báo "Giả".
- **3 nhãn:**
  1. tỉ lệ ảnh giả bị báo "Thật";
  2. tỉ lệ ảnh thật bị báo "Giả";
  3. tỉ lệ "Không chắc" trên toàn tập, trên ảnh thật và trên ảnh giả.
- **Phụ** (để hiểu kết quả, không diễn giải thành kết luận):
  - phân bố nhánh mỗi tập;
  - các chỉ số trên tách theo nhánh;
  - kiểm trên DEV: FNR/FPR_DEV theo từng nhánh phải ≤ 5% ở B3, theo cách chọn.
- **Mức video:** cùng các chỉ số, nhưng trên video (mỗi video đếm 1 lần). Báo kèm AUC video (đã có ở bước 1/2A) để đối chiếu.
- **CI95:** bootstrap 1.000 lần, lấy lại theo **video**; mỗi frame (mức frame) hoặc mỗi video (mức video) mang trọng số bằng số lần video của nó được rút; khoảng percentile.
  - Seed 20261001, tạo `default_rng` mới cho mỗi (tập, cấu hình).
  - Giống giao thức `step1_analysis.analyse`, nhưng viết lại cho nhãn 3 lớp. Kiểm: với G2, kết quả phải trùng `analyse(level="frame")` (FNR/FPR tại t_dev) tới 1e-12. Với G2v, khi đưa vào cùng ngưỡng, kết quả phải trùng `analyse(level="video")` tới 1e-12.
- **Ngưỡng cố định trong bootstrap:** chỉ lấy lại mẫu tập test, không chọn lại ngưỡng.

## 5. Đầu ra

- **Thư mục:** `~/hoangan/eval_runs/v5_step2c/`. Gồm:
  - `thresholds.json` (mọi ngưỡng, kèm FNR/FPR_DEV kiểm lại, số frame DEV mỗi nhánh);
  - `results.csv`;
  - `tables.md`;
  - `command.txt`;
  - `SHA256_inputs.txt`, `SHA256_outputs.txt`.
- **Script:** `tools/v5/step2c_branch_3label.py` (file mới). Chạy bằng `~/hoangan/.venv-test/bin/python`, chỉ CPU.
- Commit PREREG này **trước khi** chạy script. Script commit riêng.

## 6. Giới hạn biết trước

1. Các tập test đều đã xem ⇒ định hướng.
2. DEV gộp FFPP + DFF, không trọng số: FFPP_dev chiếm 17.518/18.071 frame DEV của nhánh blending. Ngưỡng nhánh blending gần như là ngưỡng của FFPP.
3. Nhánh texture có ít frame giả DEV (162) ⇒ dùng ngưỡng chung (§2.2). B2/B3 trên nhánh texture vì thế trùng G2/G3.
4. Ngưỡng 5% được giữ đúng trên DEV, nhưng không bảo đảm trên tập khác miền (T2 đã thấy: L4 bỏ lọt 74,8% ảnh giả DFF_test ở FPR_DEV = 5%).
5. **DEV mức video lệch về DFF:** 3.460/4.160 video DEV là ảnh đơn DFF_val; FFPP_dev chỉ có 700 video. Ngưỡng video vì thế phụ thuộc nhiều vào DFF.
6. **Video trên web hiện BLOCKED** (X2DFD không có giao thức video). Mục (c) chỉ là phân tích, không phải đề xuất bật tổng hợp video. Bật thì cần PREREG riêng.
7. Nhãn "Không chắc" chưa có trên web. Nếu sau này dùng, cần thiết kế FE riêng và PREREG xác nhận.
