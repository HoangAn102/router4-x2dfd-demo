# PREREG V5 – Bước 1: phân tích trên điểm có sẵn (chỉ CPU, không train)

Viết 08/12/2026, **trước khi** chạy bất kỳ phân tích nào dưới đây.
Mọi phân tích không có trong tài liệu này được ghi là **"thăm dò (post-hoc)"**.
Không đổi luật sau khi đã xem kết quả.

## 0. Dữ liệu (chỉ đọc, không chấm lại)

| Thành phần | Đường dẫn | Cột dùng |
|---|---|---|
| Bảng frame E2 | `eval_runs/root_fix/e2/frames_e2.csv` (194.903 dòng) | `dataset, video, label, image_path, dev, score_{blending,diffusion,frequency,texture}` (raw), `p_*`, `P0_expert, router_conf, P1_expert, OR_expert, P0_cal, P1_cal, OR_cal` |
| FFPP test | `eval_runs/root_fix/e2/ffpp_test/frames_e2.csv` (22.388 frame, 700 video) | như trên |
| LLaVA (a) | `root_fix/r6_full/results_a.csv` + `root_fix/e2/results_a.csv` | `image_path, a_fake` |
| LLaVA V3-P0 | `root_fix/r6_full/results_V3.csv` + `root_fix/e2/results_P0.csv` | `image_path, V3_fake` |
| LLaVA V3-P1 / ORACLE | `root_fix/e2/results_P1.csv`, `results_OR.csv` (chỉ frame có expert khác P0; còn lại = P0, vì cùng prompt) | `image_path, V3_fake` |
| Calibrator | `outputs/ROUTER4_V3_20261030/01_calibrators/calibrators_V3.joblib` | `["experts"][e]` = IsotonicRegression |

- Ghép điểm LLaVA đúng như `tools/v3/e2_report.py::load`.
- Đã kiểm trước khi viết PREREG:
  - Không có NaN trong `score_*` và `*_cal`.
  - `cal[e].predict(score_e)` tái tạo `P0_cal` (sai lệch tối đa 1,3e-15).
  - FFPP test chỉ có LLaVA (a) và P0 (lấy từ R6). **P1 và ORACLE chưa chấm trên FFPP test**: bước 1 không chạy GPU, nên hai hệ này để trống trên FFPP test.
- Ghi sha256 của mọi file đầu vào vào `eval_runs/v5_step1/SHA256_inputs.txt`.

**Các tập:**

| Vai trò | Tập | Ghi chú |
|---|---|---|
| DEV (`dev=True`) | FFPP_dev (22.354 frame / 700 video), DFF_val (3.460 ảnh) | Nơi **duy nhất** để chọn ngưỡng và học tham số |
| Ngoài miền | CDF (16.420 / 518), DFDC (132.116 / 4.704), DFDCP_val (17.222 / 652) | Manifest Bảng 4 cũ |
| Trong miền (test) | FFPP_test (22.388 / 700), DFF_test (3.331 ảnh) | |

- DFF: mỗi "video" là một ảnh, nên chỉ báo mức frame.
- **Giới hạn trung thực:** mọi tập test ở trên đã được xem ở R6/E2. Kết quả bước 1 chỉ là **tín hiệu định hướng**, không phải xác nhận sạch. Phương án nào đi tiếp phải được xác nhận trên tập chưa đụng (FaceShifter, xem `v4_prep/UNTOUCHED.md`) theo một PREREG riêng.

## 1. Câu hỏi

**(a) Router V3 chọn expert nào trên từng tập?** (chỉ mô tả, không có CI)
- Theo tập × nhãn (thật/giả): tỉ lệ `P0_expert` ∈ {blending, diffusion, frequency, texture}.
- `router_conf`: trung vị, và tỉ lệ < 0,30.
- Tỉ lệ frame P1 đổi expert so với P0.

**(b) FNR và FPR của từng hệ LLaVA: a, V3-P0, V3-P1, ORACLE.**
- FNR = tỉ lệ ảnh **giả** có điểm < t (giả lọt thành thật).
- FPR = tỉ lệ ảnh **thật** có điểm ≥ t (báo nhầm thật thành giả).
- Ngưỡng t:
  - t_dev: Youden trên DEV, tính riêng cho từng hệ;
  - 0,5, để đối chiếu với E2.
- Kèm AUC frame và AUC video.

**(c) Ghép điểm Blending với expert Router chọn có giúp ngoài miền mà không làm DFF tụt mạnh không?**
- Đây là các điểm ở mức expert, không qua LLaVA, nên không phải hệ đang deploy.
- Câu hỏi là: đưa thêm điểm blending có mang thêm tín hiệu không.

## 2. Các cách ghép điểm (câu c)

- c_e = `cal[e].predict(score_e)`: điểm calibrated V3 của expert e.
- B = c_blending.
- R = c_(P0_expert), tức `P0_cal`. Khi Router chọn blending thì R = B.

| Mã | Cách | Tham số học trên DEV |
|---|---|---|
| M1 | chỉ Blending: B | — |
| M2 | chỉ Router P0: R (**mốc so sánh chính**) | — |
| M3 | max(B, R) | — |
| M4 | (B + R) / 2 | — |
| M5 | trung bình 4 expert: (c_b + c_d + c_f + c_t) / 4 | — |
| M6 | hồi quy logistic trên (B, R) | có |
| M7 | hồi quy logistic trên (c_b, c_d, c_f, c_t) | có |

**Hồi quy logistic (M6, M7), cố định trước:**
- Đặc trưng: logit(clip(c, 1e-5, 1 − 1e-5)), chuẩn hoá bằng `StandardScaler` fit trên DEV.
- Mô hình: `sklearn.linear_model.LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000)`.
- Học trên **toàn bộ DEV**. Trọng số mẫu được đặt để mỗi tập DEV (FFPP_dev, DFF_val) có tổng trọng số bằng nhau, như giao thức calibrator V3 ("equal per-dataset weight").
- Không dò C, không dò đặc trưng, không dùng tập test.
- Điểm DEV của M6 và M7 là điểm trong mẫu (in-sample): chỉ báo, không dùng cho tiêu chí.

## 3. Chỉ số và thống kê

- **AUC frame:** Mann–Whitney.
- **AUC video:** trên điểm video = trung bình điểm frame (như E2).
- **Ngưỡng t_dev:** `roc_curve` trên DEV gộp (FFPP_dev ∪ DFF_val, không trọng số, như `e2_report.t_dev`), lấy argmax(TPR − FPR), kẹp về [0, 1].
  - Tính một lần cho mỗi hệ hoặc cách ghép, rồi giữ cố định trên mọi tập test và mọi lần bootstrap.
  - Kiểm: t_dev của a và P0 phải khớp E2 (0,90598983 và 0,4610168).
- **FNR/FPR:** chỉ ở mức frame.
- **Bootstrap:** giao thức E2 (`tools/v3/e2_stats.py`), chỉ đổi số lần thành **1.000** theo yêu cầu.
  - Lấy mẫu lại **theo video**. Mỗi (tập, mức, chỉ số) dùng một `np.random.default_rng(20261001)` mới.
  - Hàng frame có trọng số bằng bội số lần video của nó được chọn.
  - Bỏ lần lặp chỉ còn một lớp. CI 95% theo phân vị 2,5 / 97,5.
- **So sánh cặp:** Δ = M − M2, và Δ = M − M1, trên cùng các lần lặp.
  - Ở câu (b): Δ = hệ − a, và Δ = hệ − P0.

## 4. Tiêu chí "đáng làm tiếp" (cố định trước khi chạy)

Một cách ghép M ∈ {M3, M4, M5, M6, M7} **ĐẠT** khi thoả cả bốn điều kiện C1–C4, so với M2:

- **C1 (ngoài miền):**
  - Δ AUC frame ≥ +2,0 điểm % **và** cận dưới CI95 > 0 trên **ít nhất 2/3** tập CDF, DFDC, DFDCP_val;
  - **và** không tập ngoài miền nào có Δ (ước lượng điểm) < 0.
  - **Đối chứng là M2**: cùng cấp điểm expert, không qua LLaVA. Các hệ LLaVA a, P0, P1, ORACLE chỉ báo để tham khảo, **không** dùng trong tiêu chí nào.
- **C2 (DFF không tụt mạnh):** Δ AUC frame trên DFF_test ≥ −2,0 điểm % (ước lượng điểm).
- **C3 (FFPP không tụt mạnh):** Δ AUC frame trên FFPP_test ≥ −2,0 điểm % (ước lượng điểm).
- **C4 (không để lọt thêm ảnh giả ngoài miền):**
  - FNR tại ngưỡng Youden chọn trên DEV **không tăng quá 1,0 điểm %** so với M2, trên **mỗi** tập CDF, DFDC, DFDCP_val (ước lượng điểm).
  - Mỗi cách dùng t_dev riêng của nó; M2 dùng t_dev của M2.

**Kết luận:**
- **"Đáng làm tiếp"** nếu ít nhất một cách ghép ĐẠT.
- Nếu nhiều cách ĐẠT, cách đi tiếp **không** chọn theo AUC test cao nhất. Lấy cách **đầu tiên** ĐẠT theo thứ tự ưu tiên cố định trước, đơn giản trước: **M3 max(B,R) → M4 trung bình(B,R) → M5 trung bình 4 → M6 logistic(B,R) → M7 logistic(4)**.
  - Lý do: cách đơn giản ít học thuộc DEV và dễ giải thích. DEV toàn trong miền, nên logistic dễ thiên về expert trong miền.
- Nếu không cách nào ĐẠT: ghi "không đáng làm tiếp theo hướng ghép điểm", không nới tiêu chí.
- Chỉ là thông tin, không dùng cho kết luận: FPR tại t_dev, mọi chỉ số mức video, FNR/FPR @0,5, và mọi so sánh với hệ LLaVA.

## 5. Đầu ra

- Script **`tools/v5/step1_analysis.py`**: file mới, không sửa file có sẵn, không đụng `web/`.
- Kết quả trong thư mục mới **`~/hoangan/eval_runs/v5_step1/`**:
  - `router_dist.csv`
  - `systems.csv` (câu b)
  - `combos.csv` (câu c)
  - `lr_coef.json`
  - `thresholds.json`
  - `verdict.json`
  - `tables.md`
  - `SHA256_inputs.txt`
  - `SHA256_outputs.txt`
  - `command.txt`
- Chỉ CPU, một tiến trình, ước tính 15–30 phút (DFDC 132k frame × 1.000 lần lặp). Chạy bằng `~/hoangan/.venv-test`.
