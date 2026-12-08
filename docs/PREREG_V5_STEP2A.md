# PREREG V5 – Bước 2A: hệ L4 = trung bình (P0, ORACLE) của LLaVA V3 (chỉ CPU, điểm có sẵn)

Viết 08/12/2026, **trước khi** tính bất kỳ số nào của L4.
Mọi phân tích không có trong tài liệu này được ghi là **"thăm dò (post-hoc)"**.
Không đổi luật sau khi đã xem kết quả.

## 0. Hệ và dữ liệu

- **L4 = (P0_fake + OR_fake) / 2**, cùng LoRA V3, cùng ảnh.
  - P0_fake: LLaVA V3 với prompt có điểm expert do Router chọn (top-1).
  - OR_fake: LLaVA V3 với prompt có điểm blending (ORACLE-blending của E2).
  - Frame nào Router đã chọn blending thì prompt OR trùng prompt P0, nên **OR_fake = P0_fake** và L4 = P0. Đây là cách E2 đã ghép (`tools/v3/e2_report.py::load`).
- **Nguồn điểm** (chỉ đọc, không chấm lại, không dùng GPU):
  - P0: `root_fix/r6_full/results_V3.csv` + `root_fix/e2/results_P0.csv`.
  - OR: `root_fix/e2/results_OR.csv` (chỉ frame có expert khác P0).
  - a: `root_fix/r6_full/results_a.csv` + `root_fix/e2/results_a.csv`.
  - Bảng frame: `root_fix/e2/frames_e2.csv`.
  - Ghép bằng `tools/v5/step1_analysis.py::load` (commit 0e11904), không sửa.
- **Đã kiểm điểm OR trên DEV trước khi viết PREREG** (chỉ đếm có hay thiếu, chưa tính chỉ số nào):

| Tập | Frame | Frame có expert OR ≠ P0 | Có trong `results_OR.csv` | OR NaN |
|---|---:|---:|---:|---:|
| FFPP_dev (DEV) | 22.354 | 4.836 | 4.836 | 0 |
| DFF_val (DEV) | 3.460 | 2.907 | 2.907 | 0 |
| CDF | 16.420 | 8.150 | 8.150 | 0 |
| DFDC | 132.116 | 44.520 | 44.520 | 0 |
| DFDCP_val | 17.222 | 5.746 | 5.746 | 0 |
| DFF_test | 3.331 | 2.788 | 2.788 | 0 |
| FFPP_test | 22.388 | 5.410 | **0** | 22.388 |

  DEV có đủ OR_fake ⇒ chọn được ngưỡng cho L4.

**Các tập:**

| Vai trò | Tập |
|---|---|
| DEV (`dev=True`), chỉ để chọn ngưỡng | FFPP_dev + DFF_val (gộp) |
| Ngoài miền | CDF, DFDC, DFDCP_val |
| Trong miền | DFF_test |
| **Thiếu** | **FFPP_test**: ORACLE chưa từng chấm trên tập này ⇒ không có L4. **Không chấm thêm.** Kết luận của bước 2A không nói gì về FFPP test. |

## 1. So sánh

- **P0** (V3 đang deploy): đối chứng chính, dùng trong tiêu chí.
- **a** (X2DFD gốc): chỉ báo, không thuộc tiêu chí.
- **M4** (bước 1: (B + R)/2 điểm expert calibrated V3, không qua LLaVA): chỉ báo AUC/FNR/FPR cạnh L4, P0, a trên cùng các tập, với t_dev riêng của M4 trên DEV gộp (như bước 1). Không thuộc tiêu chí.

## 2. Chỉ số và thống kê (giống PREREG_V5_STEP1 §3)

- **AUC:**
  - AUC frame: Mann–Whitney.
  - AUC video: trên điểm video = trung bình điểm frame. DFF chỉ báo mức frame (mỗi "video" là một ảnh).
- **Ngưỡng t_dev:**
  - Youden trên DEV gộp (FFPP_dev ∪ DFF_val, không trọng số): `roc_curve`, argmax(TPR − FPR), kẹp về [0, 1].
  - Tính riêng cho L4, P0, a; cố định trên mọi tập test và mọi lần bootstrap.
  - Kiểm: t_dev của P0 và a phải khớp E2 (0,4610168 và 0,90598983).
- **FNR/FPR:** chỉ mức frame.
  - FNR = tỉ lệ ảnh giả có điểm < t (giả lọt thành thật).
  - FPR = tỉ lệ ảnh thật có điểm ≥ t.
  - Báo thêm @0,5 để tham khảo.
- **Bootstrap:** 1.000 lần theo video.
  - Mỗi (tập, mức) dùng một `np.random.default_rng(20261001)` mới.
  - Hàng frame có trọng số bằng bội số lần video của nó được chọn.
  - Bỏ lần lặp chỉ còn một lớp. CI 95% theo phân vị 2,5 / 97,5.
  - Δ ghép cặp: L4 − P0, và L4 − a.

## 3. Tiêu chí (cố định trước khi chạy)

L4 **ĐẠT** khi thoả cả ba điều kiện, so với P0:

- **K1 (ngoài miền):** Δ AUC frame (L4 − P0) ≥ +2,0 điểm % **và** cận dưới CI95 > 0, trên **ít nhất 2/3** tập CDF, DFDC, DFDCP_val.
- **K2 (DFF):** Δ AUC frame (L4 − P0) trên DFF_test ≥ −2,0 điểm % (ước lượng điểm).
- **K3 (FNR ngoài miền):** FNR tại t_dev của L4 trừ FNR tại t_dev của P0 ≤ +1,0 điểm %, trên **mỗi** tập CDF, DFDC, DFDCP_val (ước lượng điểm).

Còn lại chỉ là thông tin, không dùng cho kết luận:
- mọi so sánh với a;
- FPR;
- mức video;
- @0,5;
- số trên DEV.

Nếu L4 không ĐẠT: ghi "L4 không đạt", không nới tiêu chí, không thử biến thể khác (trọng số khác, max, …) trong bước này.

## 4. Giới hạn (ghi trước)

1. **Các tập đều đã dùng** ở R6, E2 và bước 1.
   - Ý tưởng L4 nảy ra sau khi đã thấy P0/ORACLE trên chính các tập này (E2, bước 1). Vì vậy kết quả L4 chỉ là **tín hiệu định hướng**, không phải xác nhận sạch.
   - Muốn khẳng định cần PREREG mới trên tập chưa đụng (xem §6).
2. **Chi phí:** L4 cần gọi LLaVA **2 lần mỗi ảnh** khi Router không chọn blending. Tỉ lệ frame cần gọi lần 2 (bước 1): CDF 50%, DFDC 34%, DFDCP 33%, DFF_test 84%.
   - Thời gian LLaVA mỗi ảnh tăng tới ~2 lần, cùng VRAM (cùng LoRA).
   - Lời giải thích hiển thị cho người dùng phải chọn 1 trong 2 câu trả lời. Việc này để bước sau, không đánh giá ở đây.
3. Không có FFPP_test (§0).
4. L4 là trung bình đơn giản, trọng số 1/2 cố định; không học trên DEV.

## 5. Đầu ra

- Script mới **`tools/v5/step2a_analysis.py`**. Dùng lại `load`, `t_dev`, `analyse` của `tools/v5/step1_analysis.py` (import, không sửa).
- Kết quả trong thư mục mới **`~/hoangan/eval_runs/v5_step2a/`**:
  - `results.csv`
  - `thresholds.json`
  - `verdict.json`
  - `tables.md`
  - `SHA256_inputs.txt`
  - `SHA256_outputs.txt`
  - `command.txt`
- Chỉ CPU, ước tính < 1 phút.

## 6. Tập deepfake trên server chưa dùng ở bước nào (kiểm 08/12/2026, chỉ đọc)

**Cách kiểm:**
- Cập nhật `eval_runs/v4_prep/UNTOUCHED.md` (02/11).
- Kiểm đợt V4: `outputs/ROUTER4_V4_20261108/07_eval/frames_v4.csv` chỉ chứa 6 tập E2.
- Grep tên tập trong `outputs/`, `eval_runs/`, `tools/`. Kết quả "wdf" trong DFDC là mã video `clkxynuwdf`, không phải WildDeepfake.
- Không có thư mục dữ liệu mới nào sau 02/11.

| Tập | Trên server | Đã dùng? | Dùng làm "ngoài miền chưa đụng" được không |
|---|---|---|---|
| FaceShifter (FF++ C23) | 1.000 mp4 fake, chưa crop | Fake: chưa | **Không tính là ngoài miền**: cùng video nguồn/đích với FF++, real chính là FF++ real (đã dùng ở train/R6). Chỉ là "kỹ thuật giả mới, trong miền FF++" |
| DeepFakeDetection / Google DFD (FF++ C23) | 1.000 mp4 fake, chưa crop; chỉ QC phát hiện mặt 14/09 | Chưa chấm model nào | **Chưa đủ**: thiếu 363 video **thật** của diễn viên DFD ⇒ không đo được AUC/FPR. Chỉ đo được FNR trên fake |
| WildDeepfake | `WDF_FAST`: 21.948 frame fake + 131 frame real; 24 tar fake_test | **Đã đụng một phần**: 200 frame (12–13/09) | Không: đã đụng, gần như không có real |

- **Kết luận:** trên server **không có** tập deepfake nào vừa ngoài miền, vừa chưa đụng, vừa đủ cả thật lẫn giả.
- **Đã đụng, không tính:**
  - FFPP (4 kỹ thuật), GANGen (cả 9 GAN đều có trong train V3, kể cả `RouterSplit_v1/test_ood`), StyleGAN_FFHQ / `GramNet_full` / TextureDomain, DeepFakeFace.
  - Celeb-DF-v2, DFDC, DFDCP.
  - Các pilot nhỏ (`diffusion_matched_pilot`, `Robust_LDM_Benchmark_pilot`, `GramNet_matched_pilot`, `TextureProbe_*`), `test_imgs`.
- **Muốn có tập ngoài miền sạch thì phải tải:** DF40 (CC BY-NC, Google Form, ~93 GB test), DeeperForensics (~119 GB), hoặc 363 video real DFD (FF++ form). Chưa tải gì.
