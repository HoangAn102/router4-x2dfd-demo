# PREREG V5 – STD1: BẢNG PHỤ "GIAO THỨC CHUẨN" (ROUTER CHỈ TRAIN TRÊN FF++ c23; KHÔNG TRAIN LoRA)

Viết 08/12/2026 theo nội dung chủ dự án đã duyệt (phiên tối 08/12). Commit tài liệu này **trước khi** train.

## 0. Mục đích

- Theo giao thức chuẩn của các bài deepfake (gồm X²-DFD: train FF++ c23, test chéo bộ), kiểm tra xem riêng phần **điểm expert + Router** của mình có "đáng đua" không. Router và calibrator **chỉ học trên FF++ c23 train**; không dùng DFF/GANGen/StyleGAN.
- M4std là **điểm expert** (không qua LLaVA). Vì vậy so với a (X²-DFD gốc, có LLaVA) chỉ mang tính **định hướng**.

## 1. Dữ liệu (chỉ đọc, không tải gì)

| Phần | Nguồn | Số lượng |
|---|---|---|
| TRAIN | `outputs/ROUTER4_V3_20261030/01_calibrators/scores_V3_train.csv`, chỉ `dataset == FFPP` | 114.884 frame, 3.596 video. Generator: real, Deepfakes, Face2Face, FaceSwap, NeuralTextures (**không có FaceShifter**) |
| DEV | `scores_V3_val.csv`, chỉ `dataset == FFPP` (= FFPP_dev của E2, trùng 22.354/22.354 ảnh) | 22.354 frame |
| TEST | E2 `frames_e2.csv`: CDF, DFDC, DFDCP_val; `ffpp_test/frames_e2.csv`: FFPP_test (không trùng ảnh nào với TRAIN) | như bước 1 |

- Điểm raw 4 expert: dùng lại cột `score_*` có sẵn (như V3). **Không chạy lại expert.**

## 2. Calibrator std (CPU)

- Cùng recipe `tools/v3/fit_calibrators_v3.py`: `IsotonicRegression(y_min=1e-5, y_max=1-1e-5, out_of_bounds="clip")`, đầu ra kẹp [1e-5, 1-1e-5].
- Chỉ 1 miền (FFPP) ⇒ trọng số "bằng nhau theo miền" thành trọng số đều.
- OOF 5-fold theo cột `cal_fold` có sẵn (giữ nguyên như V3). Mô hình cuối học trên toàn bộ TRAIN FFPP, áp lên DEV và TEST.

## 3. Teacher std (CPU)

- Cùng recipe `tools/v3/build_teacher_v3.py`:
  - utility_e = clip(cal_e nếu ảnh giả, ngược lại 1 − cal_e; 1e-5, 1 − 1e-5) trên **OOF cal std**;
  - soft = softmax(U / T); hard = argmax U.
- **T = 0,200664158815338**: giá trị V3 đã khôi phục (`02_teacher/R3_teacher_report.json`), giữ nguyên, không chọn lại.
- DEV teacher dùng calibrator std cuối.

## 4. Router std (GPU nhỏ)

- **Script:** `tools/v5/train_router_std.py` là bản sao `03_router/train_router_V3.py`. **Chỉ đổi** `DOMAINS = ["FFPP"]`: script gốc in và ghi log theo đủ 4 miền nên sẽ lỗi nếu thiếu miền. Kiến trúc và tham số giữ nguyên.
- **Kiến trúc:** EfficientNet-B0 (ImageNet), 4 đầu ra.
- **Tham số** (giống `run_config.json` V3): 15 epoch, batch 128, workers 8, backbone lr 1e-4, head lr 5e-4, weight decay 1e-4, freeze 1 epoch, seed 42, WeightedRandomSampler nghịch đảo số mẫu mỗi miền (ở đây 1 miền). Transform train: Resize256-RandomCrop224-Flip; val: Resize256-CenterCrop224.
- **Chọn checkpoint:** `macro_val_utility` trên DEV (= utility FFPP val). TEST không dùng.
- **Ước tính:** V3 mất ~365 s/epoch cho 275.201 frame ⇒ FFPP 114.884 frame mất ~150–160 s/epoch ⇒ ~40–45 phút cho 15 epoch. VRAM vài GB, chạy được song song với web.

## 5. Chấm và hệ so sánh

- Router std top-1 trên mọi frame DEV + TEST (transform val). Điểm expert raw lấy từ `frames_e2.csv` (`score_*`) rồi qua calibrator std.

| Hệ | Định nghĩa | Vai trò |
|---|---|---|
| **M4std** | (B + M2std)/2 | **Hệ được đánh giá** |
| B | Điểm calibrated std của blending | Thành phần |
| M2std | Điểm calibrated std của expert Router std chọn | Thành phần |
| a | X²-DFD gốc chạy lại (E2/R6) | **Đối chứng của tiêu chí** |
| P0 | V3 đang deploy | Tham khảo |

## 6. Chỉ số, thống kê

- Như bước 1 (`tools/v5/step1_analysis.py::analyse`, import):
  - AUC frame và video (điểm video = trung bình frame);
  - FNR/FPR tại t_dev;
  - bootstrap 1.000 lần theo video, seed 20261001, CI percentile;
  - Δ ghép cặp so với a.
- **t_dev:**
  - Các hệ std (B, M2std, M4std): Youden trên **DEV = FF++ val** (`step1_analysis.t_dev`).
  - a và P0: giữ t_dev đã có (E2: 0,90598983 và 0,4610168), chỉ báo.
- **Tập:** CDF, DFDC, DFDCP_val (ngoài miền); FFPP_test (trong miền). FFPP_dev báo riêng (trong mẫu).

## 7. Tiêu chí "đáng đua giao thức chuẩn" (cố định khi commit)

- **ĐẠT** khi cả hai điều kiện đúng:
  1. M4std có Δ AUC frame so với a ≥ 0 **và** cận dưới CI95 của Δ > 0 trên **≥ 2/3 số tập ngoài miền** (≥ 2 trong 3: CDF, DFDC, DFDCP_val);
  2. FFPP_test: Δ AUC frame (M4std − a) ≥ −2,0 điểm.
- Chỉ báo, không thuộc tiêu chí: AUC video, FNR/FPR, B, M2std, P0, phân bố nhánh Router std.
- **Ghi rõ:** M4std là điểm expert (không qua LLaVA) ⇒ "ĐẠT" chỉ có nghĩa là **đáng thử** đua giao thức chuẩn với LLaVA. Không phải kết luận M4std tốt hơn X²-DFD.

## 8. Đầu ra

- `~/hoangan/eval_runs/v5_std1/`:
  - `calibrators_std.joblib`, `teacher_{train,val}_std.csv`, `router/` (`best.pt`, `history.csv`, `run_config.json`);
  - `scores_std.csv`, `systems.csv`, `tables.md`, `verdict.json`;
  - SHA-256 đầu vào/đầu ra, `command.txt`.
- **Script:** `tools/v5/std1_prepare.py` (calibrator + teacher), `tools/v5/train_router_std.py`, `tools/v5/std1_score.py` (Router std top-1), `tools/v5/std1_analysis.py`.

## 9. Giới hạn biết trước

1. **`cal_fold` của V3 chia theo frame, không theo video**: 3.596/3.596 video FFPP có frame ở nhiều fold. Giữ nguyên để đúng recipe V3. OOF vì vậy hơi lạc quan (frame cùng video ở fold khác).
2. **Các tập test đã xem** ở R6/E2 và bước 1/2A/2B/2C (dù Router std chưa từng thấy chúng) ⇒ kết quả là định hướng, không phải xác nhận.
3. M4std không có lời giải thích, nên chưa phải hệ thay thế X²-DFD.
4. Điểm expert raw đã tính trên crop DeepfakeBench (CỔNG 0: crop có thể khác tác giả), giống mọi so sánh trước.
