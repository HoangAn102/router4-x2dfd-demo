# PREREG V5 – XÁC NHẬN TRÊN DF40 "UNKNOWN"

Chốt 09/12/2026 theo quyết định của chủ dự án (Q16 (a)–(e)). **Commit trước khi giải nén, chấm hay phân tích bất kỳ ảnh DF40 nào.**
- Sau khi commit thì không đổi luật. Mọi phân tích ngoài tài liệu này ghi "thăm dò (post-hoc)".
- Tách từ `docs/PREREG_V5_CONFIRM_DRAFT.md`. Bộ ảnh người Việt để PREREG riêng sau.

## 0. Bối cảnh

- **Bước 1** (`docs/PREREG_V5_STEP1.md`): M4 = (B + R)/2 (điểm expert calibrated V3) đạt C1–C4 so với M2.
- **Bước 2A** (`docs/PREREG_V5_STEP2A.md`): L4 = (P0 + ORACLE)/2 (LLaVA V3) đạt K1–K3 so với P0.
- Cả hai chỉ dùng tập đã xem ⇒ mới là định hướng.
- **Mục tiêu:** xác nhận hoặc bác bỏ trên dữ liệu chưa dùng ở bất kỳ bước train/dev/test/chọn nào.

## 1. Dữ liệu: DF40 test, nhóm "unknown" (CC BY-NC 4.0)

- **Nguồn:**
  - Thư mục Drive tập test DF40 (40 zip; `eval_runs/v5_df40/drive_listing.json`).
  - Tải 09/12 01:40–02:00 UTC vào `~/hoangan/datasets/DF40_unknown/zips/`, 10,57 GB.
  - SHA-256 và cấu trúc từng zip: `eval_runs/v5_df40/zip_structure.json` (đọc danh sách trong zip, bỏ `__MACOSX`).
- **Số ảnh theo cấu trúc zip:**

  | Phương pháp | Ảnh giả | Ảnh thật riêng | Dạng | Đơn vị bootstrap | Vào H1/H2? |
  |---|---|---|---|---|---|
  | stargan | 1.984 | 1.984 | ảnh đơn | ảnh | có |
  | starganv2 | 2.000 | 2.000 | ảnh đơn | ảnh | có |
  | styleclip | 2.824 | 1.000 | ảnh đơn | ảnh | có |
  | whichfaceisreal | 1.001 | 1.000 | ảnh đơn | ảnh | có |
  | MidJourney | 635 | 1.000 | ảnh đơn | ảnh | có |
  | CollabDiff | 1.000 | 1.000 | ảnh đơn (mỗi ảnh giả 1 thư mục) | ảnh | có |
  | heygen | 1.605 (51 video) | 7.536 (50 clip) | khung hình video | video | có |
  | deepfacelab | 3.122 (100 video) | 1.547 (49 video) | khung hình video | video | có (xem §1.2) |
  | e4e | 60.123 | **0** | dựng lại từ `cdf/Celeb-real`, `cdf/YouTube-real`, `ff/000…` | — | **KHÔNG** (§1.2) |

- ⇒ **8 tập ngoài miền.** Ngưỡng 2/3 làm tròn lên ⇒ **≥ 6/8**.

### 1.1 Lấy mẫu (seed 20261208, riêng từng phương pháp và từng lớp)

- **Ảnh thật:** chỉ ảnh thật riêng trong zip của phương pháp đó (thư mục `real/`). Không dùng real FF++/Celeb-DF.
- **Dạng ảnh đơn:** lấy ngẫu nhiên 1.500 ảnh (`numpy.random.default_rng(20261208)`, hoán vị danh sách tên đã sắp xếp). Ít hơn 1.500 thì lấy hết.
- **Dạng khung hình video:**
  - Video = thư mục cha của frame. Hoán vị danh sách video đã sắp xếp theo seed. Lấy lần lượt từng video, mỗi video tối đa **c** frame cách đều (`numpy.linspace` trên danh sách frame đã sắp xếp, làm tròn, bỏ trùng). Dừng khi đủ 1.500 frame; video cuối có thể bị cắt bớt để đúng 1.500.
  - **c = 8 mặc định.** Nếu với c = 8 một lớp bất kỳ của tập đó có < 1.000 frame ⇒ dùng **c nhỏ nhất trong 9…32** sao cho mọi lớp của tập đạt ≥ 1.000 frame (hoặc lấy hết nếu không lớp nào đạt). Không có c nào đạt thì c = 32.
  - Cùng c cho cả 2 lớp của tập. Giá trị c và số video ghi lại.
- Bỏ `__MACOSX/` và `._*`. Ảnh không đọc được: loại, ghi số.
- **Chỉ giải nén các tệp được chọn**, vào `~/hoangan/datasets/DF40_unknown/extracted/<phương pháp>/`.

### 1.2 Quyết định về e4e và deepfacelab (bằng chứng, chốt trước khi chấm)

- **e4e: LOẠI.**
  - Zip không có thư mục ảnh thật.
  - Ảnh giả là ảnh dựng lại (inversion) từ `cdf/Celeb-real`, `cdf/YouTube-real` (Celeb-DF thật, đã dùng ở test E2) và `ff/000…` (FF++ thật, đã dùng ở train).
- **deepfacelab: GIỮ.** Ba bằng chứng độc lập cho thấy nó không dựng từ FF++:
  1. README DF40 (đọc 08/11/2026, ghi trong `outputs/ROUTER4_V4_20261108/V4_NIGHT_REPORT.md` §5): bảng kỹ thuật ghi "DeepFaceLab (**UADFV**)", thuộc nhóm "Không có CDF (nguồn khác)". Lần đọc lại 09/12 bị 404; không có bản khác.
  2. Cấu trúc tên:
     - ảnh thật `real/frames/0000…0048` = **49 video**, đúng bằng số video thật của UADFV;
     - ảnh giả `fake/frames/AAAA_BBBB` = cặp hoán đổi nội bộ trong 49 ID đó (ví dụ `0000_0001`, `0047_0046`);
     - FF++ dùng ID 3 chữ số 000–999 và cặp `XXX_YYY`.
  3. So ảnh (`eval_runs/v5_df40/provenance/dfl_vs_ffpp.json`), tương quan ảnh xám 64×64:
     - frame 000 của 146 video deepfacelab so với frame 000 của 999 video thật FF++ c23: **0/146 cặp > 0,95**; tốt nhất 0,867, trung vị 0,704;
     - mức nền giữa các video FF++ **khác nhau** với nhau: trung vị 0,699, tối đa 0,902.
  - UADFV chưa dùng ở bất kỳ bước train/dev/test nào của dự án.

### 1.3 Kiểm rò rỉ (trước khi chấm)

- So SHA-256 nội dung của mọi tệp DF40 được chọn với mọi ảnh của các nguồn train/fit trong `tools/v3/r6_leak_check.py` (SOURCES) và mọi frame test E2/R6.
- Lọc trước theo kích thước tệp, rồi băm các tệp trùng kích thước. Trùng ⇒ loại, ghi số.

## 2. Tiền xử lý và chấm (giống web; commit web lúc chấm ghi lại)

- **Cắt mặt:** `FaceCropper.crop_face_file_with_detector` của web với `FACE_CROP_BACKEND=dlib` (dlib DeepfakeBench; không thấy mặt thì YuNet rồi Haar).
  - Ảnh DF40 đã cắt sẵn vẫn đi qua hàm này, như khi người dùng tải lên.
  - `NO_FACE_DETECTED`: loại, báo số theo tập và lớp; không thay bằng ảnh gốc.
- **Router V3:** `RouterClient.route_image` của web (top-1, confidence).
- **4 expert:**
  - `ExpertClient.compute_expert_scores_batch` của web với `EXPERT_PERSISTENT_WORKERS=true`, lô 64.
  - Frequency luôn độn lô lên 64 (main `eb76545`) ⇒ **chế độ lô ≥ 8, khớp calibrator V3** (F1, `eval_runs/v5_freq_batch/FINDINGS.md`).
  - Calibrator V3.
- **LLaVA V3** (`tools/v3/r6_batched.py --system V3`, teacher-forced, verify như E2):
  - P0: prompt expert Router chọn;
  - ORACLE: prompt blending, chỉ chấm frame có Router ≠ blending; frame còn lại ORACLE = P0, như E2.
- **a (X2DFD gốc):** câu hỏi tác giả (`tools/v3/r6_author_questions.py`), `r6_batched.py --system a`.
- **GPU:** LLaVA cần dừng web; mỗi lần ≤ 3 giờ (chủ dự án duyệt 09/12).

## 3. Hệ

| Hệ | Định nghĩa | Vai trò |
|---|---|---|
| **L4** | (P0_fake + OR_fake)/2 | Giả thuyết H1 |
| P0 | V3 đang deploy | Đối chứng H1 |
| **M4** | (c_blending + c_Router)/2 | Giả thuyết H2 |
| M2 | c_Router | Đối chứng H2 |
| B | c_blending (blending đứng riêng) | Tham khảo |
| a | X2DFD gốc | Tham khảo |

## 4. Ngưỡng (từ DEV hiện tại, không chọn lại)

| Hệ | t_dev (Youden, DEV gộp FFPP_dev ∪ DFF_val) | Ngưỡng FPR_DEV = 5% |
|---|---|---|
| P0 | 0,4610168 | 0,8977 |
| L4 | 0,500000015 | 0,8245 |
| M2 | 0,625219 | 0,6847 |
| M4 | 0,632158 | 0,6847 |
| B | 0,660994 | — |
| a | 0,90598983 | 0,9790 |

- Nguồn: `eval_runs/v5_step1/thresholds.json`, `v5_step2a/thresholds.json`, `v5_step2b_operating_points/thresholds.json`.
- Phân tích đọc giá trị chính xác từ các file này, không dùng số làm tròn ở bảng.

## 5. Chỉ số, thống kê, tiêu chí (cố định khi commit)

- **Chỉ số:** AUC frame (tập dạng video: thêm AUC video, điểm video = trung bình frame); FNR/FPR tại t_dev.
- **Thống kê:** bootstrap 1.000 lần theo đơn vị ở §1, seed 20261001, `tools/v5/step1_analysis.py::analyse`. Δ ghép cặp.
- **Tập ngoài miền:** 8 phương pháp ở §1.

### H1 — L4 so với P0. ĐẠT khi cả K1–K4

- **K1:** Δ AUC frame ≥ +2,0 điểm **và** cận dưới CI95 > 0 trên **≥ 6/8** tập.
- **K2:** DFF_test Δ AUC frame ≥ −2,0 điểm. Hàng rào trong miền; **đã biết −1,34, đạt** (`v5_step2a/verdict.json`).
- **K3:** ΔFNR tại t_dev ≤ +1,0 điểm trên **mỗi** tập (ước lượng điểm).
- **K4** (chuyển sang DF40, quyết định (a)):
  - Trên mỗi tập, tại ngưỡng FPR_DEV = 5% của từng hệ (L4 0,8245; P0 0,8977), FNR(L4) ≤ FNR(P0) + 5,0 điểm (ước lượng điểm).
  - Phải đạt trên **≥ 6/8** tập (cùng số với K1).

### H2 — M4 so với M2. ĐẠT khi cả C1–C4

- **C1:** Δ AUC frame ≥ +2,0 điểm và cận dưới CI95 > 0 trên ≥ 6/8 tập, **và** không tập nào có Δ (ước lượng điểm) < 0.
- **C2:** DFF_test Δ ≥ −2,0 (**đã biết −1,32, đạt**).
- **C3:** FFPP_test Δ ≥ −2,0 (**đã biết −1,64, đạt**). Nguồn C2/C3: `v5_step1/verdict.json`.
- **C4:** ΔFNR tại t_dev ≤ +1,0 điểm trên **mỗi** tập (ước lượng điểm).

### Đa so sánh, chỉ báo

- H1 và H2 báo riêng. Không gộp, không chọn hệ theo kết quả.
- Chỉ báo, không thuộc tiêu chí: B, a, FPR, AUC video, tỉ lệ NO_FACE, phân bố nhánh Router.

## 6. Đầu ra

- `eval_runs/v5_df40/`: `sample.csv`, `leak_check.json`, `crops.csv`, `scores.csv`, `results_{P0,OR,a}.csv`, `systems.csv`, `verdict.json`, `tables.md`, `SHA256_*.txt`, `command.txt`.
- **Script** (commit trước khi chạy): `tools/v5/df40_sample.py`, `tools/v5/df40_leak.py`, `tools/v5/df40_score_experts.py`, `tools/v5/df40_analysis.py`.

## 7. Giới hạn biết trước

1. DF40 là ảnh đã cắt kiểu DeepfakeBench; ảnh người dùng thật (nén mạng xã hội) khác ⇒ cần bộ ảnh người Việt (PREREG riêng).
2. Ảnh thật của các phương pháp GAN/editing có thể cùng nguồn phân bố (CelebA/FFHQ); kiểm rò rỉ chỉ bắt được trùng tệp.
3. MidJourney chỉ có 635 ảnh giả ⇒ CI rộng hơn.
4. heygen và deepfacelab chỉ ~50 video mỗi lớp ⇒ bootstrap theo video, CI rộng.
5. Ngưỡng chung cho DEV gộp FFPP + DFF (T2: L4 hỏng ở FPR thấp trên DFF).
6. README DF40 không đọc lại được ngày 09/12 (404); nguồn deepfacelab dựa trên bản ghi 08/11 cộng kiểm cấu trúc và kiểm ảnh (§1.2).
