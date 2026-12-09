# KẾ HOẠCH V5: BASELINE X²-DFD GỐC TRÊN CÙNG DỮ LIỆU V3 (A30)

Luật đánh giá: `docs/PREREG_V5_A30.md` (09/12).

Viết 08/12/2026. Chỉ là kế hoạch: không train, không dùng GPU. Mọi con số thời gian/bộ nhớ lấy từ lần chạy V3/V4 đã ghi (nguồn ghi kèm).

## 1. Vì sao cần

- **So sánh hiện tại chưa công bằng:**
  - (a) X²-DFD gốc dùng LoRA của tác giả, train trên dữ liệu của tác giả (FF++), 2 expert cố định (blending + diffusion).
  - V3 dùng LoRA train trên 30k mẫu SFT V3 (4 miền: FF++, GANGen, StyleGAN_FFHQ, DeepFakeFace), 1 expert do Router chọn.
  - ⇒ Chênh lệch V3 − a lẫn lộn hai yếu tố: **dữ liệu train** và **cách đưa điểm expert (Router)**.
- **Baseline "a-same-data" (gọi A30):** giữ nguyên dữ liệu SFT V3 (cùng ảnh, cùng câu trả lời) và recipe LoRA; chỉ thay câu hỏi bằng định dạng 2 expert cố định của tác giả.
  - ⇒ V3 − A30 ≈ tác dụng của Router.
  - ⇒ A30 − a ≈ tác dụng của dữ liệu.

## 2. Dữ liệu vào (đã có, chỉ đọc)

| Thành phần | Đường dẫn | Ghi chú |
|---|---|---|
| SFT V3 30k | `~/hoangan/outputs/ROUTER4_V3_20261030/05_sft/router4_x2dfd_V3_SFT.json` (30.000 mẫu; sha trong `05_sft/SHA256`) | Thật/giả mỗi miền: DFF 3.000/3.000, FFPP/GANGen/StyleGAN_FFHQ 4.000/4.000 |
| Điểm expert raw của ảnh train | `~/hoangan/outputs/ROUTER4_V3_20261030/02_teacher/train_teacher_V3.csv`, cột `score_blending`, `score_diffusion` | Raw = đầu ra provider, như tác giả |
| Recipe LoRA | `~/hoangan/outputs/ROUTER4_V3_20261030/06_lora/train_LORA_V3.sh` | Đầu file ghi khớp `train/configs/config.yaml` của tác giả: r16/α32, lr 2e-4, mm_projector_lr 2e-5, 1 epoch, bs 2, grad-acc 1, warmup 0,03, cosine, v1, CLIP-336, pad, max_len 2048. Khác: gradient checkpointing, save_steps 500 |
| Định dạng câu hỏi tác giả | `projects/X2DFD/train/pipeline.py::_format_multi_scores`, `_format_score` (`.3f`, thiếu ⇒ `N/A`) | Experts trong `train/configs/config.yaml`: blending, diffusion_detector |

## 3. Dựng SFT A30 (CPU, < 10 phút)

- Với mỗi mẫu V3, giữ nguyên `image` và lượt `gpt`. Lượt human thành:
  ```
  <image>\nIs this image real or fake? And the blending score is {raw_b:.3f}, and the diffusion score is {raw_d:.3f}.
  ```
  - Thứ tự và alias theo `config.yaml` của tác giả (blending trước, diffusion sau). **Điểm raw**, không qua calibrator, như tác giả.
- **Câu hỗ trợ của V3 — ĐÃ CHỐT: BỎ** (chủ dự án 08/12). 12.971/30.000 câu trả lời V3 có câu "Additionally, the selected {alias} expert provides strong weak-feature evidence …". Câu này nói về expert Router chọn, không có trong cách tác giả dựng câu trả lời (`compose_labeled_response` = "This image is real/fake." + lời giải thích).
  - A30 **bỏ câu này**; phần còn lại giữ nguyên từng ký tự. Kiểm thêm: sau khi bỏ, không còn chuỗi "Additionally, the selected" trong A30; số mẫu bị bỏ câu = 12.971.
  - A30 khác V3 thêm một chỗ (câu hỗ trợ) ⇒ ghi rõ là giới hạn.
- **Kiểm (bắt buộc, ghi sha256 + lệnh):**
  1. 30.000 mẫu, đúng 1 `<image>`.
  2. Câu hỏi khớp regex định dạng tác giả.
  3. Nhãn câu đầu khớp V3 100%.
  4. Ảnh và thứ tự trùng V3.
  5. Không ảnh nào thuộc DEV/test (`r6_leak_check.py`).
  6. Điểm raw lấy đúng hàng `image_path` (không NaN; nếu NaN thì `N/A` như tác giả, và đếm số).

## 4. Train (CHƯA CHẠY; cần duyệt)

- Lệnh: `train_LORA_V3.sh OUT_DIR` với `SFT=` trỏ tới SFT A30, cùng seed và mọi tham số. Smoke 20–50 bước trước (như V4: loss giảm, 576 token ảnh, checkpoint lưu được).
- Đầu ra: thư mục mới `~/hoangan/outputs/ROUTER4_V5_A30_<ngày>/`.
- **Ước tính** (từ V3 và V4, cùng recipe, cùng 30k mẫu):

| Mục | Ước tính | Nguồn |
|---|---|---|
| Số bước | 15.000 (30.000 / bs 2) | `06_lora/train_full30k.log` |
| Thời gian | ~8,6 giờ (V3: 8 giờ 35 phút, 1,99–2,06 s/bước) | `train_full30k.log` dòng `train_runtime 30899.9` |
| VRAM | 22,1 GB đo lúc train V4, 27,6 GB ghi cho V3 | `ROUTER4_V4_20261108/V4_NIGHT_REPORT.md` |
| Ổ đĩa | ~1,7 GB thư mục LoRA (gồm 2 checkpoint) | `du` thư mục V3 |
| Ổ trống hiện tại | 123 GB | `df` 08/12 |

- **Ràng buộc:**
  - Cần ~22–28 GB VRAM > ~12,7 GB còn trống khi web chạy (sau khi triển khai worker thường trực 08/12: GPU dùng 33.094/46.068 MiB), và > giới hạn "job ≤ 16 GB" ⇒ **phải dừng web ~8,6 giờ** (như V4 ngày 09/11) hoặc chờ GPU trống. **[CẦN QUYẾT]**
  - Resume: HF tự resume từ `checkpoint-*` (save_steps 500).

## 5. Đánh giá (CHƯA CHẠY; cần PREREG riêng trước khi chấm)

- **Prompt lúc chấm (chốt ở `docs/PREREG_V5_A30.md`, 09/12):** đúng câu hỏi hệ a đã dùng (runner tác giả dựng, 2 điểm raw blending + diffusion), có sẵn trong `r6_full/a_questions.csv` ∪ `e2/a_questions.csv` ⇒ không cần chạy lại expert; A30 và a nhận cùng câu hỏi. (Bản nháp 08/12 định lấy điểm từ `frames_e2.csv`: khớp `.3f` với câu hỏi tác giả ở 87% (blending) và 99,97% (diffusion) trên 3.000 frame.)
- **Tập:** CDF, DFDC, DFDCP_val, FFPP_test, DFF_test, cộng DEV (FFPP_dev, DFF_val) để lấy t_dev.
  - Khoảng 217 nghìn frame; ~6,7 ảnh/s (E2) ⇒ **~9 giờ**.
  - Có thể bớt DFDC (132 nghìn frame) bằng mẫu theo video ⇒ **[CẦN QUYẾT]**.
- **So sánh:** A30 vs a (dữ liệu), V3-P0 vs A30 (Router), L4/M4 vs A30 (tham khảo). Giao thức bootstrap như PREREG_V5_STEP1.
- Teacher-forced read-out như E2. Verify ngẫu nhiên 300 frame với `single_image_infer` như E2.

## 6. Rủi ro

1. **Không hoàn toàn "đúng tác giả":** tác giả train trên dữ liệu và chú thích của họ; ta chỉ giữ recipe và định dạng câu hỏi. Lời giải thích của SFT V3 do pipeline V3 sinh, không phải của tác giả.
2. **Điểm raw và calibrated:** tác giả dùng raw. Thang raw của blending/diffusion trên GANGen/StyleGAN/DFF có thể lệch xa phân bố tác giả thấy ⇒ LoRA phải tự học thang này. Đây chính là cách tác giả làm, nên giữ nguyên.
3. **Expert diffusion trên ảnh không phải diffusion:** vẫn đưa vào (2 expert cố định), đúng ý baseline.
4. **Web tắt ~8,6 giờ train** (+ ~9 giờ đánh giá nếu không có GPU trống).
5. **Các tập test đã thấy:** so sánh A30 với V3/a trên các tập này vẫn chỉ mang tính chẩn đoán. Xác nhận cuối cùng chạy trên tập chưa đụng (`docs/PREREG_V5_CONFIRM_DRAFT.md`).
6. **V4 (đã train 09–10/11, blending + expert Router)** là thiết kế gần nhất. Nên đọc lại `V4_NIGHT_REPORT.md` trước khi chạy A30 để tránh làm trùng.
