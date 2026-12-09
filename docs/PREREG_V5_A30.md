# PREREG V5 – A30: X²-DFD 2 expert cố định, train trên CÙNG dữ liệu SFT V3

Viết 09/12/2026. Commit **trước khi train và trước khi chấm**. Sau commit không đổi luật; mọi phân tích khác ghi "thăm dò (post-hoc)".
- Kế hoạch chi tiết: `docs/PLAN_V5_SAME_DATA_BASELINE.md` (cùng commit).
- Câu hỗ trợ "Additionally, the selected …" đã chốt BỎ (chủ dự án, 08/12).
- Các tập test dưới đây **đã xem** ⇒ kết quả mang tính chẩn đoán (tách tác dụng Router và tác dụng dữ liệu), không phải xác nhận.

## 1. Hệ

| Hệ | LoRA | Câu hỏi | Read-out |
|---|---|---|---|
| **A30** | Mới. SFT A30 (`tools/v5/a30_build_sft.py`, sha256 `42e4d5ec…bb6f`), recipe `train_LORA_V3.sh` không đổi | 2 expert cố định, định dạng tác giả. **Lúc chấm: đúng câu hỏi hệ a đã dùng** (`r6_full/a_questions.csv` ∪ `e2/a_questions.csv`, do runner tác giả dựng) | Như V3: prompt train (conv v1), teacher-forced `"This image is"` (`r6_batched.py --system V3 --questions`) |
| P0 | V3 đang deploy | 1 expert Router chọn, calibrated | Như trên (điểm có sẵn, E2) |
| a | Tác giả `[ble-diff]` | Như A30 | Code tác giả (điểm có sẵn, E2/R6) |

- ⇒ A30 so với a: chỉ khác LoRA (dữ liệu, cùng recipe; cách đọc điểm của mỗi bên là cách gốc của nó).
- ⇒ P0 so với A30: cùng dữ liệu, cùng recipe, cùng cách đọc; khác câu hỏi (Router + 1 expert calibrated, so với 2 expert raw cố định) và khác câu hỗ trợ.

## 2. Dữ liệu chấm (frame có sẵn, E2/R6)

| Tập | Frame | Vai trò |
|---|---|---|
| FFPP_dev ∪ DFF_val | 22.354 + 3.460 | DEV: t_dev của A30 (Youden, gộp) |
| CDF | 16.420 (518 video) | ngoài miền |
| DFDC | **mẫu 300 video** | ngoài miền |
| DFDCP_val | 17.222 (652 video) | ngoài miền |
| FFPP_test | 22.388 | trong miền |
| DFF_test | 3.331 | trong miền |

- **Mẫu DFDC** (để chấm ≤ 4 giờ ở ~6,8 frame/s):
  - hoán vị danh sách video DFDC đã sắp xếp bằng `numpy.random.default_rng(20261208)`; lấy 300 video đầu, mọi frame của chúng;
  - P0 và a được so trên đúng các frame này (ghép cặp).
- Tổng ~93.600 frame ⇒ ~3,8 giờ.

## 3. Train

- `SFT=<A30> train_LORA_V3.sh ~/hoangan/outputs/ROUTER4_V5_A30_20261209/01_lora`. Cùng seed và mọi tham số V3.
- Smoke 20 bước trước (`--max_steps 20`, thư mục riêng): loss hữu hạn, checkpoint lưu được.
- Chỉ chạy khi GPU không có job của người khác và đủ VRAM. Dừng web (≤ 20 giờ tổng train + chấm, chủ dự án duyệt 09/12).
- Nếu không đủ điều kiện ⇒ ghi lại, để sau.

## 4. Chỉ số, thống kê

- AUC frame (chính); AUC video; FNR/FPR tại t_dev của từng hệ (A30: t_dev mới trên DEV; P0 0,4610168; a 0,90598983).
- Bootstrap 1.000 lần theo video, seed 20261001 (`tools/v5/step1_analysis.py::analyse`). Δ ghép cặp.

## 5. Cách đọc (cố định trước)

Với 3 tập ngoài miền (CDF, DFDC mẫu, DFDCP_val):
- **Tác dụng Router** = AUC(P0) − AUC(A30):
  - "Router GIÚP" nếu Δ ≥ +2,0 điểm và cận dưới CI95 > 0 trên ≥ 2/3 tập;
  - "Router HẠI" nếu Δ ≤ −2,0 điểm và cận trên CI95 < 0 trên ≥ 2/3 tập;
  - còn lại: "không kết luận".
- **Tác dụng dữ liệu** = AUC(A30) − AUC(a), cùng luật ("dữ liệu V3 GIÚP / HẠI / không kết luận").
- Trong miền (FFPP_test, DFF_test): báo cùng các Δ trên, không có luật.

## 6. Kiểm

- Verify 64 frame đầu (đọc theo lô so với từng ảnh), như E2.
- Lỗi ảnh hoặc lạc khuôn: đếm và báo.
- Không dùng điểm A30 để chọn bất cứ thứ gì cho web. A30 không triển khai.

## 7. Đầu ra

- `~/hoangan/outputs/ROUTER4_V5_A30_20261209/`: `00_sft`, `01_lora`, `command.txt`.
- `eval_runs/v5_a30/`: `frames.csv`, `results_A30.csv`, `verdict.json`, `tables.md`, SHA-256.
- Script (commit trước khi chạy): `tools/v5/a30_build_sft.py`, `tools/v5/a30_frames.py`, `tools/v5/a30_analysis.py`.
