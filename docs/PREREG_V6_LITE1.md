# PREREG V6-lite lần 1 (A2): LoRA trên SFT của tác giả X²-DFD, câu hỏi định dạng V3 (Router 4 expert)

Viết 11/12/2026. Commit **trước khi dựng SFT, trước khi train và trước khi chấm**. Sau commit không đổi luật; mọi phân tích khác ghi "thăm dò (post-hoc)".
- Các tập chuẩn dưới đây **đã xem** (E2, A30) ⇒ kết quả là chẩn đoán có kiểm soát, không phải xác nhận.
- DF40 unknown (8 tập) dùng **lần thứ hai** (lần đầu 09/12, P0 và a). Chỉ báo cáo, không có luật.

## 1. Câu hỏi

A30 cho thấy dữ liệu/câu trả lời SFT V3 làm hại ngoài miền (A30 − a: −16,9 CDF, −9,9 DFDC, −14,9 DFDCP), còn Router giúp (P0 − A30: +4,7 CDF, +8,0 DFDCP).
⇒ Giữ Router V3 + bộ hiệu chuẩn V3, nhưng thay dữ liệu SFT V3 bằng dữ liệu SFT của tác giả. Có vượt a ngoài miền mà không mất nhiều trong miền không?

## 2. Hệ

| Hệ | LoRA | Câu hỏi lúc chấm | Read-out |
|---|---|---|---|
| **V6L1** | Mới: SFT V6L1 (`tools/v6/v6l1_build_sft.py`), recipe `train_LORA_V3.sh` không đổi | **Đúng câu hỏi P0**: Router V3 top-1 + điểm hiệu chuẩn V3 (`V3_expert`, `V3_cal` trong `eval_runs/v6/v6l1/frames.csv`) | Như P0: prompt train (conv v1), teacher-forced `"This image is"` (`r6_batched.py --system V3`) |
| P0 | V3 đang deploy | như trên | điểm có sẵn (E2/R6; DF40: `v5_df40/results_P0.csv`) |
| a | tác giả `[ble-diff]` | câu hỏi tác giả | điểm có sẵn (E2/R6; DF40: `v5_df40/results_a.csv`) |
| A30 | SFT V3 + câu hỏi 2 expert | — | điểm có sẵn (`v5_a30/results_A30.csv`), chỉ báo cáo |

⇒ V6L1 so với P0: cùng Router, bộ hiệu chuẩn, câu hỏi, recipe, read-out. **Chỉ khác dữ liệu SFT** (ảnh + câu trả lời).

### SFT V6L1
- **Ảnh:** SFT của tác giả (`projects/X2DFD/datasets/annotations/five`), phần FF++ c23 (Deepfakes, Face2Face, FaceSwap, NeuralTextures, Real):
  - 28.760 mẫu, 8 frame/video, 720 video. Đó đúng là 720 ID tập train FF++ của Router: trùng 0 với FFPP_dev/FFPP_test, script assert lại.
  - Dựng lại từ video FF++ c23 bằng `tools/v6/author_sft_frames.py`, env FFPPCrop, cùng hàm cắt mặt đã tạo `FFPP_X2DFD32_CROPPED` (9 frame kiểm: trùng từng pixel).
  - Frame cắt mặt thất bại thì bỏ (đếm, báo).
  - **DiffFace (1.576 mẫu) bỏ:** ảnh bộ DiFF không có trên máy. Đây là điểm khác tác giả.
- **Câu hỏi:** `<image>\nIs this image real or fake? And the {expert} score is {cal:.3f}.`, giống hệt định dạng SFT V3.
  - expert = Router V3 top-1 (`build_sft_v3.route_batch`).
  - cal = `calibrators_V3.joblib` (bộ cuối). Fold OOF của V3 chia theo ảnh, nên với frame mới bộ cuối không kém "held-out" hơn bộ fold; đây cũng là bộ web dùng.
  - Điểm raw 4 expert lấy bằng đúng script `ffpp_final/run_{x2,frequency,texture}.py` (chỉ đổi thư mục ra), env như `ffpp_final/master.sh`.
- **Câu trả lời:** `"This image is real|fake. "` + lời giải thích gốc của tác giả, nguyên văn. Đây là cách `train/pipeline.py` của tác giả chuẩn hóa.
  - **Không** có câu hỗ trợ "Additionally, the selected …" (chủ dự án bỏ, 08/12).
- Xáo trộn seed 20261211.

## 3. Dữ liệu chấm

- Chuẩn: đúng các frame của A30 (`eval_runs/v6/v6l1/frames.csv`, sha256 `13a3a5c2…2e05`).

  | Tập | Frame | Vai trò |
  |---|---|---|
  | FFPP_dev ∪ DFF_val | 22.354 + 3.460 | DEV: t_dev của V6L1 (Youden gộp) |
  | CDF | 16.420 | ngoài miền |
  | DFDC (mẫu 300 video như A30, seed 20261208) | 8.518 | ngoài miền |
  | DFDCP_val | 17.222 | ngoài miền |
  | FFPP_test | 22.388 | trong miền |
  | DFF_test | 3.331 | trong miền (báo cáo) |

- DF40 unknown: `eval_runs/v6/v6l1/jobs_df40.csv` (= `v5_df40/jobs_P0.csv`, 18.615 frame, 8 tập; sha256 `8f18380a…6c15`).

## 4. Train và chấm

- `SFT=<V6L1> train_LORA_V3.sh ~/hoangan/outputs/ROUTER4_V6L1_20261211/01_lora/router4_x2dfd_V6L1`.
- Smoke 20 bước trước: loss hữu hạn, adapter lưu được. Smoke hỏng thì không train.
- Chấm: `r6_batched.py --system V3 --lora <V6L1> --splits test`, trước hết các tập chuẩn, sau đó DF40.
- Điều kiện: kiểm nvidia-smi; có job GPU của người khác thì chờ (kiểm lại mỗi 20 phút), không chạy.
- Dừng web tối đa **14 giờ** (hạn chót cứng 13 giờ 45 phút).
  - Quá hạn ⇒ dừng stage đang chạy của mình, chạy lại web; phần dở resume sau (HF checkpoint mỗi 500 bước; r6_batched ghi từng dòng).
- Xong ⇒ chạy lại web theo `web_restart_v6.sh` (cấu hình tốt nhất hiện có, `WEB_FLAGS`), kiểm health/tunnel/Render + 1 ảnh mỗi expert.

## 5. Chỉ số và luật (cố định trước)

- AUC frame (chính); AUC video; FNR/FPR tại t_dev của từng hệ (V6L1: Youden trên DEV; P0 0,4610168; a 0,90598983; A30 0,457137).
- Bootstrap 1.000 lần theo video, seed 20261001 (`tools/v5/step1_analysis.py::analyse`), Δ ghép cặp. Script: `tools/v6/v6l1_analysis.py`.
- **V6L1 ĐẠT** khi cả ba điều sau thỏa:
  1. AUC frame (V6L1) ≥ AUC frame (a) trên ≥ 2/3 tập ngoài miền (CDF, DFDC mẫu, DFDCP_val);
  2. cận dưới CI95 của Δ(V6L1 − a) > 0 trên ≥ 1 tập ngoài miền;
  3. FFPP_test: AUC frame (V6L1) ≥ AUC frame (P0) − 2,00 điểm (ước lượng điểm).
- DFF_test, DFF_val, FFPP_dev và 8 tập DF40: báo cáo cùng bảng, không có luật. Số tập "V6L1 ≥ a / ≥ P0" trên DF40 đếm trong code từ bảng theo tên tập.
- **Điều kiện chạy A3** (lần 2 + augmentation JPEG/resize, PREREG riêng): AUC frame (V6L1) ≥ AUC frame (P0) trên ≥ 2/3 tập ngoài miền (ước lượng điểm).
- V6L1 **không triển khai** dù ĐẠT. Thay web là quyết định riêng của chủ dự án, cần xác nhận trên tập chưa dùng (A5).

## 6. Kiểm

- `r6_batched` verify 64 frame đầu (lô so với từng ảnh), như E2/A30. Lỗi ảnh hoặc lạc khuôn: đếm và báo.
- Script dựng SFT assert: không trùng ID FFPP val/test; mọi ảnh tồn tại; đúng 1 `<image>` ở đầu câu hỏi.
- Chạy thử `v6l1_analysis.py` với điểm A30 thay chỗ V6L1 tái tạo đúng bảng A30 (CDF −16,85, DFDC −9,86, DFDCP −14,89). Đây là kiểm code, không phải kết quả.

## 7. Đầu ra

- `~/hoangan/datasets/X2DFD_AUTHOR_SFT_FFPP/` (ảnh, `frames_*.csv`).
- `eval_runs/v6/a2_scores/` (điểm raw 4 expert, script, SHA-256).
- `~/hoangan/outputs/ROUTER4_V6L1_20261211/`: `00_sft` (SFT, `build_report.json`, SHA-256), `01_lora`, `command.txt`.
- `eval_runs/v6/v6l1/`: `frames.csv`, `jobs_df40.csv`, `results_V6L1.csv`, `results_V6L1_df40.csv`, `verdict.json`, `metrics.csv`, `tables.md`.
