# PREREG xác nhận trên Deepfake-Eval-2024 (ảnh) — BẢN NHÁP, CHƯA CHỐT

Viết 12/12/2026, **trước khi có dữ liệu**: máy chủ chưa có token Hugging Face (Q3).
- Khi tải xong, tôi chỉ điền §2 (số ảnh, cấu trúc nhãn) và đổi tên thành `PREREG_V6_DFEVAL2024.md`, commit **trước khi chấm**.
- Luật ở §4–§5 và ngưỡng ở §3 **không đổi** khi điền.
- **Chưa chấm.** Chấm cần chủ dự án duyệt (yêu cầu 12/12).

## 0. Điều kiện sử dụng dữ liệu (chủ dự án, 12/12)
- Quyền truy cập trên Hugging Face đang **chờ duyệt**.
- Deepfake-Eval-2024 **CHỈ dùng để đánh giá, CẤM train**, kể cả hiệu chuẩn, chọn ngưỡng, chọn checkpoint hay chưng cất (addon C3).
- Không đưa ảnh của tập này vào bất kỳ tập train/DEV nào.

## 1. Mục đích
Xác nhận trên một tập **chưa dùng lần nào** (ảnh ngoài đời, nhiều nguồn) các kết luận định hướng từ tập chuẩn đã xem:
- (a) V6L2 hơn P0 về AUC;
- (b) báo nhầm ảnh thật tại ngưỡng FPR_DEV 5%.

## 2. Dữ liệu (điền sau khi tải; không xem điểm của bất kỳ hệ nào trước khi commit)
- Nguồn: Deepfake-Eval-2024 trên Hugging Face, **chỉ phần ảnh**. Tải vào `~/hoangan/datasets/DFEval2024/` kèm SHA-256 + lệnh.
- Nhãn: real/fake theo nhãn của tập. Cột nguồn/loại giả mạo nếu có (chỉ để báo cáo).
- Lọc trước khi chấm, chỉ dựa trên tệp/metadata, không dựa trên điểm:
  - ảnh hỏng hoặc không đọc được ⇒ loại, ghi số;
  - trùng tuyệt đối (SHA-256) ⇒ giữ một;
  - **không thấy mặt** theo đúng pipeline web (dlib DeepfakeBench → YuNet → Haar) ⇒ loại khỏi AUC, ghi số và tỉ lệ theo lớp.
- Ảnh nhiều mặt: dùng mặt web chọn (mặt lớn nhất).
- Điền: số ảnh thật / giả trước và sau lọc: `[ĐIỀN]`.

## 3. Hệ và ngưỡng (cố định từ DEV, `eval_runs/v6/fpr_op/result.json`, mức frame)

| Hệ | Mô tả | t Youden | t FPR_DEV 5% |
|---|---|---|---|
| V6L2 | LoRA V6L2 (`outputs/ROUTER4_V6L2_20261211`, sha256 `d8139830…2dc3`) | 0,68594944 | 0,92192179 |
| P0 | V3 đang chạy trên web | 0,4610168 | 0,8976953 |
| a | X²-DFD gốc | 0,90598983 | 0,97903574 |
| M4 | (blending + Router)/2, điểm expert hiệu chuẩn | 0,63215763 | 0,68470884 |
| B | blending hiệu chuẩn đứng riêng | 0,66099448 | 0,68470884 |

Chấm đúng như các lần trước:
- `r6_batched.py` (read-out teacher-forced) cho V6L2/P0/a;
- ExpertClient + calibrator V3 cho M4/B;
- cắt mặt dlib DeepfakeBench.

## 4. Luật (đơn vị: ảnh; bootstrap 1.000 lần theo ảnh, seed 20261001)
- **Chính (H1):** Δ AUC (V6L2 − P0). **Xác nhận** khi cận dưới CI95 > 0. CI chứa 0 ⇒ "không xác nhận"; cận trên < 0 ⇒ "ngược lại".
- **Phụ (báo cáo, không có luật thắng/thua):**
  - Δ AUC (V6L2 − a), (P0 − a), (M4 − P0), (B − P0);
  - AUC từng hệ;
  - theo nguồn/loại nếu có ≥ 50 ảnh mỗi lớp.
- **Ngưỡng (H2):** FPR ảnh thật và FNR ảnh giả của mỗi hệ tại t FPR_DEV 5% và tại t Youden, kèm CI95.
  - **Đạt mục tiêu vận hành** khi cận trên CI95 của FPR ≤ 10%. Báo cho từng hệ, không chọn hệ theo kết quả.
- 3 nhãn (t_low = FNR_DEV 5%, t_high = FPR_DEV 5%, cùng nguồn): tỉ lệ thật→Giả, giả→Thật, Không chắc (chỉ báo cáo).
- Không chỉnh ngưỡng, hiệu chuẩn hay mô hình theo tập này. Mọi phân tích khác ghi "thăm dò (post-hoc)".

## 5. Dừng và triển khai
- Chạy GPU theo luật cứng: kiểm nvidia-smi; dừng web khi cần, ghi giờ, chạy lại + kiểm.
- Kết quả **không tự động** đổi web. Đưa V6L2 / ngưỡng mới lên web cần quyết định của chủ dự án (Q7/Q8).

## 6. Đầu ra
- `eval_runs/v6/dfeval2024/` gồm `manifest.csv`, `results_*.csv`, `metrics.csv`, `verdict.json`, `tables.md`, `SHA256.txt`.
- Script phân tích viết và chạy thử trên dữ liệu giả **trước khi** chấm thật.
