# V6 — DEV đa dạng từ tập TRAIN DF40 (chốt trước khi tải, 09/12/2026)

Mục đích:
- Có một DEV đa dạng hơn FFPP_dev ∪ DFF_val, để chọn expert mới (3b) và mọi lựa chọn của V6 (3d).
- Đồng thời có phần train cho V6.
- **Không dùng 9 tập DF40 "unknown"** (CollabDiff, deepfacelab, e4e, heygen, MidJourney, stargan, starganv2, styleclip, whichfaceisreal) để chọn bất cứ thứ gì.

## 1. Nguồn

- Thư mục Drive TRAIN DF40 `1U8meBbqVvmUkc5GD0jxct6xe6Gwk9wKD`: 31 zip, chỉ miền FF++. Liệt kê ngày 09/12: `eval_runs/v6/df40_train/drive_listing.json`; dung lượng: `train_sizes.json`.
- Không có zip nào thuộc 9 tập unknown.
- Ảnh thật: `real FF++` của DF40 (Drive file `1dHJdS0NZ6wpewbGA5B0PdIBS9gz28pdb`, 2,8 GB), cắt cùng kiểu với ảnh giả DF40.
- Giấy phép: CC BY-NC 4.0 (như phần test đã dùng).

## 2. Chọn zip (giới hạn ≤ 25 GB; luật chỉ theo nhóm và dung lượng, KHÔNG theo kết quả)

| Nhóm (README DF40) | Luật | Chọn | GB |
|---|---|---|---|
| Tạo nguyên mặt (ưu tiên) | Mọi zip, trừ hai zip lớn pixart (13 GB) và sd2.1 (5,8 GB) | DiT, SiT, StyleGAN2, StyleGAN3, StyleGANXL, VQGAN, ddim, RDDM | 13,9 |
| Đổi mặt | 3 zip nhỏ nhất, trừ `faceswap` (FF++ đã có FaceSwap) | uniface, mobileswap, fsgan | 4,6 |
| Đổi biểu cảm | 2 zip nhỏ nhất (hòa thì theo tên) | hyperreenact, fomm | 2,8 |
| Ảnh thật | real FF++ của DF40 | — | 2,8 |
| **Tổng** | | 13 tệp | **24,1** |

- **Nhóm "chỉnh sửa" (face editing) KHÔNG có trong DF40 train.** Cả 5 phương pháp chỉnh sửa (CollabDiff, e4e, StarGAN, StarGANv2, StyleCLIP) chỉ nằm trong unknown.
  - ⇒ DEV đa dạng chỉ có 3/4 nhóm. Muốn có nhóm chỉnh sửa thì cần nguồn khác ⇒ chủ dự án quyết.

## 3. Chia train/dev (trước khi chấm bất kỳ ảnh nào)

- Đơn vị: **video gốc FF++** (ID 3 chữ số trong tên thư mục; với cặp `XXX_YYY` thì dùng cả hai ID). Mọi ảnh giả và thật có chung một ID thuộc cùng một phía.
- **Loại trước** mọi ảnh có ID thuộc FFPP_dev hoặc FFPP_test của dự án: hai tập này dùng để đánh giá, nên tránh trùng người.
- Phần còn lại: hoán vị các ID bằng `numpy.random.default_rng(20261210)`; **30% ID ⇒ DEV**, 70% ⇒ TRAIN V6.
- Mỗi (phương pháp, phía) lấy tối đa 8 frame/video cách đều (`linspace`) để giới hạn kích thước. Ảnh thật lấy cùng luật.
- Ảnh đi qua **hàm cắt mặt của web** (như PREREG DF40). `NO_FACE` ⇒ loại, ghi số.
- Kiểm rò rỉ SHA-256 với mọi ảnh train/fit/test đã dùng (`tools/v5/df40_leak.py` dùng lại nguồn).

## 4. Dùng như thế nào

- **3b (expert mới):** AUC đứng riêng trên DEV đa dạng theo nhóm, so với 4 expert hiện có.
  - Đưa vào chỉ khi ở nhóm **tạo nguyên mặt** AUC(expert mới) > max AUC(4 expert hiện có) **và** cận dưới CI95 của hiệu > 0 (bootstrap theo ID, 1.000 lần, seed 20261001).
- **3d:** mọi lựa chọn (siêu tham số, ngưỡng, có/không expert mới) chỉ trên DEV đa dạng ∪ DEV hiện tại. PREREG riêng trước mỗi lần train.
