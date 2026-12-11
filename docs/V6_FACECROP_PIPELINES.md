# A4b — So sánh pipeline cắt mặt: dữ liệu train V3, ảnh test (E2), web (11/12/2026, thăm dò)

Mục đích: tìm chỗ lệch giữa ảnh lúc train, lúc chấm và lúc web chạy, có thể làm giảm độ chính xác. Chỉ đọc code/dữ liệu. Số đo ảnh hưởng ghi ở §3.

## 1. Bảng so sánh

| Nguồn | Dùng ở | Cách cắt | Cỡ | Định dạng | Bằng chứng |
|---|---|---|---|---|---|
| FF++ c23 (`FFPP_X2DFD32_CROPPED`) | SFT V3 (8.000), Router, bộ hiệu chuẩn, FFPP_dev/test | Code tái hiện DeepfakeBench (`ffpp_final/run.py`): đọc video tuần tự, 32 frame `linspace`; dlib frontal (upsample 1, ảnh RGB), lấy mặt lớn nhất; 81 điểm, dùng 5 điểm; affine tương tự; **×1,3**; 256×256; kiểm mặt lần 2 trên ảnh đã cắt (không thấy thì bỏ) | 256 | PNG | env FFPPCrop (cv2 4.13, dlib 20.0.1) |
| DeepFakeFace (`DeepFakeFace_DFF/crops`) | SFT V3 (6.000), DFF_val/test | `FaceCropper` của web, backend dlib (= extract_aligned_face_dlib của DeepfakeBench, ×1,3, 256). Không thấy mặt thì bỏ (7.091/30.000 = 23,6%) | 256 | PNG | `tools/diffusion/prepare_dff.py` |
| TextureDomain (`TextureDomain_full_codec`) | SFT V3 (8.000), Router | **Không cắt mặt.** Ảnh StyleGAN/FFHQ resize LANCZOS 512×512 rồi JPEG q95 ("codec normalized") | 512 | JPEG | `build_texture_full_codec.py` |
| GANGen-Detection | SFT V3 (8.000), Router | **Không cắt mặt.** Ảnh GAN gốc, nhiều ảnh 128×128 và không phải mặt người (AttGAN, BEGAN, MMDGAN, …) | 128… | PNG | thư mục gốc |
| CDF / DFDC / DFDCP (`CROSSDATA_FINAL_EVAL`) | test E2/A30/R6 | **Frame do DeepfakeBench phát hành sẵn** (zip ngày 07/2024, có `frames/` + `landmarks/`, 32 frame/video). Cùng thuật toán DeepfakeBench (dlib, align, ×1,3, 256) nhưng tạo bằng thư viện/codec của họ. Máy **không có video gốc** ⇒ không so pixel được | 256 | PNG | `CROSSDATA_OFFICIAL_RAW/*.zip` |
| SFT tác giả X²-DFD (A2) | SFT V6L1 | Dựng lại bằng đúng hàm của dòng FF++ ở trên (`tools/v6/author_sft_frames.py`) | 256 | PNG | 9 frame kiểm trùng từng pixel |
| **Web** (ảnh người dùng tải lên) | triển khai | `FaceCropper`: dlib DeepfakeBench (×1,3, 256). Chỉ khi dlib không thấy mặt mới thử **YuNet**, rồi **Haar**. Video: 32 frame `linspace` | 256 | (bộ nhớ) | audit P7: so với crop FF++ cùng frame, SSIM ≥ 0,999999, \|Δpixel\| TB ≤ 0,0002 (40 frame) |

## 2. Chỗ lệch đáng chú ý

1. **Train ↔ web, ảnh mặt FF++/DFF:** khớp (P7). Không phải nguồn lệch.
2. **Test ngoài miền ↔ train:**
   - Cùng thuật toán, khác bản tạo (DeepfakeBench phát hành, không rõ phiên bản cv2/dlib, không rõ codec giải mã video).
   - Không có video gốc nên không đo được trực tiếp. Lệch nhỏ (vài pixel căn chỉnh, khác nội suy) có thể đổi điểm frequency/texture vốn nhạy với tần số cao.
3. **SFT V3 có 16.000/30.000 ảnh không cắt mặt** (TextureDomain 512 JPEG, GANGen 128 không phải mặt).
   - Lúc chấm và lúc web chạy, mọi ảnh đều là mặt đã cắt 256 PNG. ⇒ Một nửa SFT V3 lệch miền so với lúc dùng.
   - Đây là một giải thích hợp lý (chưa kiểm chứng) cho kết quả A30 "dữ liệu V3 HẠI". A2 (V6L1) bỏ hẳn các nguồn này: SFT chỉ còn mặt FF++ cắt đúng chuẩn.
4. **Fallback YuNet/Haar của web** cho ra crop khác dlib (không align 5 điểm). Ảnh rơi vào nhánh này nằm ngoài phân phối train. Hiện web không báo cho người dùng biết crop đi đường nào.
   - Đề xuất (chưa làm, cần duyệt vì đổi hành vi web): ghi `face_crop_backend` vào phản hồi và hạ "reliability" khi không phải dlib.

## 3. Ước lượng ảnh hưởng trên DEV (thăm dò, post-hoc)

- Thử nghiệm đề xuất (CPU, chọn chỉ trên DEV):
  - cắt lại frame FFPP_dev từ video với biến thể margin ×1,25 / ×1,35 và không kiểm mặt lần 2;
  - chấm 4 expert trên CPU;
  - đo |Δ điểm hiệu chuẩn| và ΔAUC so với crop chuẩn ×1,3.
- Nếu ΔAUC nhỏ (< 0,5 điểm) ⇒ lệch kiểu "khác bản tạo" ở mục 2.2 khó giải thích khoảng cách ngoài miền; nguyên nhân chính nằm ở mục 2.3 và Router.
- **Kết quả (11/12, `eval_runs/v6/a4b_crop/tables.md`).** 1.400 frame FFPP_dev (700 video, 2 frame/video). Bản ×1,30 cắt lại trùng crop gốc từng pixel; chấm CPU.

  | Điểm | ×1,25 | ×1,30 | ×1,35 |
  |---|---|---|---|
  | AUC blending raw | 86,90 (−0,05 [−0,83, +0,74]) | 86,95 | 87,29 (+0,34 [−0,40, +1,09]) |
  | AUC M2 | 92,11 (+0,72 [−0,18, +1,59]) | 91,39 | 91,48 (+0,08 [−0,76, +0,91]) |
  | p95 \|Δ cal M2\| so với ×1,30 | 0,120 | 0 | 0,119 |

  - AUC không nhạy với margin ±0,05: |Δ| < 1 điểm, CI chứa 0. ⇒ Lệch nhỏ về căn chỉnh/margin khó giải thích khoảng cách ngoài miền 10–17 điểm; nguyên nhân chính nhiều khả năng là mục 2.3 (dữ liệu SFT) và Router.
  - Nhưng từng ảnh thì nhạy: 5% ảnh đổi điểm hiệu chuẩn ≥ 0,12. Ảnh gần ngưỡng có thể đổi kết luận khi crop lệch nhẹ. Đây là lý do nên báo "độ tin cậy thấp" khi crop không đi đường dlib.
