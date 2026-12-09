# BẢN NHÁP — Quy trình thu bộ ảnh kiểm thử người Việt (VN_TESTSET)

Trạng thái: **NHÁP**, chưa thu dữ liệu, chưa có PREREG. Tài liệu này chỉ mô tả quy trình; không chứa và không trỏ tới dữ liệu thật.

## 1. Mục tiêu

- Đo hệ (P0 đang deploy; L4, M4, a nếu đạt DF40) trên ảnh mặt người Việt, ở điều kiện gần người dùng thật: ảnh chụp điện thoại, gửi qua Zalo/Messenger.
- Trả lời 3 câu:
  1. Tỉ lệ giả lọt thành "Thật" (FNR).
  2. Tỉ lệ thật bị báo "Giả" (FPR).
  3. Mức suy giảm khi ảnh đi qua mạng xã hội (CLAUDE.md §6.3).
- Bộ này chỉ dùng để đánh giá. **Không** dùng để train, chọn ngưỡng hay chọn hệ.

## 2. Người tham gia và đồng ý

- Chỉ người trưởng thành (≥ 18 tuổi), tự nguyện.
- **Phiếu đồng ý bằng văn bản** (giấy hoặc form điện tử có chữ ký), gồm:
  - mục đích: kiểm thử hệ phát hiện ảnh giả mạo khuôn mặt, nghiên cứu, phi thương mại;
  - dữ liệu thu: ảnh mặt gốc; ảnh giả tạo từ ảnh đó; bản đã gửi qua Zalo/Messenger;
  - nơi lưu: máy chủ lab, ngoài repo, chỉ nhóm dự án truy cập;
  - thời hạn lưu (đề xuất 24 tháng) và quyền rút lại: xóa mọi bản trong 7 ngày kể từ khi yêu cầu;
  - không công bố ảnh nhận diện được. Báo cáo chỉ có số liệu tổng hợp, trừ khi người tham gia đồng ý riêng cho từng ảnh minh họa;
  - đồng ý riêng (ô đánh dấu tách biệt) cho việc tạo ảnh giả từ mặt của họ.
- Không thu ảnh người nổi tiếng, ảnh lấy từ mạng hay ảnh người khác. Ảnh mạo danh thật (như `test_imgs`) chỉ được dùng để báo cáo, theo luật hiện hành.
- Nếu lab/trường có hội đồng đạo đức (IRB), xin duyệt trước khi thu.

## 3. Lưu trữ

- Thư mục ngoài repo, ví dụ `~/hoangan/datasets/VN_TESTSET/`, quyền 700, không đồng bộ lên cloud công khai. **Không commit ảnh vào git.**
- Mã hóa danh tính:
  - mỗi người một mã `P###`;
  - bảng nối mã ↔ họ tên và phiếu đồng ý lưu tách riêng (thư mục khác, quyền 600; chỉ chủ dự án giữ).
- Tên tệp không chứa tên người: `P###_<loại>_<nguồn>_<stt>.<ext>`.
- `manifest.csv`: mã người, nhãn, công cụ tạo, kênh truyền, SHA-256, ngày. Lưu cùng dữ liệu, không vào repo.
- Repo chỉ chứa script và mô tả; kết quả tổng hợp vào `eval_runs/`.

## 4. Ảnh thật

- Mỗi người 5–10 ảnh chụp bằng điện thoại, khác ngày hoặc khác ánh sáng. Thêm, nếu có: 1–2 ảnh selfie, 1 ảnh chân dung có nền.
- Giữ bản gốc (EXIF có thể xóa; ghi lại đã xóa hay chưa).

## 5. Ảnh giả (từ ảnh thật của chính người tham gia)

Chia theo nhóm kỹ thuật, mỗi nhóm ≥ 2 công cụ khác nhau. Ghi tên công cụ, phiên bản và tham số chính.

| Nhóm | Ví dụ công cụ (chọn công cụ có giấy phép phù hợp) | Ghi chú |
|---|---|---|
| Hoán đổi mặt (face swap) | DeepFaceLab, FaceFusion / InsightFace inswapper, Roop | Hoán đổi giữa 2 người tham gia đã đồng ý |
| Tái hiện / chỉnh biểu cảm | LivePortrait, công cụ avatar nói | Lấy 1 frame từ video kết quả |
| Sửa thuộc tính | StyleGAN/e4e editing, InstructPix2Pix, chỉnh trong app làm đẹp | Tách riêng "làm đẹp" khỏi "giả mạo" |
| Inpainting / diffusion | Stable Diffusion inpainting (vùng mặt), các app AI đổi mặt | |
| Tổng hợp toàn mặt | Ảnh do AI tạo "người Việt" (Midjourney, SDXL…) | Không gắn với người tham gia; ghi prompt |

- **Ứng viên vùng xám** ("làm đẹp" bằng app filter): ghi nhãn riêng; không tính vào FNR/FPR chính.
- Không dùng FaceShifter (luật dự án).

## 6. Truyền qua mạng xã hội

- Mỗi ảnh (thật và giả) có 3 phiên bản:
  1. **gốc**;
  2. **Zalo**: gửi ảnh, KHÔNG chọn "gửi ảnh gốc / HD", tải về từ máy nhận;
  3. **Messenger**: như trên.
- Ghi lại thiết bị gửi/nhận, phiên bản app, ngày, kích thước và chất lượng JPEG (đọc từ tệp).
- Chụp lại màn hình (screenshot) là phiên bản phụ tùy chọn, ghi riêng.

## 7. Tiền xử lý

- Cắt mặt bằng **đúng hàm web**: `FaceCropper.crop_face_file_with_detector`, `FACE_CROP_BACKEND=dlib` (dlib → YuNet → Haar), giống `tools/v5/df40_score_experts.py`.
- Báo tỉ lệ `NO_FACE_DETECTED` theo nhóm và kênh. Không cắt tay thay.
- Chấm qua API thật (`tools/eval/api_table.py`) hoặc qua script dùng đúng code web; ghi commit web.

## 8. Cỡ mẫu tối thiểu

- Đơn vị bootstrap là **người** (các ảnh của cùng người tương quan với nhau).
- Mục tiêu FNR/FPR với nửa độ rộng CI95 ≈ ±5 điểm ở mức tỉ lệ ~20%:
  - cần ~250 ảnh độc lập mỗi lớp;
  - ảnh cùng người tương quan ⇒ hệ số thiết kế ~1,5–2 ⇒ **≥ 400 ảnh thật và ≥ 400 ảnh giả** ở mỗi kênh (gốc/Zalo/Messenger);
  - **≥ 40 người** (tối thiểu 30), mỗi người 8–10 ảnh thật.
- Mỗi nhóm kỹ thuật ở §5 ≥ 80 ảnh giả, để báo được theo nhóm (CI rộng hơn, ghi rõ).
- Cân bằng giới và nhóm tuổi nếu được; ghi phân bố.

## 9. Phân tích (để vào PREREG riêng trước khi chấm)

- Ngưỡng: **chỉ** t_dev / G3 đã chốt từ DEV hiện có. Không chọn lại trên bộ này.
- Chỉ số:
  - FNR, FPR, 3 nhãn (giả→Thật / thật→Giả / Không chắc) theo kênh;
  - AUC (tham khảo);
  - Δ giữa kênh gốc và Zalo/Messenger, ghép cặp theo ảnh.
- Bootstrap theo người, 1.000 lần, seed cố định.
- Báo kèm: tỉ lệ NO_FACE và phân bố nhánh Router theo kênh.

## 10. Việc cần chủ dự án quyết trước khi thu

1. Có cần duyệt của hội đồng đạo đức không; mẫu phiếu đồng ý cuối cùng.
2. Danh sách công cụ tạo ảnh giả, phù hợp giấy phép và luật.
3. Ai giữ bảng nối danh tính; thời hạn lưu.
4. Có thêm video (tổng hợp video hiện đang BLOCKED) hay chỉ ảnh.
