# V6 3e — Đề xuất tập xác nhận MỚI hoàn toàn (09/12/2026, nháp để chủ dự án chọn)

Tập mới phải thỏa:
- chưa từng chấm hay xem bằng bất kỳ hệ nào của dự án;
- không trùng nguồn với train / DEV / test đã dùng (FF++, CDF, DFDC, DFDCP, DFF, DF40);
- có ảnh khuôn mặt **ngoài đời thực**.

Thông tin dưới đây đọc từ trang chính thức ngày 09/12/2026. Mục ghi "chưa kiểm" là phần chưa đọc được.

## Ứng viên 1 (đề xuất chính): Deepfake-Eval-2024, phần ẢNH

- Nguồn: arXiv 2503.02857 (TrueMedia.org); HF `nuriachandra/Deepfake-Eval-2024`; GitHub `nuriachandra/Deepfake-Eval-2024` (chưa đọc).
- Nội dung:
  - media lan truyền trên mạng năm 2024 (88 website, 52 ngôn ngữ), gán nhãn thật/giả thủ công;
  - **1.975 ảnh**, kèm video và audio (không dùng);
  - nhóm tác giả đã loại media không có mặt người như thật.
  - Tỉ lệ thật/giả của phần ảnh: **chưa kiểm**.
- Giấy phép: **CC BY-SA 4.0**.
- Điều khoản HF:
  - **chỉ dùng để đánh giá, cấm dùng để train**;
  - không dùng để phát triển công nghệ có thể gây hại.
  - ⇒ Hợp với mục đích xác nhận cuối cùng.
- Cách xin quyền truy cập (chủ dự án tự làm; tôi không chấp nhận điều khoản thay):
  1. Đăng nhập Hugging Face bằng tài khoản của nhóm.
  2. Mở `https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024`, đọc điều khoản, bấm "Agree and access repository".
  3. Tạo token **read** (Settings → Access Tokens). Trên server đặt token vào biến môi trường `HF_TOKEN` trong phiên của bạn, không ghi vào file trong repo.
  4. Báo tôi. Tôi sẽ tải **chỉ phần ảnh + metadata** vào `~/hoangan/datasets/DFEval2024_images/` (thư mục mới, SHA-256) bằng `.venv-dl` và **không mở hay chấm ảnh nào trước khi commit PREREG**.
- Giao thức đề xuất (sẽ đưa vào PREREG trước khi chấm):
  - cắt mặt bằng hàm của web; `NO_FACE` thì loại và ghi số;
  - ảnh nhiều mặt lấy mặt lớn nhất, như web;
  - kiểm rò rỉ SHA-256 với mọi dữ liệu đã dùng;
  - chỉ số: AUC và FNR/FPR tại t_dev (ngưỡng DEV cố định), bootstrap theo ảnh;
  - so sánh V3-P0 (web), a, A30 và V6 nếu có;
  - **chỉ chấm một lần.**
- Rủi ro:
  - 1.975 ảnh là ít, và sau khi lọc mặt có thể còn ít hơn ⇒ CI rộng;
  - tỉ lệ thật/giả chưa biết;
  - ảnh mạng xã hội bị nén (đúng với mục tiêu sản phẩm).

## Ứng viên 2 (bổ sung nếu cần thêm ảnh tạo bằng diffusion): DiFF (ACM MM 2024)

- Nguồn: GitHub `iLearn-Lab/MM24-DiFF` (trước là `xaCheng1996/DiFF`).
- Nội dung: hơn 500.000 ảnh mặt tạo bởi 13 phương pháp diffusion; **không phải ảnh ngoài đời thực**.
- Giấy phép: repo Apache-2.0; giấy phép riêng của dữ liệu **chưa kiểm**.
- Truy cập:
  - ảnh giả tải công khai qua Google Drive;
  - **ảnh thật phải xin qua Google Form** `forms.gle/qRM1iZMLSTEymczN7` (chủ dự án điền).
- Lưu ý: phải kiểm trùng nguồn ảnh thật với DFF (DeepFakeFace) và FF++ trước.

## Không đề xuất

- **OpenFake** (HF `ComplexDataLab/OpenFake`, CC BY-NC 4.0): 2,45 triệu ảnh, phần lớn không phải mặt; có split train công khai lớn nên dễ nhiễm.
- Mọi tập đã dùng: FF++, CDF, DFDC, DFDCP, DFF, DF40 (cả phần unknown, vì đã dùng hai lần).

## CẦN QUYẾT

1. Chọn Deepfake-Eval-2024 phần ảnh làm tập xác nhận cuối? Nếu có, làm bước 1–3 ở trên.
2. Có cần thêm DiFF không? Nếu có, điền form ảnh thật.
