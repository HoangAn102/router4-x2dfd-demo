# Hồ sơ Chrome Web Store — SafeVision 0.1.0 (NHÁP, CHƯA NỘP)

> Chủ dự án tự nộp qua https://chrome.google.com/webstore/devconsole. Cần tài khoản nhà phát triển (phí đăng ký một lần) và trang chính sách quyền riêng tư công khai.

## Thông tin cửa hàng
- **Tên:** SafeVision — kiểm tra ảnh khuôn mặt giả mạo
- **Mô tả ngắn (≤ 132 ký tự):** Chuột phải vào ảnh để kiểm tra khuôn mặt có bị làm giả (deepfake) không, kèm lời giải thích từ mô hình.
- **Mô tả chi tiết:**
  SafeVision giúp bạn kiểm tra nhanh một ảnh khuôn mặt trên web có dấu hiệu bị làm giả bằng AI (deepfake, ghép mặt, ảnh tạo bằng AI) hay không.
  • Chuột phải vào ảnh → "SafeVision: kiểm tra ảnh này".
  • Kết luận hiện ngay; bấm "Vì sao?" để xem lời giải thích do mô hình tạo.
  • Hệ thống dùng một bộ chọn chuyên gia (Router) và mô hình ngôn ngữ thị giác X²-DFD (nghiên cứu học thuật).
  Lưu ý: kết quả là ước lượng của mô hình, có thể sai, không phải bằng chứng. Hãy đối chiếu thêm nguồn khác trước khi chia sẻ hoặc kết luận.
- **Danh mục:** Productivity (hoặc Tools).
- **Ngôn ngữ:** Tiếng Việt.

## Mục đích duy nhất (Single purpose)
Kiểm tra một ảnh do người dùng chọn (qua menu chuột phải) có dấu hiệu khuôn mặt bị làm giả hay không, và hiển thị kết luận kèm lời giải thích.

## Lý do xin quyền
| Quyền | Lý do |
|---|---|
| `contextMenus` | Thêm mục "SafeVision: kiểm tra ảnh này" vào menu chuột phải trên ảnh. |
| `storage` | Lưu cài đặt (địa chỉ máy chủ, chế độ thử). Chuyển URL ảnh từ menu sang cửa sổ kết quả (bộ nhớ phiên). |
| host `https://safevision-vhsu.onrender.com/*` | Gửi ảnh người dùng chọn tới máy chủ phân tích của SafeVision và nhận kết quả. |
| `<all_urls>` (**tùy chọn**, xin lúc chạy) | Tải đúng ảnh người dùng đã chọn từ trang đang xem. Chỉ xin khi người dùng bấm "Cho phép", và chỉ cho tên miền của ảnh đó. |

Không dùng mã từ xa: mọi JS nằm trong gói; không `eval`.

## Công khai dữ liệu (Privacy practices tab)
- Dữ liệu thu thập: **nội dung trang web (ảnh do người dùng chọn)**, chỉ gửi khi người dùng chủ động yêu cầu kiểm tra.
- Không thu thập: danh tính, thông tin liên lạc, lịch sử duyệt web, vị trí, thông tin tài chính hay sức khỏe.
- Cam kết (đánh dấu cả 3):
  - không bán hay chuyển dữ liệu cho bên thứ ba ngoài mục đích đã nêu;
  - không dùng cho mục đích không liên quan;
  - không dùng để xét tín dụng.

## Chính sách quyền riêng tư (đặt ở một URL công khai, ví dụ một trang trên web SafeVision)
> SafeVision chỉ xử lý ảnh khi bạn chủ động chọn "Kiểm tra ảnh này". Ảnh được gửi qua HTTPS tới máy chủ SafeVision để phát hiện khuôn mặt và phân tích. Bản tạm của ảnh bị xóa khi xử lý xong. Lời giải thích được giữ trong bộ nhớ máy chủ tối đa 10 phút để trả cho bạn, rồi bị xóa. Chúng tôi không bán, chia sẻ hay dùng ảnh để huấn luyện mô hình. Cài đặt của extension (địa chỉ máy chủ, chế độ thử) được lưu trong trình duyệt của bạn. Liên hệ: [email liên hệ của nhóm].

> Cần chủ dự án xác nhận trước khi nộp: (1) log máy chủ hiện ghi tên tệp tải lên (`/tmp/safevision_final.log`). Nếu muốn câu chữ trên đúng tuyệt đối, cần bỏ ghi tên tệp hoặc nêu rõ trong chính sách. (2) Điền email liên hệ.

## Tài nguyên hình ảnh cần nộp
- Icon 128×128: `icons/icon128.png` (có sẵn).
- Ảnh chụp màn hình 1280×800 hoặc 640×400 (1–5 ảnh): chụp lại bằng Chrome thật sau khi cài (bản nháp giao diện: `eval_runs/v6/extension/ui_*.png`, 420×640, chưa đúng kích thước Store).
- Ô quảng bá nhỏ 440×280: chưa có.

## Gói
- `dist/safevision-0.1.0.zip` (không gồm `tests/`, `README.md`, `STORE_LISTING.md`). SHA-256 trong `dist/SHA256.txt`.
