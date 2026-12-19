# Hồ sơ Chrome Web Store — SafeVision 0.4.0 (NHÁP, CHƯA NỘP)

> Chủ dự án tự nộp qua https://chrome.google.com/webstore/devconsole. Cần tài khoản nhà phát triển (phí đăng ký một lần) và trang chính sách quyền riêng tư công khai.

## Thông tin cửa hàng
- **Tên:** SafeVision — kiểm tra ảnh khuôn mặt giả mạo
- **Mô tả ngắn (≤ 132 ký tự):** Một cú bấm 🛡 (hoặc Alt+S) để kiểm tra khuôn mặt trong ảnh có bị làm giả (deepfake) không, ngay trên máy.
- **Mô tả chi tiết:**
  SafeVision giúp bạn kiểm tra nhanh một ảnh khuôn mặt trên web có dấu hiệu bị làm giả bằng AI (deepfake, ghép mặt, ảnh tạo bằng AI) hay không.
  • Trỏ chuột vào ảnh có khuôn mặt → bấm nút 🛡 (hoặc Alt+S, hoặc chuột phải → "SafeVision: kiểm tra ảnh này"). Nhãn hiện ngay cạnh ảnh, tính trên máy.
  • Nếu bạn đồng ý, chỉ ô khuôn mặt đã cắt được gửi lên máy chủ để tạo lời giải thích (hiện dần từng chữ). Không đồng ý: xem bản đồ vùng mô hình chú ý, tính trên máy.
  • Tự quét (trên các trang bạn bật) chạy hoàn toàn trên máy, không gửi ảnh.
  • Hệ thống Router4 × X²-DFD: một bộ chọn chuyên gia (Router4) và mô hình ngôn ngữ thị giác X²-DFD (nghiên cứu học thuật).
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

### Quyền thêm ở 0.2.0 (Kiểu 3)
| Quyền | Lý do |
|---|---|
| `offscreen` | Trang ẩn chạy mô hình phát hiện mặt và mô hình tầng 1 (WebAssembly) ngay trên máy. |
| `scripting` | Đăng ký content script chỉ cho các trang người dùng bật. |
| `activeTab` | Popup biết trang đang xem để hiện công tắc bật/tắt. |
| host messenger.com, facebook.com, chat.zalo.me (+ CDN ảnh fbcdn.net, zadn.vn, zdn.vn) | Ba trang mặc định của chế độ tự kiểm tra; tải đúng ảnh đang hiện để chấm trên máy. |
| CSP `wasm-unsafe-eval` | Chạy onnxruntime-web (WebAssembly) có trong gói; không tải mã từ xa. |

> **Mục đích duy nhất cần viết lại** (từ 0.2.0): "Kiểm tra ảnh khuôn mặt có dấu hiệu bị làm giả, theo yêu cầu (menu chuột phải) hoặc tự động trên máy ở các trang người dùng bật."
> 0.2.0: gói ~311 MB vì chứa mô hình blending fp32. Từ 0.3.0 mô hình không nằm trong gói (xem dưới).

### Thay đổi ở 0.4.0 (không thêm quyền mới)
- **Một cú bấm:** nút 🛡 khi trỏ vào ảnh có mặt ≥ 96 px; phím tắt Alt+S (`commands`, không phải quyền); menu chuột phải nay mở thẻ kết quả ngay cạnh ảnh (cửa sổ cũ chỉ còn là dự phòng). Không chặn cú bấm của trang.
- **Nhãn luôn tính trên máy trước**; máy chủ chỉ dùng để tạo lời giải thích.
- **Đồng ý gửi ô mặt** (hộp hỏi ở lần bấm 🛡 đầu tiên, đổi được trong Tuỳ chọn) thay cho tuỳ chọn "Gửi ảnh không chắc" (đã bỏ). Chỉ gửi ô mặt 256×256 PNG; tự quét không bao giờ gửi.
- **Không đồng ý:** bản đồ CAM của mô hình học trò (`student_cam.onnx` = `student.onnx` + một đầu ra `cam`, điểm số giữ nguyên), chú thích "vùng mô hình chú ý, không phải bằng chứng".
- **Sửa lỗi "Failed to fetch" (Messenger/Facebook):** ảnh được lấy từ chính ảnh đang hiển thị (canvas → đọc lại từ bộ nhớ đệm trình duyệt → tải URL → chụp vùng ảnh trên tab, `captureVisibleTab` nhờ `activeTab` khi bấm menu/Alt+S) thay vì tải lại URL ký đã hết hạn. Gọi máy chủ: thẳng tunnel → qua Render, timeout 20 s, thử lại 2 lần (1 s, 3 s), "Đang đánh thức máy chủ…", thông báo lỗi dễ hiểu.
- **Lý do quyền dùng thêm (đã có từ trước):** `activeTab` nay cũng dùng để chụp vùng ảnh khi người dùng bấm menu/Alt+S mà trang không cho đọc ảnh.
- **Công khai dữ liệu cần sửa:** "nội dung trang web (ảnh)" → chỉ gửi ô khuôn mặt đã cắt, chỉ khi người dùng đã đồng ý và chủ động kiểm tra.

### Thay đổi ở 0.3.1 (sửa lỗi, không thêm quyền mới)
- Sửa lỗi "Duplicate script ID 'sv-tier1'" trong service worker: các lần đồng bộ content script (cài, khởi động, đổi danh sách trang, cấp/thu quyền) nay chạy nối tiếp, dùng `updateContentScripts` khi đã đăng ký, không để lọt lỗi.

### Thay đổi ở 0.3.0 (không thêm quyền mới)
- **Mô hình tải lần đầu, không nằm trong gói:**
  - tệp ONNX (dữ liệu trọng số, không phải mã) tải từ `https://safevision-vhsu.onrender.com/gpu-api/api/v1/models/…` (host đã có trong `host_permissions`);
  - kiểm SHA-256 theo `config.json` trong gói, lưu Cache Storage;
  - popup hiện "Đang tải mô hình… x%".
  - Mọi JS vẫn nằm trong gói.
- **Ba nhãn trên máy:** GIẢ / KHÔNG CHẮC (nhãn vàng "Hãy gọi điện xác minh trực tiếp với người thân") / không đánh dấu.
- **Tuỳ chọn "Gửi ảnh không chắc lên máy chủ"** (trang Tuỳ chọn, mặc định TẮT). Khi bật, ảnh mà máy đánh giá "không chắc" được gửi như một lần "Kiểm tra ảnh này"; có giới hạn tần suất.
- **Mô hình trên máy = học trò EfficientNet-B0 (16 MB)**, chưng cất từ mô hình máy chủ, thay blending SwinV2-B (338 MB). Gate PREREG đạt:
  - AUC DEV-máy 0,928 so với 0,801;
  - 144 ms/ảnh (1 luồng wasm), so với ~2,1 s;
  - nguồn `eval_runs/v7/c3_student/gate.json`.
- Int8 vẫn không dùng: lần đo lại 12/12 AUC giảm 4,5 điểm, gate yêu cầu ≤ 0,5 (`eval_runs/v7/c2_int8`).

## Công khai dữ liệu (Privacy practices tab)
- Dữ liệu thu thập: **nội dung trang web (ô khuôn mặt đã cắt từ ảnh)**, chỉ gửi khi người dùng đã đồng ý (hộp hỏi / Tuỳ chọn) VÀ chủ động kiểm tra một ảnh (🛡, Alt+S, menu chuột phải). Nhãn tính trên máy; tự quét chạy hoàn toàn trên máy (từ 0.4.0).
- Không thu thập: danh tính, thông tin liên lạc, lịch sử duyệt web, vị trí, thông tin tài chính hay sức khỏe.
- Cam kết (đánh dấu cả 3):
  - không bán hay chuyển dữ liệu cho bên thứ ba ngoài mục đích đã nêu;
  - không dùng cho mục đích không liên quan;
  - không dùng để xét tín dụng.

## Chính sách quyền riêng tư
- URL công khai: **https://safevision-vhsu.onrender.com/privacy/** (trang tĩnh `web/frontend/public/privacy/index.html`, có từ 12/12/2026 sau khi Render deploy).
- Câu chữ đã đối chiếu với code:
  - tệp tạm xóa trong `finally` (`file_manager.py`); thư mục sót xóa khi khởi động lại;
  - lời giải thích có TTL 600 s (`explanation_store.py`);
  - kết quả chỉ nằm trong bộ nhớ;
  - log có ghi tên tệp (đã nêu rõ trong chính sách).
- Email liên hệ: **để trống** theo quyết định của chủ dự án (12/12). Cần điền trước khi nộp Store.

## Tài nguyên hình ảnh cần nộp
- Icon 128×128: `icons/icon128.png` (có sẵn).
- Ảnh chụp màn hình 1280×800 hoặc 640×400 (1–5 ảnh): chụp lại bằng Chrome thật sau khi cài (bản nháp giao diện: `eval_runs/v6/extension/ui_*.png`, 420×640, chưa đúng kích thước Store).
- Ô quảng bá nhỏ 440×280: chưa có.

## Gói
- `dist/safevision-0.1.0.zip` (không gồm `tests/`, `README.md`, `STORE_LISTING.md`). SHA-256 trong `dist/SHA256.txt`.
