# SafeVision — extension Chrome (Kiểu 1, nhánh `feature/v6-extension`)

Chuột phải vào ảnh → **SafeVision: kiểm tra ảnh này** → cửa sổ nhỏ hiện **kết luận trước**, bấm **Vì sao?** để xem lời giải thích.

- Gọi API của web: `POST {API}/api/v1/analyze/image`. API mặc định là `https://safevision-vhsu.onrender.com/gpu-api`, đổi được trong trang Cài đặt.
- Nếu máy chủ bật `EXPLANATION_ASYNC=true`: response có `provenance.explanation_status = "pending"` ⇒ extension chờ `GET {API}/api/v1/analyze/explanation/{request_id}`. Nếu cờ tắt thì lời giải thích có sẵn trong response.
- **Chế độ thử** (Cài đặt → "Chế độ thử"): không gửi ảnh, trả kết quả giả từ `mock.js`.
- Quyền:
  - `contextMenus` (menu chuột phải);
  - `storage` (cài đặt + chuyển URL ảnh sang cửa sổ kết quả);
  - host `safevision-vhsu.onrender.com` (gọi API);
  - `<all_urls>` là **quyền tùy chọn**, chỉ xin khi cần tải ảnh từ một trang. Người dùng bấm "Cho phép" và chỉ cấp cho trang đó.

## Cài thử (không qua Store)
1. Chrome → `chrome://extensions` → bật **Developer mode**.
2. **Load unpacked** → chọn thư mục `extension/safevision` (hoặc giải nén `dist/safevision-0.1.0.zip`).
3. Mở trang bất kỳ có ảnh khuôn mặt → chuột phải vào ảnh → "SafeVision: kiểm tra ảnh này".

## Kiểm thử
```bash
cd extension/safevision
node --test "tests/*.test.mjs"                       # 6 test API/mock/hiển thị
# giao diện headless (cần ../onnx_bench/node_modules: npm install trong extension/onnx_bench)
BROWSER_LIBS=/tmp/sv_browser_libs/root/usr/lib/x86_64-linux-gnu node tests/ui_headless.mjs OUT_DIR
```

## Giới hạn đã biết
- Ảnh từ `blob:` hoặc ảnh vẽ bằng canvas không tải được từ trang ⇒ báo lỗi.
- Một số trang chặn tải ảnh (cần cookie, chống hotlink) ⇒ báo "Không tải được ảnh".
- Lời giải thích bằng tiếng Anh, do mô hình sinh ra. Kết quả chỉ là ước lượng.
- Render có thể ngủ (cold start) ⇒ lần đầu chậm.
