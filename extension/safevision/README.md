# SafeVision — extension Chrome 0.2.0 (Kiểu 1 + Kiểu 3)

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

## Kiểu 3 — "luôn bật có giới hạn" (0.2.0, nhánh `feature/v6-ext-type3`)
- **Chỉ trên trang bạn bật.** Mặc định: messenger.com, chat.zalo.me, facebook.com. Bật/tắt từng trang ở popup; thêm/xoá trang ở Cài đặt.
  - Content script được đăng ký động (`chrome.scripting.registerContentScripts`) chỉ cho trang đang bật và đã được cấp quyền.
- **Chỉ ảnh/video có mặt người, xử lý trên máy.**
  - Ảnh/video hiện ≥ 50% trong 0,5 s, cạnh ≥ 96 px.
  - Trang ẩn (offscreen) chạy YuNet (phát hiện mặt) → căn mặt kiểu DeepfakeBench (5 điểm, ×1,3, 256 px) → blending SwinV2-B (onnxruntime-web, wasm) → hiệu chuẩn isotonic V3 = điểm B.
- **Chỉ cảnh báo (viền đỏ + nhãn) khi B ≥ 0,68471** = ngưỡng FPR_DEV 5% của B (`eval_runs/v6/fpr_op`). Không dùng Youden. Vùng lưng chừng và ảnh "thật" không hiện gì.
- **Video:** lấy 4 khung cách 1 s, gộp bằng trung bình B của các khung có mặt. Video khác nguồn (canvas bị taint) thì bỏ qua.
- **Không gửi ảnh lên máy chủ nếu bạn không bấm "Vì sao?".** Bấm "Vì sao?" mới mở cửa sổ kết quả như Kiểu 1, khi đó ảnh được gửi lên máy chủ.
  - Trang ẩn chỉ tải đúng URL ảnh đang hiện (không kèm cookie). Kiểm tĩnh: `tests/privacy.test.mjs`.
- **Giới hạn tần suất:** tối đa 20 ảnh/phút, chạy tuần tự, 1 luồng wasm. Kết quả theo URL được nhớ (500 mục).
- **Mô hình KHÔNG có trong git.** Từ 0.3.0: học trò `student.onnx` 16 MB, tải lần đầu (`tools/v7/build_extension_v030.sh`). Trước đó: blending fp32 338 MB. Đóng gói bằng `bash tools/v6/build_extension_type3.sh OUT_DIR`; cần `npm ci` trong `extension/onnx_bench` trước.

### Đo (12/12/2026, thăm dò, chỉ DEV) — chi tiết `eval_runs/v6/REPORT_20261212.md`
- **Tầng 1 trên máy so với máy chủ** (1.800 ảnh DEV nguyên khung; tham chiếu Python `tools/v6/tier1_device_ref.py`):
  - FFPP_dev: báo nhầm ảnh thật 1,8% (máy chủ 14,6%), bắt ảnh giả 42,7% (máy chủ 70,2%);
  - DFF_val: báo nhầm 1,0%; blending gần như không bắt được ảnh diffusion.
- **JS trong Chromium so với Python** (300 ảnh): thấy mặt trùng 300/300, |ΔB| trung vị 0 / p95 0,031, cảnh báo trùng 288/295. Giải mã YuNet bằng JS = cv2 (Δ ≤ 3e-5 px).
- **Thời gian/CPU mỗi ảnh** (Chromium 153 headless, CPU máy chủ 16 luồng):
  - 1 luồng: 2,15 s (YuNet 58 ms, blending 2,08 s), 2,16 giây CPU;
  - 4 luồng: 0,88 s, 3,37 giây CPU;
  - tải mô hình 4,1 s.
  - Máy người dùng có thể chậm hơn.
- **E2E** (`tests/e2e_type3.mjs`, Chromium đầy đủ `--headless=new`, nạp gói thật): 12/12.
