# GATE V7 — Phase A: tốc độ web (commit trước khi đo/sửa)

Viết 12/12/2026, theo yêu cầu "ULTIMATE PROMPT" của chủ dự án.
- Đây là thay đổi tốc độ, không đổi mô hình hay ngưỡng. Không dùng tập test, chỉ dùng DEV.
- Gate do chủ dự án đặt; tài liệu này chỉ cố định cách chọn ảnh và cách tính, trước khi chạy.

## 1. Ảnh
Tạo bằng `tools/v7/speed_set.py`, seed 20261001, vào `~/hoangan/eval_runs/v7/speed_set/` (kèm SHA256 + lệnh).
- **gate/orig (40):** lấy từ manifest DEV nguyên khung `eval_runs/v6/tier1_dev/manifest_raw.csv`:
  - FFPP_dev: 15 thật + 15 giả, mỗi ảnh một video khác nhau, frame ngẫu nhiên;
  - DFF_val: 5 thật + 5 giả.
- **gate/x4 (40):** cùng ảnh, phóng ×4 mỗi cạnh (LANCZOS), JPEG q95. Ví dụ 1280×720 → 5120×2880.
- **gate/exif (10):** 10 ảnh đầu của x4, điểm ảnh xoay sẵn + EXIF Orientation = 6. Hiển thị đúng thì bằng x4. Chỉ để kiểm xoay EXIF.
- **timing/1mp (10)** và **timing/12mp (10):** 10 ảnh đầu đổi cỡ về ~1 MP và ~12 MP.
  - 12 MP có thêm nhiễu Gauss σ = 6 cho giống ảnh điện thoại, JPEG q92 4:2:0.
  - Kích thước tệp 12 MP thực tế: 2,7–3,2 MB.

## 2. Gate cho mỗi thay đổi (giữ lại chỉ khi đạt)
- Tham chiếu: web `main` trước khi sửa, chấm cùng 80 ảnh (orig + x4) qua API thật.
- Đạt khi **cả hai** tập orig và x4 đều:
  - nhãn không đổi 40/40;
  - **median |Δ điểm P0| ≤ 0,01** (điểm = `final.continuous_score`).
- Báo thêm (không phải luật): max |Δ|, Δ điểm expert, số ảnh đổi expert Router.
- Ảnh exif: nhãn phải bằng nhãn x4 tương ứng ở tham chiếu (10/10).
- Công cụ: `tools/v7/speed_client.py compare` (thoát 1 khi trượt).

## 3. Thứ tự thay đổi (theo yêu cầu)
1. **FE thu nhỏ trước khi gửi:**
   - cạnh dài > 1600 → 1600, JPEG q 0,92, đúng xoay EXIF;
   - ảnh không quá cỡ thì gửi nguyên tệp;
   - trượt thì thử 2048 (một lần).
   - Kiểm bằng chính hàm FE chạy trong Chromium thật.
2. **Server: dlib dò mặt trên bản ≤ 1024 px**, nhân bbox lại để lấy landmark + cắt từ ảnh gốc.
3. **Bỏ chặng Render** nếu A1 cho thấy chặng này tốn thời gian:
   - Render trả URL tunnel hiện tại; FE gọi thẳng;
   - CORS chỉ cho domain Render + extension;
   - lỗi hoặc quá 3 s thì quay lại đường Render.
   - Không ảnh hưởng điểm. Gate = test đơn vị + kiểm đường dự phòng.
4. Nếu Render là gói free (`render.yaml`: `plan: free`): watcher ping `/health` mỗi 10 phút.

## 4. Đo (A1, A3)
- Từ server, mỗi đường (thẳng tunnel; qua Render) × mỗi loại ảnh (1 MP, 12 MP): 10 ảnh, mỗi ảnh 1 lần, 1 lần khởi động bỏ đi.
- Báo median / p90 theo từng chặng:
  - client: kết nối, gửi xong, tổng;
  - Server-Timing: save / decode / face / router / expert / calib / llava / server;
  - Render `proxy_upstream` (sau khi Render deploy backend mới).
- Mục tiêu A3: median từ bấm tới kết luận ≤ 1,5 s qua Render với ảnh 12 MP.
  - Với FE thu nhỏ, "từ bấm" = thời gian thu nhỏ trong trình duyệt (đo trong Chromium) + thời gian gửi bản đã thu nhỏ.

## Bổ sung 12/12 21:55 UTC (trước khi chấm các mục dưới)
- **Sửa 1:** gate ở 1600 trượt (x4 36/40, exif 9/10) ⇒ thử 2048 như prompt quy định: `eval_runs/v7/a2_fe2048/` (Chromium thật), `eval_runs/v7/a2_followup/run.sh`.
  - Nếu 2048 cũng trượt ⇒ không bật thu nhỏ ở FE ("hướng hỏng 2 lần").
- **Sửa 2b (thêm):** PNG chuẩn hoá ghi ở zlib mức 1 thay vì 6.
  - PNG không mất dữ liệu ở mọi mức ⇒ pixel giống hệt (test `web/tests/test_png_compress_level.py`).
  - A1 cho thấy "decode" 4,6 s/ảnh 12 MP, trong đó ghi PNG mức 6 chiếm 4,1 s; mức 1 còn 1,0 s.
  - Vẫn qua cùng gate.
- **Sửa 3:** hop Render tốn 1,2–2,9 s (A1) ⇒ làm bypass.
  - `GET /gpu-api/origin` + thăm dò `/health` ≤ 3 s; lỗi ⇒ dùng Render.
  - CORS máy GPU chỉ cho Render, localhost:5173, chrome-extension.
  - Không ảnh hưởng điểm (cùng máy chủ, cùng byte upload).
  - Đo click→verdict thật sau khi Render deploy.
