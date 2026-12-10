# Hướng dẫn: đưa phương án C (kết luận trước, lời giải thích sau) lên Render

Thứ tự quan trọng: **FE mới lên Render trước, rồi mới bật cờ trên máy GPU.**
- FE mới chạy được với cả cờ tắt và cờ bật: nó chỉ hỏi `/explanation/{id}` khi response ghi `explanation_status = "pending"`.
- FE cũ với cờ bật sẽ **không hiện lời giải thích**.

## Bước 1 — Push (người có quyền repo làm; Claude KHÔNG push)
Trên server (bash):
```bash
cd ~/hoangan/projects/router4-x2dfd-demo
git status --short          # không có thay đổi chưa commit trong web/
git log --oneline -5        # dòng đầu là merge "feature/v5-explain-async" (xem REPORT_20261210)
git push origin main
```
Hoặc trên máy Windows (PowerShell), sau khi pull từ server: `git push origin main`.

## Bước 2 — Render Manual Deploy (FE)
1. Mở https://dashboard.render.com → service web SafeVision (`safevision-vhsu`).
2. Bấm **Manual Deploy** → **Deploy latest commit**. Kiểm commit hiển thị trùng `git log -1` ở bước 1.
3. Chờ trạng thái **Live**. Mở `https://safevision-vhsu.onrender.com/`, tải một ảnh thử. Ô "Ngưỡng" phải là **46.1%** (FE cũ ghi 50.0%) ⇒ đây là dấu hiệu FE mới đã lên.

## Bước 3 — Bật cờ trên máy GPU (báo Claude, hoặc tự chạy)
```bash
cd ~/hoangan/projects/router4-x2dfd-demo
ss -ltnp | grep :8010                 # lấy PID uvicorn của mình (cột pid=)
kill -TERM PID_VỪA_THẤY               # thay bằng số PID thật
EXPLANATION_ASYNC=true EXPERT_PERSISTENT_WORKERS=true setsid nohup /home/aiotlab/miniconda3/envs/X2DFD/bin/python -c 'import os; os.environ["RUN_MODE"]="live"; os.environ["FACE_CROP_BACKEND"]="dlib"; import uvicorn; uvicorn.run("web.backend.app.main:app", host="127.0.0.1", port=8010, workers=1)' >> /tmp/safevision_final.log 2>&1 < /dev/null &
curl -s http://127.0.0.1:8010/api/v1/health
```

## Bước 4 — Kiểm trên web công khai
- Tải ảnh ⇒ banner kết luận hiện ngay (thường dưới 1 s khi máy rảnh), ô lời giải thích ghi "Đang tạo lời giải thích…", khoảng 10 s sau thì hiện chữ.
- Nếu lỗi: tắt cờ (chạy lại bước 3 nhưng **bỏ** `EXPLANATION_ASYNC=true`). FE mới vẫn chạy bình thường với cờ tắt.

## Rollback FE
Render → Deploys → chọn bản deploy trước → **Rollback to this deploy**.
