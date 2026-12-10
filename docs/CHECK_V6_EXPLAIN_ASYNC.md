# Kiểm tương đương phương án C (EXPLANATION_ASYNC) — tiêu chí chốt trước khi chạy (10/12/2026)

- Ảnh: 40 ảnh DEV của `eval_runs/v5_timing_after_pad64/images.csv` (10 ảnh/expert, đã dùng đo thời gian; không phải test).
- Web chạy từ nhánh `feature/v5-explain-async` (đã merge main), cổng 8010, `EXPERT_PERSISTENT_WORKERS=true`, theo CLAUDE.md §2.
- Thứ tự (một lần dừng web): **off-1 → on → off-2**. Mỗi ảnh gửi tuần tự.
  - Ở chế độ on: chờ trạng thái `ready` hoặc `failed` của lời giải thích (thăm dò mỗi 0,25 s, tối đa 120 s) rồi mới gửi ảnh kế tiếp.
- **ĐẠT** khi cả 4 điều sau thỏa:
  1. verdict on = off-1 ở **40/40** ảnh.
  2. |fake_probability on − off-1| ≤ 1e-3 ở 40/40 ảnh (giống tiêu chí read-out trước đây).
  3. Lời giải thích on (lấy qua `GET /api/v1/analyze/explanation/{id}`, trạng thái ready) **trùng từng ký tự** với off-1, **hoặc** với off-2 ở những ảnh mà off-1 ≠ off-2 (khi đó ảnh được ghi là "không tất định sẵn có"), ở 40/40 ảnh.
  4. `explanation_consistent` on = off-1 ở 40/40 ảnh; không ảnh nào `failed`.
- ĐẠT ⇒ merge vào main tại máy, chạy lại web với `EXPLANATION_ASYNC=true`, đo thời gian → `eval_runs/v6_timing_async/`.
- KHÔNG ĐẠT ⇒ không merge; web chạy lại main như cũ (cờ tắt); ghi lại.
- Thời gian đo (chỉ báo cáo): tới kết luận = thời gian nhận response POST; tới lời giải thích = từ lúc gửi POST tới lúc `ready`.
