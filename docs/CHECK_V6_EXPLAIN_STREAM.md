# Kiểm tương đương: lời giải thích streaming (EXPLANATION_STREAM) — chốt trước khi chạy (11/12/2026)

- Ảnh: 10 ảnh DEV đầu tiên của `eval_runs/v5_timing_after_pad64/images.csv` (đã dùng đo thời gian; không phải test).
- Web chạy từ nhánh `feature/v6-explain-stream`, `EXPLANATION_ASYNC=true`, `EXPERT_PERSISTENT_WORKERS=true`, theo CLAUDE.md §2.
- Thứ tự (một lần dừng web): **stream-off** (cờ stream tắt) → **stream-on**.
  - Gửi tuần tự từng ảnh; thăm dò `GET /explanation/{id}` mỗi 0,1 s cho tới `ready`/`failed` (tối đa 120 s).
- **ĐẠT** khi cả 4 điều sau thỏa:
  1. verdict stream-on = stream-off ở 10/10; |Δ fake_probability| ≤ 1e-3 ở 10/10.
  2. Lời giải thích cuối (trạng thái ready) của stream-on **trùng từng ký tự** với stream-off ở 10/10.
  3. `explanation_consistent` trùng ở 10/10; không ảnh nào `failed`.
  4. Streaming thật sự xảy ra: ≥ 8/10 ảnh ở stream-on có ít nhất một bản tạm (trạng thái `streaming`, `partial` khác rỗng) trước `ready`.
- Chỉ báo cáo (không phải tiêu chí): thời gian tới chữ đầu tiên (từ lúc gửi POST tới bản tạm đầu tiên), thời gian tới kết luận, tới lời giải thích đầy đủ; bản tạm có là tiền tố của bản cuối không.
- ĐẠT ⇒ merge vào main tại máy, chạy lại web với `EXPLANATION_ASYNC=true EXPLANATION_STREAM=true`, kiểm (health/tunnel/Render + 1 ảnh mỗi expert), rồi push theo luật push (FE đổi ⇒ CẦN DEPLOY RENDER).
- KHÔNG ĐẠT ⇒ không merge; web chạy lại main như trước (async bật, stream tắt).
