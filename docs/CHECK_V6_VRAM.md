# Kiểm tương đương: giảm VRAM (blending/texture trên CPU, frequency độn 8) — chốt trước khi chạy (11/12/2026)

- Ảnh: 40 ảnh DEV của `eval_runs/v5_timing_after_pad64/images.csv` (10 ảnh mỗi expert theo Router; không phải test).
- Web chạy từ nhánh `feature/v6-vram`, `EXPERT_PERSISTENT_WORKERS=true`, `EXPLANATION_ASYNC=true`, theo CLAUDE.md §2. Một lần dừng web, hai lượt:
  - **base**: cờ mặc định (`EXPERT_WORKER_DEVICE=cuda`, `FREQUENCY_PAD_TO=64`), tức hành vi hiện tại của main;
  - **vram**: `EXPERT_WORKER_DEVICE=blending=cpu,texture=cpu`, `EXPERT_CPU_THREADS=8`, `FREQUENCY_PAD_TO=8`.
- Gửi tuần tự; mỗi ảnh chờ lời giải thích `ready` rồi mới gửi ảnh kế (để thời gian expert không lẫn với LLaVA).
- **ĐẠT** khi cả 4 điều sau thỏa:
  1. verdict trùng 40/40; |Δ fake_probability| ≤ 1e-3 ở 40/40.
  2. expert Router chọn trùng 40/40; |Δ điểm hiệu chuẩn expert| ≤ 1e-4 ở 40/40.
  3. Worker frequency ở lượt vram báo `freq_pad = 8` và tự kiểm đạt (nếu tự kiểm không đạt thì nó quay về 64: điều 1–2 vẫn phải đạt, nhưng phần "độn 8" ghi là KHÔNG áp dụng).
  4. Tổng VRAM của các tiến trình web của tôi (đỉnh, lấy mẫu nvidia-smi 0,5 s) ở lượt vram thấp hơn lượt base.
- Chỉ báo cáo (không phải tiêu chí): VRAM từng tiến trình; thời gian tới kết luận theo expert (trung vị/p90); lời giải thích trùng.
- ĐẠT ⇒ merge vào main, đặt cấu hình vram vào `eval_runs/v6/WEB_FLAGS`, chạy lại web và kiểm, push theo luật push (không đổi FE ⇒ không cần deploy Render).
- KHÔNG ĐẠT ⇒ không merge; web chạy lại main với cấu hình trước.
