import os
from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # App Information
    APP_NAME: str = "Router4-X2DFD-Deepfake-Detection"
    APP_ENV: str = "development"
    PORT: int = 8000
    HOST: str = "0.0.0.0"

    # Core Execution Mode (Single standardized variable: "mock" or "live")
    RUN_MODE: Literal["mock", "live"] = "mock"

    # Media Limits (Shared between FE and BE)
    MAX_IMAGE_SIZE_MB: int = 20
    MAX_VIDEO_SIZE_MB: int = 100
    MAX_VIDEO_DURATION_SEC: int = 60
    MAX_IMAGE_DIMENSION: int = 4096
    # A frontal face needs dlib's 80x80 HOG window after its 1x upsample; below this nothing can be detected.
    MIN_IMAGE_DIMENSION: int = 64

    # Face-crop preprocessing (models were trained on DeepfakeBench face crops)
    FACE_CROP_BACKEND: Literal["dlib", "haar", "auto"] = "auto"
    DEEPFAKEBENCH_PREPROCESS_DIR: str = "/home/aiotlab/hoangan/projects/DeepfakeBench/preprocessing"
    DLIB_PREDICTOR_PATH: str = ""
    FACE_CROP_ENABLED: bool = True
    FACE_CROP_SCALE: float = 1.3
    FACE_CROP_SIZE: int = 256
    # V7 A2: run the dlib face detector on a copy with longest side <= this (0 = off, full resolution).
    FACE_DETECT_MAX_SIDE: int = 1024  # V7 A2 fix 2: passed the gate 12/12 (0 = detect on the full image)
    # V7 A2: zlib level of the normalized PNG. Lossless at every level (same pixels); 6 (PIL default) took ~4.1 s
    # for a 12 MP upload, 1 takes ~1.0 s. Level 0 (19/12) FAILED the gate: the uncompressed PNG of large uploads
    # exceeds MAX_IMAGE_SIZE_MB in the post-normalization check (IMAGE_SIZE_EXCEEDED) ⇒ keep 1.
    NORMALIZED_PNG_COMPRESS_LEVEL: int = 1
    FACE_MIN_SIZE: int = 60
    # Fallback when strict Haar finds no face (OpenCV YuNet, MIT, opencv_zoo 2023mar).
    # 2026-10-26: found the face on 2/3 phone selfies Haar missed, 0/39 hits on face-free images.
    FACE_YUNET_MODEL: str = "/home/aiotlab/hoangan/models/yunet/face_detection_yunet_2023mar.onnx"
    FACE_YUNET_SCORE: float = 0.9
    # Haar boxes smaller than this fraction of the short side are re-checked with YuNet.
    FACE_HAAR_MIN_FRACTION: float = 0.10

    # Reliability flag (presentation only; does NOT change routing, scores or verdict).
    # 0.30 = bottom ~18% router confidence on FFPP val (AUC 0.67 there vs 0.92 overall).
    # Previously 0.38, the threshold the team used in
    # source_snapshot/final_clean_integration/03_wfs/patched_route_test_locked038.py
    ROUTER_LOW_CONFIDENCE: float = 0.30
    # "none": Router top-1 (V3-P0). "low_conf_blending": top-1 confidence < ROUTER_LOW_CONFIDENCE -> Blending
    # (V3-P1, PREREG_E2 §5; enable only if its deploy rule is met). Router confidence itself is reported unchanged.
    ROUTER_FALLBACK_POLICY: Literal["none", "low_conf_blending"] = "none"
    # V5: keep expert models loaded in one long-lived worker per expert runtime (expert_worker_cli.py)
    # instead of one subprocess per request. Off by default (production behaviour unchanged).
    EXPERT_PERSISTENT_WORKERS: bool = False
    # V5 option C (docs/DESIGN_V5_TWO_TIER.md §6): return the verdict as soon as the score is read, generate the
    # explanation in the background (GET /api/v1/analyze/explanation/{request_id}). Off by default: unchanged behaviour.
    EXPLANATION_ASYNC: bool = False
    # V6: while the background explanation is generated, expose the text so far (status "streaming", field
    # "partial") for the FE to show progressively. Needs EXPLANATION_ASYNC. Final text unchanged.
    EXPLANATION_STREAM: bool = False
    # V7 speed: a verdict request preempts a running background explanation (stream mode); the explanation is
    # regenerated afterwards (greedy ⇒ same final text). After EXPLANATION_PREEMPT_MAX_RETRIES it runs uninterrupted.
    EXPLANATION_PREEMPT: bool = True
    EXPLANATION_PREEMPT_MAX_RETRIES: int = 5
    EXPLANATION_CACHE_TTL_S: int = 600
    EXPLANATION_CACHE_MAX: int = 256
    # V5: device of the persistent expert workers. "cuda" (default, unchanged), "cpu", or a per-expert list
    # "blending=cpu,texture=cpu" (unlisted experts stay on cuda). CPU workers get CUDA_VISIBLE_DEVICES="" so they
    # hold no VRAM. Only used when EXPERT_PERSISTENT_WORKERS is on.
    EXPERT_WORKER_DEVICE: str = "cuda"
    EXPERT_CPU_THREADS: int = 8
    # V6 VRAM: frequency worker batch padding, 64 (default, unchanged) or 8 (≈1/8 activation memory). With 8 the
    # worker self-checks pad8 == pad64 at start (|Δ| ≤ 1e-4 on 16 seeded images) and falls back to 64 otherwise.
    FREQUENCY_PAD_TO: int = 64
    # Disabled: calibrated floors (blending 0.45, texture 0.56) sit inside 0.4-0.6,
    # so this flagged 51% of REAL val images (152/300). Keep 0.0 unless re-validated.
    EXPERT_NEUTRAL_BAND: float = 0.0

    # Multi-Tier Timeouts (seconds)
    IMAGE_INFERENCE_TIMEOUT_SEC: int = 60
    FRAME_INFERENCE_TIMEOUT_SEC: int = 45
    VIDEO_TOTAL_TIMEOUT_SEC: int = 300

    # Video Job & Temp Settings
    JOB_TTL_SECONDS: int = 900  # 15 minutes
    UPLOAD_DIR: Path = Path("uploads")
    TEMP_CLEANUP_MAX_AGE_HOURS: int = 1

    # GPU & Subprocess Concurrency
    MAX_CONCURRENT_GPU_TASKS: int = 1
    GPU_LOCK_FILE: Path = Path("gpu.lock")

    # Artifact & Checkpoint Paths (Verified from runtime_context & source_snapshot)
    # Lineage V3 (deployed 01/11 by the project owner after R6; rollback = tag final-interim = lineage (b)).
    ROUTER_CHECKPOINT: str = "/home/aiotlab/hoangan/outputs/ROUTER4_V3_20261030/03_router/run_effb0_4domain_V3/best.pt"
    # The calibrator that produced the scores in the LoRA's SFT prompts. The FINAL_CLEAN SFT json is a byte copy
    # of ROUTER4_NATIVE_X2DFD_24K_20260915 (sha 05814535…), whose scores come from router_teacher_v2
    # (median |diff| <= 0.002 vs 0.011-0.047 for calibrators_FINAL_CLEAN.joblib; audit 2026-10-30, AUDIT.md P3).
    # V3: calibrators_V3.joblib produced the V3 SFT prompt scores. Lineage (b): router_teacher_v2/calibrators_train_only.joblib.
    CALIBRATORS_PATH: str = "/home/aiotlab/hoangan/outputs/ROUTER4_V3_20261030/01_calibrators/calibrators_V3.joblib"
    ROUTER4_LORA_DIR: str = "/home/aiotlab/hoangan/outputs/ROUTER4_V3_20261030/06_lora/router4_x2dfd_V3_full30k"
    BASE_LLAVA_DIR: str = "/home/aiotlab/hoangan/projects/X2DFD/weights/base/llava-v1.5-7b"
    # Whether the LoRA's SFT prompts carried "<image>" (i.e. LLaVA actually looks at the face crop).
    # router4_x2dfd_FINAL_CLEAN: False (0/24,000 SFT prompts had the token; audit 2026-10-30).
    # router4_x2dfd_V3_full30k: True (30,000/30,000 SFT prompts start with "<image>\n").
    LORA_PROMPT_HAS_IMAGE: bool = True
    # FAKE when the LLaVA fake probability >= this. Changed only from a DEV-chosen value (FFPP val + DFF val,
    # never test) that lowers dev FPR while recall drops <= 2 points (ROOT_FIX_PLAN R6.4, PREREG §4).
    # R6 (31/10): lineage (b) above -> Youden t_dev 0.74908721 (dev FPR 0.145 -> 0.129, recall 0.764 -> 0.752).
    # V3: t_dev 0.4610168 (dev FPR 0.117 -> 0.124, recall 0.871 -> 0.880); the PREREG rule would keep 0.5, the
    # project owner chose t_dev on 01/11 (REPORT "Sai lệch so với đăng ký trước"). Lineage (b): 0.74908721.
    DECISION_THRESHOLD: float = 0.4610168
    # V7 C1: directory with the extension model files + manifest.json (served at /api/v1/models/<file>).
    ADDON_MODEL_DIR: str = "/home/aiotlab/hoangan/eval_runs/v7/addon_models_student"  # C3(i) student, gate passed
    # V7 B2: three-label display (P0 score unchanged). Thresholds chosen on DEV only
    # (eval_runs/v6/fpr_op/result.json, frame, P0): t_low = largest t with FNR_DEV <= 5 %, t_high = FPR_DEV 5 %.
    # score >= t_high -> FAKE; score < t_low -> REAL; otherwise UNCERTAIN. `verdict` stays binary (DECISION_THRESHOLD).
    THREE_LABEL_ENABLED: bool = True  # B2 rule passed on 8/8 DF40 sets (eval_runs/v7/b2_three_label/decision.json)
    THREE_LABEL_T_LOW: float = 0.11757214
    THREE_LABEL_T_HIGH: float = 0.8976953000000001

    # Python Execution Wrappers (Verified from runtime_clean_v2)
    X2PYTHON_BIN: str = "/home/aiotlab/hoangan/outputs/ROUTER4_FINAL_CLEAN_RETRAIN_20260919/06_crossdata_benchmark/PAPER_FINAL_2CROSS_CDF_DFDCP/runtime_clean_v2/x2python"
    FREQPYTHON_BIN: str = "/home/aiotlab/hoangan/outputs/ROUTER4_FINAL_CLEAN_RETRAIN_20260919/06_crossdata_benchmark/PAPER_FINAL_2CROSS_CDF_DFDCP/runtime_clean_v2/freqpython"
    TEXPYTHON_BIN: str = "/home/aiotlab/hoangan/outputs/ROUTER4_FINAL_CLEAN_RETRAIN_20260919/06_crossdata_benchmark/PAPER_FINAL_2CROSS_CDF_DFDCP/runtime_clean_v2/texpython"

    # LIVE research source roots
    X2DFD_PROJECT_ROOT: str = "/home/aiotlab/hoangan/projects/X2DFD"
    DFFREQ_PROJECT_ROOT: str = "/home/aiotlab/hoangan/projects/DFFreq-main"
    TEXTURE_PROJECT_ROOT: str = "/home/aiotlab/hoangan/projects/Global_Texture_Enhancement_for_Fake_Face_Detection_in_the-Wild/stylegan-ffhq"
    ROUTER8_WRAPPER_ROOT: str = "/home/aiotlab/hoangan/router8_x2crop"

    # Public GPU endpoint used ONLY by the Render same-origin proxy.
    # Quick tunnel URL changes on every server reboot (19/12: new URL); the env var GPU_API_ORIGIN wins over this default.
    GPU_API_ORIGIN: str = 'https://yukon-promotional-uniform-walking.trycloudflare.com'
    # V7 A2 fix 3: let the frontend call GPU_API_ORIGIN directly (GET /gpu-api/origin); off ⇒ always via Render.
    GPU_DIRECT_ENABLED: bool = True
    # CORS on the GPU server: only the Render site, local dev and the browser extension (V7 A2 fix 3).
    CORS_ALLOW_ORIGINS: str = "https://safevision-vhsu.onrender.com,http://localhost:5173,http://127.0.0.1:5173"
    CORS_ALLOW_ORIGIN_REGEX: str = r"^chrome-extension://[a-p]{32}$"

    # First load of large expert/MLLM checkpoints can be slow.
    EXPERT_INFERENCE_TIMEOUT_SEC: int = 600

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
