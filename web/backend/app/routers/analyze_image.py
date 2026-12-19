import time
import uuid
from pathlib import Path
from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import JSONResponse
from ..config import settings
from ..schemas.common import ErrorDetail, ErrorResponse
from ..schemas.image import ImageAnalyzeResponse
from ..services.face_cropper import NO_FACE_DETECTED_CODE, FaceCropper
from ..services.file_manager import isolated_temp_workspace
from ..services.media_validator import MediaValidationError, MediaValidator
from ..utils.logger import logger
from web.model_worker.worker_factory import get_model_worker

router = APIRouter(prefix="/api/v1/analyze", tags=["Image Analysis"])


def _is_timeout(exc: Exception) -> bool:
    """Expert subprocess or persistent X2DFD worker exceeded its time budget."""
    from ..utils.subprocess_runner import SubprocessTimeoutError

    return isinstance(exc, (SubprocessTimeoutError, TimeoutError)) or "timed out" in str(exc)


_TIMING_KEYS = (  # Server-Timing metric name <- timing_ms key of the model worker
    ("queue", "gpu_queue"),
    ("router", "routing"),
    ("expert", "expert_inference"),
    ("calib", "calibration"),
    ("llava", "x2dfd_inference"),
)


def server_timing_value(stage_ms, worker_timing, server_total_ms, edge=None):
    """Build a Server-Timing header value (durations in ms)."""
    parts = [f"{k};dur={stage_ms[k]:.1f}" for k in ("save", "decode", "face") if k in stage_ms]
    for name, key in _TIMING_KEYS:
        if key in (worker_timing or {}):
            parts.append(f"{name};dur={float(worker_timing[key]):.1f}")
    parts.append(f"server;dur={server_total_ms:.1f}")
    if edge:
        parts.append(f'edge;desc="{edge}"')
    return ", ".join(parts)


def _attach_server_timing(request, response, request_id, stage_ms, result, t_req):
    try:
        server_ms = (time.perf_counter() - t_req) * 1000
        for k in ("save", "decode", "face"):
            if k in stage_ms:
                result.timing_ms[k] = round(stage_ms[k], 2)
        result.timing_ms["server_total"] = round(server_ms, 2)
        # Cloudflare colo where the request entered the tunnel (e.g. "SIN"); only the 3-letter code, no IP.
        ray = request.headers.get("cf-ray", "")
        edge = ray.rsplit("-", 1)[-1] if "-" in ray else None
        if edge and not (edge.isalpha() and len(edge) <= 4):
            edge = None
        response.headers["Server-Timing"] = server_timing_value(stage_ms, result.timing_ms, server_ms, edge)
        response.headers["Timing-Allow-Origin"] = "*"
        logger.info("timing %s edge=%s %s", request_id, edge, response.headers["Server-Timing"])
    except Exception as exc:  # timing must never break a response
        logger.warning("Server-Timing failed for %s: %s", request_id, exc)


@router.post(
    "/image",
    response_model=ImageAnalyzeResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    }
)
async def analyze_image_endpoint(request: Request, response: Response, file: UploadFile = File(...)):
    """Analyze a single uploaded image through Router4 and the X²-DFD pipeline."""
    request_id = str(uuid.uuid4())
    stage_ms = {}  # V7 A1: per-stage server timing (Server-Timing header + timing_ms)
    t_req = time.perf_counter()
    logger.info(f"Received image analysis request: {request_id} (filename={file.filename})")

    async with isolated_temp_workspace(prefix=f"img_{request_id[:8]}") as workspace:
        raw_name = file.filename or "upload.jpg"
        safe_name = Path(raw_name).name

        if safe_name in {"", ".", ".."}:
            safe_name = "upload.jpg"

        file_path = workspace / safe_name

        # Stream save file
        t_stage = time.perf_counter()
        try:
            with open(file_path, "wb") as buffer:
                while chunk := await file.read(1024 * 1024):  # 1MB chunks
                    buffer.write(chunk)
        except Exception as e:
            logger.error(f"Error saving uploaded file {request_id}: {e}")
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content=ErrorResponse(
                    request_id=request_id,
                    error=ErrorDetail(
                        code="FILE_SAVE_ERROR",
                        stage="upload_storage",
                        message="Failed to write uploaded file to temporary workspace.",
                        details=str(e),
                    )
                ).model_dump()
            )

        stage_ms["save"] = (time.perf_counter() - t_stage) * 1000

        # Validation stage
        try:
            t_stage = time.perf_counter()
            file_path, final_width, final_height = MediaValidator.prepare_image_file(
                file_path
            )
            stage_ms["decode"] = (time.perf_counter() - t_stage) * 1000

            logger.info(
                "Prepared image %s for inference: %dx%d",
                request_id,
                final_width,
                final_height,
            )

            inference_path = file_path
            face_detector = None

            if settings.FACE_CROP_ENABLED:
                t_stage = time.perf_counter()
                inference_path, face_detector = FaceCropper.crop_face_file_with_detector(
                    file_path,
                    file_path.with_name(file_path.stem + ".face.png"),
                )
                stage_ms["face"] = (time.perf_counter() - t_stage) * 1000
        except MediaValidationError as mve:
            logger.warning(f"Media validation failed for {request_id}: {mve.code} - {mve.message}")
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=ErrorResponse(
                    request_id=request_id,
                    error=ErrorDetail(
                        code=mve.code,
                        stage=(
                            "face_detection"
                            if mve.code == NO_FACE_DETECTED_CODE
                            else "media_validation"
                        ),
                        message=mve.message,
                    )
                ).model_dump()
            )
        except Exception as e:
            logger.error(f"Face crop failed for {request_id}: {e}", exc_info=True)
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content=ErrorResponse(
                    request_id=request_id,
                    error=ErrorDetail(
                        code=getattr(e, "code", "FACE_CROP_FAILED"),
                        stage="face_detection",
                        message="Lỗi ở bước phát hiện/cắt khuôn mặt.",
                        details=str(e),
                    )
                ).model_dump()
            )

        # Model Inference stage
        try:
            worker = get_model_worker()
            result = await worker.analyze_image(inference_path, request_id)
            result.provenance["face_crop"] = FaceCropper.provenance_tag(face_detector)
            _attach_server_timing(request, response, request_id, stage_ms, result, t_req)
            return result
        except Exception as e:
            logger.error(f"Inference pipeline failed for {request_id}: {e}", exc_info=True)
            timed_out = _is_timeout(e)
            return JSONResponse(
                status_code=(
                    status.HTTP_504_GATEWAY_TIMEOUT
                    if timed_out
                    else status.HTTP_500_INTERNAL_SERVER_ERROR
                ),
                content=ErrorResponse(
                    request_id=request_id,
                    error=ErrorDetail(
                        code="INFERENCE_TIMEOUT" if timed_out else "INFERENCE_FAILED",
                        stage="model_pipeline",
                        message=(
                            "Máy chủ mô hình phản hồi quá thời gian. Vui lòng thử lại sau ít phút."
                            if timed_out
                            else "Lỗi khi chạy mô hình phát hiện deepfake. Vui lòng thử lại."
                        ),
                        details=f"{type(e).__name__}: {e}",
                    )
                ).model_dump()
            )


@router.get("/explanation/{request_id}")
async def get_explanation(request_id: str):
    """V5 option C (EXPLANATION_ASYNC=true): background explanation of an image request.

    status: pending | ready | failed. 404 when the flag is off, the id is unknown, or the entry expired.
    """
    from web.model_worker.explanation_store import STORE

    item = STORE.get(request_id) if settings.EXPLANATION_ASYNC else None
    if item is None:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content=ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="EXPLANATION_NOT_FOUND",
                    stage="explanation",
                    message="Không có lời giải thích cho yêu cầu này (hết hạn hoặc chế độ giải thích sau đang tắt).",
                ),
            ).model_dump(),
        )
    return {"request_id": request_id, **item}
