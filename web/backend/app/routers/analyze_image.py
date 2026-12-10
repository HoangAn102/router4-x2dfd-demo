import uuid
from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile, status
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


@router.post(
    "/image",
    response_model=ImageAnalyzeResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    }
)
async def analyze_image_endpoint(file: UploadFile = File(...)):
    """Analyze a single uploaded image through Router4 and the X²-DFD pipeline."""
    request_id = str(uuid.uuid4())
    logger.info(f"Received image analysis request: {request_id} (filename={file.filename})")

    async with isolated_temp_workspace(prefix=f"img_{request_id[:8]}") as workspace:
        raw_name = file.filename or "upload.jpg"
        safe_name = Path(raw_name).name

        if safe_name in {"", ".", ".."}:
            safe_name = "upload.jpg"

        file_path = workspace / safe_name

        # Stream save file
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

        # Validation stage
        try:
            file_path, final_width, final_height = MediaValidator.prepare_image_file(
                file_path
            )

            logger.info(
                "Prepared image %s for inference: %dx%d",
                request_id,
                final_width,
                final_height,
            )

            inference_path = file_path
            face_detector = None

            if settings.FACE_CROP_ENABLED:
                inference_path, face_detector = FaceCropper.crop_face_file_with_detector(
                    file_path,
                    file_path.with_name(file_path.stem + ".face.png"),
                )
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
