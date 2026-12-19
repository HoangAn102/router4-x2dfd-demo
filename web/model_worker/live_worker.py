import asyncio
import shutil
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from web.backend.app.config import settings
from web.backend.app.schemas.common import ReadinessComponent
from web.backend.app.schemas.image import (
    ExpertResult,
    FinalResult,
    ImageAnalyzeResponse,
    RouterResult,
)
from web.backend.app.schemas.video import FrameResult, VideoFinalResult
from web.backend.app.services.reliability import assess_reliability
from web.backend.app.services.video_aggregator import VideoAggregator
from web.backend.app.utils.gpu_lock import GpuLock
from web.backend.app.utils.logger import logger
from .base import BaseModelWorker
from .explanation_store import STORE as EXPLANATIONS
from .expert_client import ExpertClient
from .router_client import RouterClient
from .x2dfd_client import ExplanationPreempted, X2DFDClient


class LiveModelWorker(BaseModelWorker):
    """Production live model worker coordinating Router4, 4 Experts, Calibrators, and X²-DFD."""

    # V7 speed: a verdict request never waits behind a background explanation (EXPLANATION_PREEMPT).
    # Class defaults so instances built without __init__ (tests) also work.
    _verdicts_waiting = 0
    _explain_cancel: Optional[Path] = None

    def __init__(self):
        self.router_client = RouterClient()
        self.expert_client = ExpertClient()
        self.x2dfd_client = X2DFDClient()
        self.aggregator = VideoAggregator()

    def _should_release_x2dfd_for_experts(self) -> bool:
        """
        Keep X2DFD resident on large-memory GPUs.

        A40 48GB has enough headroom for the persistent LLaVA/LoRA
        plus the project's selected forensic experts in the current
        single-request design.

        Smaller GPUs retain the conservative release behavior.
        """
        try:
            import torch

            if not torch.cuda.is_available():
                return True

            total_gb = (
                torch.cuda.get_device_properties(0).total_memory
                / (1024 ** 3)
            )

            release = total_gb < 40.0

            logger.info(
                "GPU memory %.1f GB -> X2DFD %s before expert stage",
                total_gb,
                "RELEASE" if release else "KEEP-WARM",
            )

            return release

        except Exception:
            return True


    def check_readiness(self) -> Dict[str, ReadinessComponent]:
        """Check presence and readiness of physical artifacts on research server."""
        components = {}
        from web.backend.app.services import dlib_face_backend as dfb
        try:
            if settings.FACE_CROP_ENABLED:
                selected_backend = dfb.backend()
                crop_ready, crop_details = True, f"Backend: {selected_backend}"
            else:
                crop_ready, crop_details = False, "FACE_CROP_ENABLED=false; training crop disabled"
        except dfb.FaceCropBackendUnavailable as exc:
            crop_ready, crop_details = False, str(exc)
        components["face_cropper"] = ReadinessComponent(
            name="Face cropper", ready=crop_ready, details=crop_details
        )

        components["router_checkpoint"] = ReadinessComponent(
            name="Router4 Checkpoint (best.pt)",
            ready=Path(settings.ROUTER_CHECKPOINT).exists(),
            details=f"Path: {settings.ROUTER_CHECKPOINT}"
        )
        components["calibrators"] = ReadinessComponent(
            name="Teacher Calibrators (.joblib)",
            ready=Path(settings.CALIBRATORS_PATH).exists(),
            details=f"Path: {settings.CALIBRATORS_PATH}"
        )
        components["router4_lora"] = ReadinessComponent(
            name="Router4-aware LoRA Adapter",
            ready=Path(settings.ROUTER4_LORA_DIR).exists(),
            details=f"Path: {settings.ROUTER4_LORA_DIR}"
        )
        components["base_llava"] = ReadinessComponent(
            name="Base LLaVA-v1.5-7B Weights",
            ready=Path(settings.BASE_LLAVA_DIR).exists(),
            details=f"Path: {settings.BASE_LLAVA_DIR}"
        )
        components["x2python"] = ReadinessComponent(
            name="X²-DFD Python Runtime",
            ready=Path(settings.X2PYTHON_BIN).exists(),
            details=f"Path: {settings.X2PYTHON_BIN}"
        )

        return components

    def _preempt_explanation(self):
        """V7 speed: ask a running background explanation to stop (it is regenerated later, same text)."""
        if settings.EXPLANATION_PREEMPT and self._explain_cancel is not None:
            try:
                self._explain_cancel.touch()
                logger.info("Verdict waiting: preempting background explanation.")
            except OSError as exc:
                logger.warning("Explanation preempt failed: %s", exc)

    class _VerdictTurn:
        """Count a waiting verdict and preempt explanations while it waits for the GPU lock."""

        def __init__(self, worker):
            self.worker, self.lock, self.wait_ms = worker, GpuLock(), 0.0

        async def __aenter__(self):
            w = self.worker
            w._verdicts_waiting += 1
            t = time.time()
            try:
                w._preempt_explanation()
                await self.lock.__aenter__()
            finally:
                w._verdicts_waiting -= 1
            self.wait_ms = (time.time() - t) * 1000
            return self

        async def __aexit__(self, *exc):
            return await self.lock.__aexit__(*exc)

    async def analyze_image(self, image_path: Path, request_id: str) -> ImageAnalyzeResponse:
        t0 = time.time()
        logger.info(f"Starting live image analysis pipeline for {request_id} ({image_path.name})")

        async with self._VerdictTurn(self) as turn:
            # Step 1: Router4 classifies image into 1 of 4 experts
            t_route_0 = time.time()
            selected_expert, selected_alias, router_conf, margin = self.router_client.route_image(image_path)
            t_route = (time.time() - t_route_0) * 1000

            # Step 2: selected expert.
            #
            # Release persistent X2DFD before loading a forensic expert
            # to avoid unnecessary simultaneous VRAM residency.
            if self._should_release_x2dfd_for_experts():
                await self.x2dfd_client.stop_worker()
            t_exp_0 = time.time()
            raw_score, calibrated_score = await self.expert_client.compute_expert_score(selected_expert, image_path)
            t_exp = (time.time() - t_exp_0) * 1000

            # Step 3: WFS prompt constructed & X²-DFD LLaVA + LoRA infers continuous score
            t_mllm_0 = time.time()
            explain_async = settings.EXPLANATION_ASYNC
            final_result = await self.x2dfd_client.infer(
                image_path, selected_alias, calibrated_score, include_explanation=not explain_async
            )
            t_mllm = (time.time() - t_mllm_0) * 1000

        total_ms = (time.time() - t0) * 1000
        if explain_async:
            self._schedule_explanation(request_id, image_path, selected_alias, calibrated_score, final_result.verdict)

        response = ImageAnalyzeResponse(
            request_id=request_id,
            status="ok",
            media_type="image",
            router=RouterResult(
                selected_expert=selected_expert,
                selected_alias=selected_alias,  # type: ignore
                router_confidence=router_conf,
                margin=margin,
            ),
            expert=ExpertResult(
                name=selected_expert,
                raw_score=raw_score,
                calibrated_score=calibrated_score,
                score_direction="fake_probability",
            ),
            final=final_result,
            reliability=assess_reliability(router_conf, calibrated_score, final_result.on_template),
            timing_ms={
                "gpu_queue": round(turn.wait_ms, 2),
                "routing": round(t_route, 2),
                "expert_inference": round(t_exp, 2),
                "x2dfd_inference": round(t_mllm, 2),
                "total": round(total_ms, 2),
                **(
                    {"calibration": round(self.expert_client.last_calibration_ms, 3)}
                    if getattr(self.expert_client, "last_calibration_ms", None) is not None
                    else {}
                ),
            },
            provenance={
                "mode": "live_server",
                "router_checkpoint": Path(settings.ROUTER_CHECKPOINT).name,
                "lora_adapter": Path(settings.ROUTER4_LORA_DIR).name,
                "calibrators": Path(settings.CALIBRATORS_PATH).name,
                "llava_uses_image": str(settings.LORA_PROMPT_HAS_IMAGE).lower(),
                "router_policy": settings.ROUTER_FALLBACK_POLICY,
                "router_fallback_applied": str(
                    bool((getattr(self.router_client, "last_route_diagnostics", None) or {}).get("fallback_applied"))
                ).lower(),
            }
        )
        if explain_async:
            response.provenance["explanation_status"] = "pending"
        return response


    def _schedule_explanation(self, request_id, image_path, selected_alias, calibrated_score, verdict):
        """V5 option C: copy the cropped image out of the request workspace (deleted when the request returns),
        mark the explanation pending and generate it in the background under the same GPU lock."""
        tmp = Path(tempfile.mkdtemp(prefix=f"safevision_explain_{request_id[:8]}_"))
        copy = tmp / Path(image_path).name
        shutil.copy2(image_path, copy)
        EXPLANATIONS.set_pending(request_id, verdict)
        task = asyncio.get_running_loop().create_task(
            self._explain_later(request_id, copy, selected_alias, calibrated_score, verdict)
        )
        self._explain_tasks = getattr(self, "_explain_tasks", set())
        self._explain_tasks.add(task)
        task.add_done_callback(self._explain_tasks.discard)

    async def _explain_later(self, request_id, image_path, selected_alias, calibrated_score, verdict):
        try:
            on_partial = None
            if settings.EXPLANATION_STREAM:
                shown = [""]

                def on_partial(text):
                    # A regenerated (previously preempted) explanation restarts from the first token: only show
                    # text longer than what the viewer already has (greedy decoding ⇒ same prefix).
                    if len(text) > len(shown[0]):
                        shown[0] = text
                        EXPLANATIONS.set_partial(request_id, verdict, text)
            preemptible = settings.EXPLANATION_STREAM and settings.EXPLANATION_PREEMPT
            cancel = Path(image_path).parent / "cancel"
            attempt = 0
            while True:
                last = attempt >= settings.EXPLANATION_PREEMPT_MAX_RETRIES
                async with GpuLock():
                    if preemptible and not last and self._verdicts_waiting > 0:
                        attempt += 1  # a verdict queued behind us: let it go first
                        continue
                    cancel.unlink(missing_ok=True)
                    use_cancel = preemptible and not last
                    self._explain_cancel = cancel if use_cancel else None
                    try:
                        explanation, consistent = await self.x2dfd_client.explain(
                            image_path, selected_alias, calibrated_score, verdict, on_partial=on_partial,
                            **({"cancel_file": cancel} if use_cancel else {}),
                        )
                        break
                    except ExplanationPreempted:
                        attempt += 1
                        logger.info("Explanation %s preempted (attempt %d); regenerating later", request_id, attempt)
                    finally:
                        self._explain_cancel = None
                await asyncio.sleep(0)  # let the waiting verdict take the lock (asyncio.Lock is FIFO)
            if explanation is None:
                EXPLANATIONS.set_failed(request_id, verdict, "explanation unavailable")
            else:
                EXPLANATIONS.set_ready(request_id, verdict, explanation, consistent)
        except Exception as exc:  # never propagates: the verdict was already returned
            logger.warning("Background explanation failed for %s: %s", request_id, exc)
            EXPLANATIONS.set_failed(request_id, verdict, f"{type(exc).__name__}: {exc}")
        finally:
            shutil.rmtree(Path(image_path).parent, ignore_errors=True)

    async def analyze_video_batch(
        self,
        extracted_data: List[dict],
        progress_callback: Optional[
            Callable[[int, int, str], None]
        ] = None,
    ) -> List[FrameResult]:

        """
        Optimized but scientifically equivalent per-frame video path.

        Every frame still performs:
          Router4 -> selected expert -> calibration -> X2DFD.

        Optimization only:
          - Router4 stays loaded.
          - Frames selecting the same expert are batched.
          - X2DFD/LLaVA loads once for the X2DFD frame stage.
        """

        if not extracted_data:
            return []

        async with self._VerdictTurn(self):

            total = len(extracted_data)

            routed = []

            groups = {
                "blending": [],
                "diffusion": [],
                "frequency": [],
                "texture": [],
            }


            # ----------------------------------------------
            # A. Independent Router4 decision per frame.
            # ----------------------------------------------

            for pos, item in enumerate(
                extracted_data
            ):

                path = (
                    Path(item["frame_path"])
                    .expanduser()
                    .resolve(strict=True)
                )

                (
                    expert,
                    alias,
                    router_conf,
                    router_margin,
                ) = self.router_client.route_image(
                    path
                )

                routed.append(
                    {
                        "item": item,
                        "path": path,
                        "expert": expert,
                        "alias": alias,
                        "router_confidence":
                            router_conf,
                        "router_margin":
                            router_margin,
                    }
                )

                groups[expert].append(
                    path
                )

                if progress_callback:
                    progress_callback(
                        pos + 1,
                        total,
                        "routing_frames",
                    )


            # Ensure forensic expert batches get maximum free VRAM.
            if self._should_release_x2dfd_for_experts():
                await self.x2dfd_client.stop_worker()
            # ----------------------------------------------
            # B. Batch only computationally.
            #    Scores remain one-per-frame.
            # ----------------------------------------------

            scores = {}

            active_groups = [
                (expert, groups[expert])
                for expert in (
                    "blending",
                    "diffusion",
                    "frequency",
                    "texture",
                )
                if groups[expert]
            ]

            for expert_pos, (expert, paths) in enumerate(
                active_groups,
                start=1,
            ):

                if progress_callback:
                    progress_callback(
                        expert_pos,
                        len(active_groups),
                        "scoring_experts",
                    )

                batch = (
                    await self.expert_client
                    .compute_expert_scores_batch(
                        expert,
                        paths,
                    )
                )

                scores.update(batch)


            # ----------------------------------------------
            # C. Independent X2DFD decision per frame.
            #    First frame loads LLaVA+LoRA.
            #    Remaining frames reuse cached model.
            # ----------------------------------------------

            frames = []

            if progress_callback:
                progress_callback(
                    0,
                    total,
                    "loading_x2dfd",
                )

            for pos, row in enumerate(
                routed
            ):

                key = str(
                    row["path"]
                )

                if key not in scores:
                    raise RuntimeError(
                        f"Missing expert score: {key}"
                    )

                _, calibrated = scores[key]

                final_result = (
                    await self.x2dfd_client.infer(
                        row["path"],
                        row["alias"],
                        calibrated,
                        include_explanation=False,
                    )
                )

                item = row["item"]

                frames.append(
                    FrameResult(
                        frame_index=
                            item["frame_index"],

                        timestamp_seconds=
                            item["timestamp_seconds"],

                        selected_expert=
                            row["expert"],

                        expert_score=
                            calibrated,

                        final_frame_score=
                            final_result.continuous_score,

                        verdict=
                            final_result.verdict,

                        thumbnail_b64=
                            item.get("thumbnail_b64"),

                        reliability=assess_reliability(
                            row["router_confidence"],
                            calibrated,
                            final_result.on_template,
                        ),
                    )
                )

                if progress_callback:
                    progress_callback(
                        pos + 1,
                        total,
                        "analyzing_frames",
                    )

            return frames


    async def analyze_video_frame(
        self, frame_path: Path, frame_idx: int, timestamp: float
    ) -> FrameResult:
        """Run single-frame through the complete Router -> Expert -> Calibrator -> X²-DFD pipeline."""
        async with self._VerdictTurn(self):
            selected_expert, selected_alias, router_conf, _ = self.router_client.route_image(frame_path)
            raw_score, calibrated_score = await self.expert_client.compute_expert_score(selected_expert, frame_path)
            final_result = await self.x2dfd_client.infer(
                frame_path,
                selected_alias,
                calibrated_score,
                include_explanation=False,
            )

        return FrameResult(
            frame_index=frame_idx,
            timestamp_seconds=timestamp,
            selected_expert=selected_expert,
            expert_score=calibrated_score,
            final_frame_score=final_result.continuous_score,
            verdict=final_result.verdict,
            thumbnail_b64=None,
            reliability=assess_reliability(router_conf, calibrated_score, final_result.on_template),
        )

    def aggregate_video(
        self, frames: List[FrameResult]
    ) -> Tuple[Optional[VideoFinalResult], Optional[str], Optional[str]]:
        """Delegate video-level aggregation to the verified aggregator service."""
        return self.aggregator.aggregate(frames)
