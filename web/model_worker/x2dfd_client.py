import asyncio
import json
import math
import os
import re

from pathlib import Path
from typing import Any, Optional, Tuple

from web.backend.app.config import settings
from web.backend.app.schemas.image import FinalResult
from web.backend.app.utils.logger import logger



class ExplanationPreempted(Exception):
    """V7 speed: the explanation was stopped because a verdict request was waiting for the GPU (caller retries)."""


def three_label_fields(score):
    """V7 B2: display-only three-label verdict for a P0 score (empty when the flag is off)."""
    if not settings.THREE_LABEL_ENABLED:
        return {}
    lo, hi = settings.THREE_LABEL_T_LOW, settings.THREE_LABEL_T_HIGH
    v3 = "FAKE" if score >= hi else ("REAL" if score < lo else "UNCERTAIN")
    return {"verdict_3": v3, "three_label_thresholds": {"t_low": lo, "t_high": hi}}

class FinalScoreUnavailableError(Exception):
    pass


class X2DFDClient:

    # Classification follows the short X2DFD score path.
    SCORE_MAX_NEW_TOKENS = 4

    # Original X2DFD single_image_infer() default.
    ORIGINAL_EXPLANATION_MAX_NEW_TOKENS = 512

    def __init__(
        self,
        lora_dir: str = "",
        base_model: str = "",
    ):

        self.lora_dir = (
            lora_dir
            or settings.ROUTER4_LORA_DIR
        )

        self.base_model = (
            base_model
            or settings.BASE_LLAVA_DIR
        )

        self._proc = None
        self._request_lock = asyncio.Lock()


    @staticmethod
    def build_wfs_prompt(
        selected_alias: str,
        calibrated_score: float,
    ) -> str:

        # Byte-identical to the human turn of every sample in
        # 04_sft/router4_x2dfd_FINAL_CLEAN_SFT.json (leading "\n", no "<image>",
        # lowercase alias, 3 decimals); x2dfd_worker_cli wraps it in conv "v1".
        # LoRA V3 (SFT with the X2DFD author's "<image>\n" prefix): LORA_PROMPT_HAS_IMAGE=true.
        return (
            ("<image>" if settings.LORA_PROMPT_HAS_IMAGE else "")
            + "\nIs this image real or fake? "
            f"And the {selected_alias.lower()} score is "
            f"{calibrated_score:.3f}."
        )


    @staticmethod
    def explanation_label(text: Optional[str]) -> Optional[str]:
        """REAL/FAKE stated in the explanation's first sentence ("This image is real. ..."), else None.

        Used only to flag an explanation that contradicts the score verdict; the text itself is never changed.
        """
        if not text:
            return None
        first = re.split(r"(?<=[.!?])\s|\n", text.strip(), maxsplit=1)[0]
        found = {w.upper() for w in re.findall(r"\b(real|fake)\b", first, flags=re.IGNORECASE)}
        return found.pop() if len(found) == 1 else None

    @staticmethod
    def validate_scores(
        real_score: Any,
        fake_score: Any,
    ) -> Tuple[float, float]:

        if (
            isinstance(real_score, bool)
            or isinstance(fake_score, bool)
        ):
            raise FinalScoreUnavailableError(
                "REAL/FAKE score cannot be bool"
            )

        if not isinstance(
            real_score,
            (int, float),
        ) or not isinstance(
            fake_score,
            (int, float),
        ):
            raise FinalScoreUnavailableError(
                "REAL/FAKE score missing/non-numeric"
            )

        real = float(real_score)
        fake = float(fake_score)

        if not (
            math.isfinite(real)
            and math.isfinite(fake)
        ):
            raise FinalScoreUnavailableError(
                "Non-finite final score"
            )

        if not (
            0 <= real <= 1
            and 0 <= fake <= 1
        ):
            raise FinalScoreUnavailableError(
                "Final score outside [0,1]"
            )

        if abs(real + fake - 1.0) > 1e-4:
            raise FinalScoreUnavailableError(
                "REAL/FAKE pair not normalized"
            )

        return real, fake




    async def stop_worker(self):

        proc = self._proc
        self._proc = None

        if proc is None:
            return

        if proc.returncode is None:

            try:
                proc.terminate()

                await asyncio.wait_for(
                    proc.wait(),
                    timeout=5,
                )

            except Exception:

                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass


    async def _ensure_worker(self):

        if (
            self._proc is not None
            and self._proc.returncode is None
        ):
            return

        runtime = Path(
            settings.X2PYTHON_BIN
        )

        if not runtime.exists():
            raise FinalScoreUnavailableError(
                "X2DFD runtime missing"
            )

        if not Path(
            self.lora_dir
        ).exists():
            raise FinalScoreUnavailableError(
                "Router-aware LoRA missing"
            )

        if not Path(
            self.base_model
        ).exists():
            raise FinalScoreUnavailableError(
                "Base LLaVA missing"
            )

        worker_script = (
            Path(__file__)
            .resolve()
            .parent
            / "x2dfd_worker_cli.py"
        )

        env = dict(os.environ)

        env["PYTHONPATH"] = (
            settings.X2DFD_PROJECT_ROOT
        )

        env["X2DFD_PROJECT_ROOT"] = (
            settings.X2DFD_PROJECT_ROOT
        )

        logger.info(
            "Starting persistent X2DFD worker"
        )

        self._proc = (
            await asyncio.create_subprocess_exec(
                settings.X2PYTHON_BIN,

                str(worker_script),

                "--server",

                "--lora-dir",
                self.lora_dir,

                "--base-model",
                self.base_model,

                "--max-new-tokens",
                str(self.SCORE_MAX_NEW_TOKENS),

                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,

                # inherited by Uvicorn -> backend logfile
                stderr=None,

                cwd=settings.X2DFD_PROJECT_ROOT,
                env=env,
            )
        )


    async def _request(
        self,
        payload: dict,
        on_partial=None,
    ) -> dict:

        async with self._request_lock:

            for attempt in range(2):

                fresh = self._proc is None or self._proc.returncode is not None
                await self._ensure_worker()

                proc = self._proc

                # The first request after a (re)start also pays for loading LLaVA + LoRA
                # (60 s was not enough on a busy GPU and the kill-on-timeout restarted the load).
                timeout = (
                    settings.EXPERT_INFERENCE_TIMEOUT_SEC
                    if fresh
                    else settings.IMAGE_INFERENCE_TIMEOUT_SEC
                )

                try:

                    if (
                        proc.stdin is None
                        or proc.stdout is None
                    ):
                        raise RuntimeError(
                            "X2DFD worker pipes unavailable"
                        )

                    wire = (
                        json.dumps(
                            payload,
                            ensure_ascii=False,
                        )
                        + "\n"
                    ).encode()

                    proc.stdin.write(wire)
                    await proc.stdin.drain()

                    while True:
                        raw = await asyncio.wait_for(
                            proc.stdout.readline(),
                            timeout=timeout,
                        )

                        if not raw:
                            raise BrokenPipeError(
                                "X2DFD worker closed stdout"
                            )

                        msg = json.loads(
                            raw.decode("utf-8")
                        )
                        # V6 streaming: {"partial": ...} lines precede the final response line.
                        if "partial" in msg and "mode" not in msg:
                            if on_partial is not None:
                                try:
                                    on_partial(msg["partial"])
                                except Exception as exc:  # display only
                                    logger.warning("partial explanation callback failed: %s", exc)
                            continue
                        return msg

                except (
                    BrokenPipeError,
                    ConnectionResetError,
                ):

                    await self.stop_worker()

                    if attempt == 1:
                        raise

                except asyncio.TimeoutError:

                    await self.stop_worker()

                    raise FinalScoreUnavailableError(
                        "X2DFD persistent worker timed out"
                    )

            raise FinalScoreUnavailableError(
                "X2DFD persistent worker unavailable"
            )


    async def explain(
        self,
        image_path: Path,
        selected_alias: str,
        calibrated_score: float,
        verdict: str,
        on_partial=None,
        cancel_file=None,
    ):
        """Original X2DFD explanation (greedy, same prompt as the score) + R7 consistency flag vs `verdict`.

        Returned exactly as single_image_infer() produces it; the web layer does not modify the model's text.
        Never raises: the explanation is optional presentation, the detector score stays valid.
        """

        image_path = Path(image_path).expanduser().resolve(strict=True)
        prompt = self.build_wfs_prompt(selected_alias, calibrated_score)
        explanation = None
        preempted = False
        try:
            stream = on_partial is not None
            payload = {
                "mode": "explain_stream" if stream else "explain",
                "image": str(image_path),
                "prompt": prompt,
                "lora_dir": self.lora_dir,
                "base_model": self.base_model,
                "max_new_tokens": self.ORIGINAL_EXPLANATION_MAX_NEW_TOKENS,
            }
            if stream and cancel_file:
                payload["cancel_file"] = str(cancel_file)  # V7 speed: preemptible by a waiting verdict
            # Non-streaming call is byte-identical to V5 (same payload, same _request signature).
            exp_response = await (self._request(payload, on_partial=on_partial) if stream else self._request(payload))
            if exp_response.get("cancelled"):
                preempted = True
            elif exp_response.get("ok"):
                # NO post-processing.
                explanation = exp_response.get("answer")
            else:
                logger.warning("Original X2DFD explanation failed: %s", exp_response.get("error", "unknown"))
        except Exception as exc:
            logger.warning("Original X2DFD explanation unavailable: %s", exc)

        if preempted:
            raise ExplanationPreempted(str(cancel_file))

        # R7: the verdict always comes from the score; a contradicting explanation is only flagged (FE note).
        exp_label = self.explanation_label(explanation)
        explanation_consistent = None if exp_label is None else exp_label == verdict
        if explanation_consistent is False:
            logger.warning("X2DFD explanation says %s, score verdict %s", exp_label, verdict)
        return explanation, explanation_consistent

    async def infer(
        self,
        image_path: Path,
        selected_alias: str,
        calibrated_score: float,
        *,
        include_explanation: bool = True,
    ) -> FinalResult:

        image_path = (
            Path(image_path)
            .expanduser()
            .resolve(strict=True)
        )

        if not image_path.is_file():
            raise FinalScoreUnavailableError(
                f"Input image missing: {image_path}"
            )

        prompt = self.build_wfs_prompt(
            selected_alias,
            calibrated_score,
        )

        # ----------------------------------------------------
        # A. SCIENTIFIC SCORE
        # ----------------------------------------------------

        response = await self._request(
            {
                "mode": "score",
                "image": str(image_path),
                "prompt": prompt,
                "lora_dir": self.lora_dir,
                "base_model": self.base_model,
                "max_new_tokens":
                    self.SCORE_MAX_NEW_TOKENS,
            }
        )

        if not response.get("ok"):

            raise FinalScoreUnavailableError(
                "X2DFD score worker failed: "
                f"{response.get('error_type', 'Error')}: "
                f"{response.get('error', 'unknown')}"
            )

        real, fake = self.validate_scores(
            response.get("real_score"),
            response.get("fake_score"),
        )

        # Older workers did not report it; their read-out required an on-template answer.
        on_template = response.get("on_template") is not False
        if not on_template:
            logger.warning("X2DFD answer off-template; teacher-forced label-slot score used (fake=%.6f)", fake)

        verdict = (
            "FAKE"
            if fake >= settings.DECISION_THRESHOLD
            else "REAL"
        )


        # ----------------------------------------------------
        # B. ORIGINAL X2DFD EXPLANATION
        #
        # Returned exactly as single_image_infer() produces it.
        # Web layer does not modify the model's text.
        # ----------------------------------------------------

        explanation, explanation_consistent = None, None
        if include_explanation:
            explanation, explanation_consistent = await self.explain(
                image_path, selected_alias, calibrated_score, verdict
            )

        logger.info(
            "FINAL X2DFD: "
            "real=%.8f fake=%.8f verdict=%s",
            real,
            fake,
            verdict,
        )

        return FinalResult(
            verdict=verdict,

            fake_probability=fake,
            real_probability=real,

            continuous_score=fake,
            decision_threshold=settings.DECISION_THRESHOLD,
            on_template=on_template,

            explanation=explanation,
            explanation_consistent=explanation_consistent,
            **three_label_fields(fake),
        )
