import time
import asyncio
import csv
import json
import math
import tempfile

from pathlib import Path

from typing import (
    Dict,
    List,
    Literal,
    Tuple,
)

from web.backend.app.config import settings
from web.backend.app.utils.logger import logger
from web.backend.app.utils.subprocess_runner import SubprocessRunner


ExpertName = Literal[
    "blending",
    "diffusion",
    "frequency",
    "texture",
]


class ExpertInferenceError(RuntimeError):
    pass


class ExpertClient:

    def __init__(
        self,
        calibrators_path: str = "",
    ):

        self.calibrators_path = (
            calibrators_path
            or settings.CALIBRATORS_PATH
        )

        self.calibrators = None


    def load_calibrators(self):

        if self.calibrators is not None:
            return

        import joblib

        path = Path(
            self.calibrators_path
        )

        if not path.exists():
            raise FileNotFoundError(path)

        bundle = joblib.load(path)

        # FINAL_CLEAN bundle: {"experts": {name: iso}}; router_teacher_v2 bundle:
        # {"experts": [names], "calibrators": {name: iso}}; v1: {name: iso}.
        if (
            isinstance(bundle, dict)
            and isinstance(bundle.get("calibrators"), dict)
        ):
            self.calibrators = bundle["calibrators"]
        elif (
            isinstance(bundle, dict)
            and isinstance(bundle.get("experts"), dict)
        ):
            self.calibrators = bundle["experts"]
        else:
            self.calibrators = bundle

        required = {
            "blending",
            "diffusion",
            "frequency",
            "texture",
        }

        missing = (
            required
            - set(self.calibrators.keys())
        )

        if missing:
            raise ExpertInferenceError(
                f"Missing calibrators: {sorted(missing)}"
            )


    def calibrate(
        self,
        expert: str,
        raw_score: float,
    ) -> float:

        self.load_calibrators()

        value = float(
            self.calibrators[
                expert
            ].predict(
                [float(raw_score)]
            )[0]
        )

        if not math.isfinite(value):
            raise ExpertInferenceError(
                "Non-finite calibrated score"
            )

        if not 0 <= value <= 1:
            raise ExpertInferenceError(
                "Calibrated score outside [0,1]"
            )

        return round(value, 8)


    @staticmethod
    def _write_manifest(
        out: Path,
        paths: List[Path],
    ):

        with (
            out / "manifest.csv"
        ).open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=["image_path"],
            )

            writer.writeheader()

            for p in paths:

                writer.writerow(
                    {
                        "image_path":
                            str(
                                Path(p)
                                .expanduser()
                                .resolve(strict=True)
                            )
                    }
                )


    @staticmethod
    def _read_scores(
        csv_path: Path,
        paths: List[Path],
    ) -> Dict[str, float]:

        if not csv_path.exists():
            raise ExpertInferenceError(
                f"Expert output missing: {csv_path}"
            )

        expected = [
            str(
                Path(p)
                .expanduser()
                .resolve(strict=True)
            )
            for p in paths
        ]

        found = {}

        with csv_path.open(
            newline="",
            encoding="utf-8",
        ) as f:

            for row in csv.DictReader(f):

                path = row.get("image_path")
                raw = row.get("score")

                if not path or raw in (None, ""):
                    continue

                # Wrappers may echo a different spelling of the same file
                # (symlinked tmp dir, relative path); compare resolved paths.
                path = str(Path(path).expanduser().resolve())

                if path not in expected:
                    raise ExpertInferenceError(
                        f"Expert returned unexpected image path: {path}"
                    )

                if path in found:
                    raise ExpertInferenceError(
                        f"Expert returned duplicate image path: {path}"
                    )

                score = float(raw)

                if not math.isfinite(score):
                    raise ExpertInferenceError(
                        "Non-finite expert score"
                    )

                found[path] = score

        missing = [
            p for p in expected
            if p not in found
        ]

        if missing:
            raise ExpertInferenceError(
                f"Expert produced {len(found)}/"
                f"{len(expected)} scores. "
                f"Missing: {missing[:3]}"
            )

        return {
            p: found[p]
            for p in expected
        }


    def _command(
        self,
        expert: ExpertName,
        out: Path,
    ):

        wrappers = Path(
            settings.ROUTER8_WRAPPER_ROOT
        )

        if expert in (
            "blending",
            "diffusion",
        ):

            wrapper = wrappers / "run_x2.py"

            cmd = [
                settings.X2PYTHON_BIN,
                str(wrapper),
                "--out",
                str(out),
                "--expert",
                expert,
            ]

            cwd = settings.X2DFD_PROJECT_ROOT
            csv_path = out / f"{expert}_scores.csv"


        elif expert == "frequency":

            wrapper = wrappers / "run_frequency.py"

            cmd = [
                settings.FREQPYTHON_BIN,
                str(wrapper),
                "--out",
                str(out),
                "--name",
                "SAFEVISION_VIDEO_BATCH",
            ]

            cwd = settings.DFFREQ_PROJECT_ROOT
            csv_path = out / "frequency_scores.csv"


        elif expert == "texture":

            wrapper = wrappers / "run_texture.py"

            cmd = [
                settings.TEXPYTHON_BIN,
                str(wrapper),
                "--out",
                str(out),
                "--work",
                settings.TEXTURE_PROJECT_ROOT,
            ]

            cwd = settings.TEXTURE_PROJECT_ROOT
            csv_path = out / "texture_scores.csv"


        else:
            raise ExpertInferenceError(
                f"Unknown expert: {expert}"
            )

        if not wrapper.exists():
            raise FileNotFoundError(wrapper)

        return cmd, cwd, csv_path


    async def compute_expert_scores_batch(
        self,
        expert: ExpertName,
        image_paths: List[Path],
    ) -> Dict[str, Tuple[float, float]]:

        if not image_paths:
            return {}

        paths = [
            Path(p)
            .expanduser()
            .resolve(strict=True)
            for p in image_paths
        ]

        if settings.EXPERT_PERSISTENT_WORKERS:
            raw_scores = await self._persistent_pool().score(expert, paths)
            t_cal = time.perf_counter()
            scored = {
                str(p): (raw_scores[str(p)], self.calibrate(expert, raw_scores[str(p)]))
                for p in paths
            }
            # V7 A1: calibration time, reported separately in timing_ms / Server-Timing.
            self.last_calibration_ms = (time.perf_counter() - t_cal) * 1000
            return scored

        with tempfile.TemporaryDirectory(
            prefix=f"safevision_{expert}_batch_"
        ) as tmp:

            out = Path(tmp)

            self._write_manifest(
                out,
                paths,
            )

            cmd, cwd, csv_path = (
                self._command(
                    expert,
                    out,
                )
            )

            logger.info(
                "Batch expert %s: %d frame(s)",
                expert,
                len(paths),
            )

            await SubprocessRunner.run(
                cmd,

                timeout=settings.EXPERT_INFERENCE_TIMEOUT_SEC,

                cwd=cwd,

                custom_env={
                    "PYTHONPATH": cwd,
                },
            )

            raw_scores = self._read_scores(
                csv_path,
                paths,
            )

        result = {}

        for p in paths:

            key = str(p)

            raw = raw_scores[key]

            calibrated = self.calibrate(
                expert,
                raw,
            )

            result[key] = (
                raw,
                calibrated,
            )

        return result


    _pool = None  # shared by all ExpertClient instances of the process

    @classmethod
    def _persistent_pool(cls) -> "PersistentExpertPool":
        if cls._pool is None:
            cls._pool = PersistentExpertPool()
        return cls._pool

    @classmethod
    async def stop_persistent_workers(cls):
        if cls._pool is not None:
            await cls._pool.stop()

    async def compute_expert_score(
        self,
        expert: ExpertName,
        image_path: Path,
    ) -> Tuple[float, float]:

        p = (
            Path(image_path)
            .expanduser()
            .resolve(strict=True)
        )

        result = (
            await self.compute_expert_scores_batch(
                expert,
                [p],
            )
        )

        return result[str(p)]


class PersistentExpertPool:
    """V5: one long-lived expert_worker_cli.py per expert runtime instead of one subprocess per request.

    The three runtimes are the ones the subprocess wrappers use (same launcher, cwd and PYTHONPATH):
    x2python (blending; diffusion — one process each), freqpython (frequency), texpython (texture). A worker loads its expert
    once, then answers {"expert", "paths"} -> raw scores. A dead or timed-out worker is stopped and the
    request fails (ExpertInferenceError); the next request starts a fresh worker.
    """

    # One process per expert, as the subprocess wrappers: loading the diffusion detector turns on TF32 matmul
    # (precision "high") and blending turns on cudnn.benchmark; sharing a process changed the other expert's raw
    # score (blending up to 1.3e-3, diffusion 5.5e-5; eval_runs/v5_persistent_experts, try 1).
    RUNTIMES = {
        "blending": ("X2PYTHON_BIN", "X2DFD_PROJECT_ROOT", ("blending",)),
        "diffusion": ("X2PYTHON_BIN", "X2DFD_PROJECT_ROOT", ("diffusion",)),
        "frequency": ("FREQPYTHON_BIN", "DFFREQ_PROJECT_ROOT", ("frequency",)),
        "texture": ("TEXPYTHON_BIN", "TEXTURE_PROJECT_ROOT", ("texture",)),
    }

    WORKER_SCRIPT = Path(__file__).resolve().parent / "expert_worker_cli.py"

    def __init__(self):
        self._procs = {}
        self._locks = {k: asyncio.Lock() for k in self.RUNTIMES}
        self.load_info = {}

    @staticmethod
    def device_for(expert: str) -> str:
        """EXPERT_WORKER_DEVICE: "cuda" | "cpu" | "blending=cpu,texture=cpu" (unlisted -> cuda)."""
        spec = (settings.EXPERT_WORKER_DEVICE or "cuda").strip().lower()
        if spec in ("cuda", "cpu"):
            return spec
        per = {}
        for item in spec.split(","):
            name, sep, dev = item.partition("=")
            name, dev = name.strip(), dev.strip()
            if not sep or dev not in ("cuda", "cpu") or name not in PersistentExpertPool.RUNTIMES:
                raise ExpertInferenceError(f"Bad EXPERT_WORKER_DEVICE entry: {item!r}")
            per[name] = dev
        return per.get(expert, "cuda")

    @classmethod
    def runtime_of(cls, expert: str) -> str:
        for key, (_, _, experts) in cls.RUNTIMES.items():
            if expert in experts:
                return key
        raise ExpertInferenceError(f"Unknown expert: {expert}")

    async def _start(self, key: str):
        bin_attr, root_attr, experts = self.RUNTIMES[key]
        root = getattr(settings, root_attr)
        script = self.WORKER_SCRIPT
        device = self.device_for(experts[0])
        extra = {"PYTHONPATH": root}
        args = ["--experts", ",".join(experts), "--root", root]
        if device == "cpu":
            extra["CUDA_VISIBLE_DEVICES"] = ""
            args += ["--device", "cpu", "--threads", str(int(settings.EXPERT_CPU_THREADS))]
        if "frequency" in experts and int(settings.FREQUENCY_PAD_TO) != 64:
            args += ["--freq-pad", str(int(settings.FREQUENCY_PAD_TO))]
        env = SubprocessRunner._sanitize_env(extra)
        logger.info("Starting persistent expert worker %s (%s) on %s", key, ",".join(experts), device)
        proc = await asyncio.create_subprocess_exec(
            getattr(settings, bin_attr), str(script), *args,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=None, cwd=root, env=env,
            limit=64 * 1024 * 1024,
        )
        self._procs[key] = proc
        hello = await self._readline(key, settings.EXPERT_INFERENCE_TIMEOUT_SEC)
        if not hello.get("ok"):
            await self._stop_one(key)
            raise ExpertInferenceError(f"Expert worker {key} failed to load: {hello.get('error')}")
        self.load_info[key] = hello
        logger.info("Persistent expert worker %s ready: %s", key, hello)

    async def _readline(self, key: str, timeout: float) -> dict:
        proc = self._procs[key]
        try:
            raw = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout)
        except asyncio.TimeoutError:
            await self._stop_one(key)
            raise ExpertInferenceError(f"Expert worker {key} timed out after {timeout}s")
        if not raw:
            await self._stop_one(key)
            raise ExpertInferenceError(f"Expert worker {key} closed stdout")
        return json.loads(raw.decode("utf-8"))

    async def score(self, expert: str, paths: List[Path]) -> Dict[str, float]:
        key = self.runtime_of(expert)
        expected = [str(Path(p).expanduser().resolve(strict=True)) for p in paths]
        async with self._locks[key]:
            proc = self._procs.get(key)
            if proc is None or proc.returncode is not None:
                await self._start(key)
                proc = self._procs[key]
            try:
                proc.stdin.write((json.dumps({"expert": expert, "paths": expected}) + "\n").encode())
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError) as e:
                await self._stop_one(key)
                raise ExpertInferenceError(f"Expert worker {key} pipe error: {e}")
            resp = await self._readline(key, settings.EXPERT_INFERENCE_TIMEOUT_SEC)
        if not resp.get("ok"):
            raise ExpertInferenceError(f"Expert {expert} failed: {resp.get('error_type')}: {resp.get('error')}")
        scores = resp.get("scores") or {}
        missing = [p for p in expected if p not in scores]
        if missing or len(scores) != len(expected):
            raise ExpertInferenceError(f"Expert produced {len(scores)}/{len(expected)} scores. Missing: {missing[:3]}")
        out = {}
        for p in expected:
            s = float(scores[p])
            if not math.isfinite(s):
                raise ExpertInferenceError("Non-finite expert score")
            out[p] = s
        return out

    async def _stop_one(self, key: str):
        proc = self._procs.pop(key, None)
        if proc is None or proc.returncode is not None:
            return
        try:
            proc.stdin.close()
            await asyncio.wait_for(proc.wait(), timeout=5)
        except Exception:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=5)
            except Exception:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass

    async def stop(self):
        for key in list(self._procs):
            await self._stop_one(key)
