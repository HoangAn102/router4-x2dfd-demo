"""V5 persistent expert workers (CPU only; a stub worker speaks the expert_worker_cli.py protocol)."""
import asyncio
import json
import sys
import textwrap
from pathlib import Path
from unittest import mock

import pytest

from web.backend.app.config import settings
from web.model_worker import expert_client as ecm
from web.model_worker.expert_client import ExpertClient, ExpertInferenceError, PersistentExpertPool

STUB = textwrap.dedent('''
    import argparse, json, os, sys
    ap = argparse.ArgumentParser(); ap.add_argument("--experts"); ap.add_argument("--root")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--threads", default="0"); a = ap.parse_args()
    with open(os.path.join(a.root, "devices.log"), "a") as f:
        f.write("%s %s %s %r\\n" % (a.experts, a.device, a.threads, os.environ.get("CUDA_VISIBLE_DEVICES")))
    mf = os.path.join(a.root, "mode.txt"); mode = open(mf).read().strip() if os.path.exists(mf) else "ok"
    with open(os.path.join(a.root, "starts.log"), "a") as f:
        f.write(a.experts + "\\n")
    print("noise from model loading", file=sys.stderr)
    if mode == "loadfail":
        print(json.dumps({"ok": False, "error": "boom"})); sys.exit(1)
    print(json.dumps({"ok": True, "ready": a.experts.split(","), "load_s": {}}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        if req["expert"] not in a.experts.split(","):
            print(json.dumps({"ok": False, "error_type": "KeyError", "error": "not here"}), flush=True); continue
        mode = open(mf).read().strip() if os.path.exists(mf) else "ok"
        paths = req["paths"][:-1] if mode == "drop" else req["paths"]
        print(json.dumps({"ok": True, "scores": {p: (len(p) % 97) / 100 for p in paths}}), flush=True)
        if mode == "die":
            sys.exit(0)
        mode = open(mf).read().strip() if os.path.exists(mf) else "ok"
''')


def run(coro):
    async def wrapped():
        try:
            return await coro
        finally:
            await ExpertClient.stop_persistent_workers()
    return asyncio.run(wrapped())


class _Iso:
    def predict(self, xs):
        return [min(1.0, max(0.0, 0.5 * float(x) + 0.25)) for x in xs]


@pytest.fixture
def env(tmp_path, monkeypatch):
    script = tmp_path / "stub_worker.py"
    script.write_text(STUB)
    root = tmp_path / "root"
    root.mkdir()
    for b in ("X2PYTHON_BIN", "FREQPYTHON_BIN", "TEXPYTHON_BIN"):
        monkeypatch.setattr(settings, b, sys.executable)
    for r in ("X2DFD_PROJECT_ROOT", "DFFREQ_PROJECT_ROOT", "TEXTURE_PROJECT_ROOT"):
        monkeypatch.setattr(settings, r, str(root))
    monkeypatch.setattr(settings, "EXPERT_PERSISTENT_WORKERS", True)
    monkeypatch.setattr(PersistentExpertPool, "WORKER_SCRIPT", script)
    monkeypatch.setattr(ExpertClient, "_pool", None)
    imgs = []
    for i in range(3):
        p = tmp_path / f"img_{i}{'x' * i}.png"
        p.write_bytes(b"\x89PNG")
        imgs.append(p)
    ec = ExpertClient()
    ec.calibrators = {e: _Iso() for e in ("blending", "diffusion", "frequency", "texture")}
    yield ec, imgs, root


def test_default_is_subprocess_path():
    assert settings.EXPERT_PERSISTENT_WORKERS is False


def test_runtime_mapping():
    # one process per expert (shared process changed numerics: TF32 / cudnn.benchmark set by the other expert)
    for e in ("blending", "diffusion", "frequency", "texture"):
        assert PersistentExpertPool.runtime_of(e) == e
        assert PersistentExpertPool.RUNTIMES[e][2] == (e,)
    with pytest.raises(ExpertInferenceError):
        PersistentExpertPool.runtime_of("gate")


def test_scores_and_calibration_same_interface(env):
    ec, imgs, root = env

    async def go():
        out = await ec.compute_expert_scores_batch("blending", imgs)
        one = await ec.compute_expert_score("diffusion", imgs[0])
        tex = await ec.compute_expert_scores_batch("texture", imgs[:1])
        return out, one, tex
    out, one, tex = run(go())
    for p in imgs:
        key = str(p.resolve())
        raw = (len(key) % 97) / 100
        assert out[key] == (raw, ec.calibrate("blending", raw))
    assert one == ((len(str(imgs[0].resolve())) % 97) / 100, ec.calibrate("diffusion", (len(str(imgs[0].resolve())) % 97) / 100))
    assert list(tex) == [str(imgs[0].resolve())]
    # one worker per expert, each loaded once
    starts = (root / "starts.log").read_text().split()
    assert sorted(starts) == ["blending", "diffusion", "texture"]


def test_worker_reused_across_requests(env):
    ec, imgs, root = env

    async def go():
        for _ in range(5):
            await ec.compute_expert_scores_batch("frequency", imgs[:1])
    run(go())
    assert (root / "starts.log").read_text().split() == ["frequency"]


def test_missing_score_is_an_error(env, monkeypatch):
    ec, imgs, _ = env
    (env[2] / "mode.txt").write_text("drop")
    with pytest.raises(ExpertInferenceError, match="2/3"):
        run(ec.compute_expert_scores_batch("blending", imgs))


def test_load_failure_is_an_error(env, monkeypatch):
    ec, imgs, _ = env
    (env[2] / "mode.txt").write_text("loadfail")
    with pytest.raises(ExpertInferenceError, match="failed to load"):
        run(ec.compute_expert_scores_batch("blending", imgs))


def test_dead_worker_restarts_on_next_request(env, monkeypatch):
    ec, imgs, root = env
    (root / "mode.txt").write_text("die")

    async def go():
        await ec.compute_expert_scores_batch("texture", imgs[:1])   # answers, then exits
        await asyncio.sleep(0.2)
        (root / "mode.txt").write_text("ok")
        return await ec.compute_expert_scores_batch("texture", imgs[:1])
    out = run(go())
    assert str(imgs[0].resolve()) in out
    assert (root / "starts.log").read_text().split() == ["texture", "texture"]


def test_subprocess_path_untouched_when_off(env, monkeypatch):
    ec, imgs, _ = env
    monkeypatch.setattr(settings, "EXPERT_PERSISTENT_WORKERS", False)
    called = {}

    async def fake_run(cmd, **kw):
        called["cmd"] = cmd
        out = Path(cmd[cmd.index("--out") + 1])
        with open(out / "blending_scores.csv", "w") as f:
            f.write("image_path,score\n" + "".join(f"{p.resolve()},0.5\n" for p in imgs))
        return "", ""
    monkeypatch.setattr(ecm.SubprocessRunner, "run", fake_run)
    monkeypatch.setattr(Path, "exists", lambda self: True)
    out = run(ec.compute_expert_scores_batch("blending", imgs))
    assert "run_x2.py" in called["cmd"][1] and all(v == (0.5, ec.calibrate("blending", 0.5)) for v in out.values())


def test_frequency_pads_every_chunk_to_64_and_drops_padding():
    """V5 P1: DFFreq scores depend on the cuFFT batch regime (<8 vs >=8); the worker pads to 64 like the
    batch-64 run that produced calibrator V3, and returns only the real images' scores."""
    torch = pytest.importorskip("torch")
    from web.model_worker import expert_worker_cli as W

    seen = []

    class _Model:
        def __call__(self, x):
            seen.append(x.shape[0])
            # logit = mean of each image ⇒ padding (zeros) is distinguishable from the real images
            return x.flatten(1).mean(1, keepdim=True)

    fe = W.FrequencyExpert.__new__(W.FrequencyExpert)
    fe.torch, fe.model, fe.cpu = torch, _Model(), False
    fe.tfm = lambda im: torch.full((3, 4, 4), float(im))
    imgs = {f"p{i}": i + 1 for i in range(70)}
    with mock.patch("PIL.Image.open", side_effect=lambda p: mock.Mock(convert=lambda _m: imgs[p])), \
            mock.patch.object(torch.Tensor, "cuda", lambda self, **k: self):
        out = fe.score(list(imgs))
    assert seen == [64, 64]
    assert len(out) == 70
    for p, v in imgs.items():
        assert abs(out[p] - float(torch.sigmoid(torch.tensor(float(v))))) < 1e-6


def test_device_default_is_cuda():
    assert settings.EXPERT_WORKER_DEVICE == "cuda"
    assert all(PersistentExpertPool.device_for(e) == "cuda" for e in ("blending", "diffusion", "frequency", "texture"))


def test_device_spec_parsing(monkeypatch):
    monkeypatch.setattr(settings, "EXPERT_WORKER_DEVICE", "cpu")
    assert PersistentExpertPool.device_for("diffusion") == "cpu"
    monkeypatch.setattr(settings, "EXPERT_WORKER_DEVICE", "blending=cpu, texture=cpu")
    assert [PersistentExpertPool.device_for(e) for e in ("blending", "diffusion", "frequency", "texture")] == \
        ["cpu", "cuda", "cuda", "cpu"]
    for bad in ("gpu", "blending=gpu", "gate=cpu", "blending"):
        monkeypatch.setattr(settings, "EXPERT_WORKER_DEVICE", bad)
        with pytest.raises(ExpertInferenceError):
            PersistentExpertPool.device_for("blending")


def test_cpu_worker_hides_gpu_and_cuda_worker_unchanged(env, monkeypatch):
    ec, imgs, root = env
    monkeypatch.setattr(settings, "EXPERT_WORKER_DEVICE", "texture=cpu")
    monkeypatch.setattr(settings, "EXPERT_CPU_THREADS", 6)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    async def go():
        await ec.compute_expert_scores_batch("texture", imgs[:1])
        await ec.compute_expert_scores_batch("blending", imgs[:1])
    run(go())
    lines = sorted((root / "devices.log").read_text().splitlines())
    # cpu worker: --device cpu --threads 6 and no visible GPU; cuda worker: default args, env passed through
    assert lines == ["blending cuda 0 '0'", "texture cpu 6 ''"]


def _fe_with(torch, model, cpu=True):
    from torchvision import transforms
    from web.model_worker import expert_worker_cli as W
    fe = W.FrequencyExpert.__new__(W.FrequencyExpert)
    fe.torch, fe.model, fe.cpu, fe.PAD_TO, fe.selfcheck = torch, model, cpu, 64, None
    fe.tfm = transforms.Compose([transforms.CenterCrop(256), transforms.ToTensor()])
    return fe


def test_frequency_pad8_selfcheck_pass_and_fallback():
    """V6 VRAM: pad 8 is kept only if it reproduces pad 64 on the seeded synthetic images."""
    torch = pytest.importorskip("torch")

    def batch_independent(x):          # same score whatever the batch size ⇒ pass
        return x.flatten(1).mean(1, keepdim=True)

    def batch_dependent(x):            # score depends on batch size (like cuFFT < 8 vs >= 8) ⇒ fail
        return x.flatten(1).mean(1, keepdim=True) + (0.0 if x.shape[0] >= 64 else 0.05)

    ok = _fe_with(torch, batch_independent).check_pad(8)
    assert ok["pass"] and ok["n"] == 16 and ok["max_abs"] <= 1e-4
    bad = _fe_with(torch, batch_dependent).check_pad(8)
    assert not bad["pass"] and bad["max_abs"] > 1e-4


def test_frequency_pad_default_and_flag(monkeypatch):
    assert settings.FREQUENCY_PAD_TO == 64
    from web.model_worker import expert_worker_cli as W
    assert "--freq-pad" in open(W.__file__).read()
