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
    ap = argparse.ArgumentParser(); ap.add_argument("--experts"); ap.add_argument("--root"); a = ap.parse_args()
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
