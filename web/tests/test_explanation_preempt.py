"""V7 speed: a verdict request preempts a running background explanation; the explanation is regenerated
afterwards with the same text. The verdict path itself is unchanged."""
import asyncio
from pathlib import Path

import pytest
import torch

from web.backend.app.config import settings
from web.model_worker import live_worker as LW
from web.model_worker import x2dfd_worker_cli as W
from web.model_worker.explanation_store import ExplanationStore
from web.model_worker.x2dfd_client import ExplanationPreempted, X2DFDClient


def test_streamer_stops_when_cancel_file_exists(tmp_path):
    cancel = tmp_path / "cancel"
    s = W.PartialTextStreamer(lambda t: None, every=4, cancel_file=str(cancel))
    s.put(torch.tensor([[1, 2, 3]]))  # prompt ids
    s.put(torch.tensor([5]))
    cancel.touch()
    with pytest.raises(W.GenerationCancelled):
        s.put(torch.tensor([6]))


def test_streamer_without_cancel_file_is_unchanged():
    s = W.PartialTextStreamer(lambda t: None, every=4)
    s.put(torch.tensor([[1]])); s.put(torch.tensor([2]))
    assert s.ids == [2]


def test_client_raises_preempted_and_sends_cancel_only_when_streaming(tmp_path):
    c = X2DFDClient()
    seen = []

    async def fake_request(payload, on_partial=None):
        seen.append(payload)
        return {"ok": True, "mode": "explain_stream", "cancelled": True, "done": True}

    c._request = fake_request
    img = tmp_path / "f.png"; img.write_bytes(b"x")
    with pytest.raises(ExplanationPreempted):
        asyncio.run(c.explain(img, "blending", 0.4, "REAL", on_partial=lambda t: None, cancel_file=tmp_path / "c"))
    assert seen[0]["cancel_file"] == str(tmp_path / "c") and seen[0]["mode"] == "explain_stream"


def test_verdict_preempts_running_explanation(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "EXPLANATION_STREAM", True)
    monkeypatch.setattr(settings, "EXPLANATION_PREEMPT", True)
    store = ExplanationStore()
    monkeypatch.setattr(LW, "EXPLANATIONS", store)
    w = LW.LiveModelWorker.__new__(LW.LiveModelWorker)
    order, attempts = [], []

    class FakeX2:
        async def explain(self, image_path, alias, cal, verdict, on_partial=None, cancel_file=None):
            attempts.append(cancel_file)
            on_partial("This image")
            for _ in range(200):  # "generating": stop as soon as the cancel file appears
                if cancel_file is not None and Path(cancel_file).exists():
                    order.append("explain-cancelled")
                    raise ExplanationPreempted(str(cancel_file))
                await asyncio.sleep(0.005)
            order.append("explain-done")
            on_partial("This image is real.")
            return "This image is real.", True

    w.x2dfd_client = FakeX2()
    img_dir = tmp_path / "exp"; img_dir.mkdir()
    img = img_dir / "f.png"; img.write_bytes(b"x")
    store.set_pending("r1", "REAL")

    async def verdict():
        await asyncio.sleep(0.05)  # arrives while the explanation runs
        async with w._VerdictTurn(w) as turn:
            order.append("verdict")
        return turn.wait_ms

    async def main():
        t = asyncio.create_task(w._explain_later("r1", img, "blending", 0.4, "REAL"))
        wait_ms = await verdict()
        await t
        return wait_ms

    wait_ms = asyncio.run(main())
    assert order == ["explain-cancelled", "verdict", "explain-done"]
    assert wait_ms < 500 and len(attempts) == 2
    assert store.get("r1")["status"] == "ready" and store.get("r1")["explanation"] == "This image is real."


def test_preempt_off_keeps_old_behaviour(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "EXPLANATION_STREAM", True)
    monkeypatch.setattr(settings, "EXPLANATION_PREEMPT", False)
    store = ExplanationStore()
    monkeypatch.setattr(LW, "EXPLANATIONS", store)
    w = LW.LiveModelWorker.__new__(LW.LiveModelWorker)
    got = []

    class FakeX2:
        async def explain(self, image_path, alias, cal, verdict, on_partial=None, **kw):
            got.append(kw)
            return "This image is real.", True

    w.x2dfd_client = FakeX2()
    d = tmp_path / "e"; d.mkdir(); img = d / "f.png"; img.write_bytes(b"x")
    store.set_pending("r2", "REAL")
    asyncio.run(w._explain_later("r2", img, "blending", 0.4, "REAL"))
    assert got == [{}] and store.get("r2")["status"] == "ready"
