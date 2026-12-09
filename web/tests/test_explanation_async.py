"""V5 option C (EXPLANATION_ASYNC): verdict first, explanation in the background. Off by default ⇒ unchanged."""
import asyncio

from fastapi.testclient import TestClient
from PIL import Image

from web.backend.app.config import settings
from web.model_worker import live_worker as LW
from web.model_worker.explanation_store import ExplanationStore
from web.model_worker.x2dfd_client import X2DFDClient


def test_flag_off_by_default():
    assert settings.EXPLANATION_ASYNC is False


def test_store_ttl_and_cap():
    t = [0.0]
    s = ExplanationStore(ttl_s=10, max_items=2, clock=lambda: t[0])
    s.set_pending("a", "FAKE")
    assert s.get("a")["status"] == "pending"
    s.set_ready("a", "FAKE", "This image is fake.", True)
    assert s.get("a") == {"status": "ready", "verdict": "FAKE", "explanation": "This image is fake.",
                          "explanation_consistent": True}
    s.set_pending("b", "REAL"); s.set_pending("c", "REAL")
    assert s.get("a") is None and s.get("c") is not None  # oldest evicted by the cap
    t[0] = 11
    assert s.get("c") is None  # expired


def _client(monkeypatch, tmp_path, answer="This image is real. Natural skin."):
    c = X2DFDClient()
    calls = []

    async def fake_request(payload):
        calls.append(payload["mode"])
        if payload["mode"] == "score":
            return {"ok": True, "real_score": 0.8, "fake_score": 0.2, "on_template": True}
        return {"ok": True, "answer": answer}

    monkeypatch.setattr(c, "_request", fake_request)
    img = tmp_path / "f.png"
    Image.new("RGB", (64, 64)).save(img)
    return c, img, calls


def test_infer_with_explanation_unchanged_by_refactor(monkeypatch, tmp_path):
    c, img, calls = _client(monkeypatch, tmp_path)
    r = asyncio.run(c.infer(img, "blending", 0.42, include_explanation=True))
    assert calls == ["score", "explain"] and r.explanation == "This image is real. Natural skin."
    assert r.explanation_consistent is True and r.verdict == "REAL"
    r2 = asyncio.run(c.infer(img, "blending", 0.42, include_explanation=False))
    assert r2.explanation is None and r2.explanation_consistent is None and r2.fake_probability == r.fake_probability


def test_explain_failure_never_raises(monkeypatch, tmp_path):
    c, img, _ = _client(monkeypatch, tmp_path)

    async def boom(payload):
        raise RuntimeError("worker died")

    monkeypatch.setattr(c, "_request", boom)
    assert asyncio.run(c.explain(img, "blending", 0.42, "REAL")) == (None, None)


class _Router:
    last_route_diagnostics = {}

    def route_image(self, p):
        return "blending", "Blending", 0.9, 0.5


class _Expert:
    async def compute_expert_score(self, e, p):
        return 0.1, 0.42


def _worker(monkeypatch, client):
    w = LW.LiveModelWorker.__new__(LW.LiveModelWorker)
    w.router_client, w.expert_client, w.x2dfd_client = _Router(), _Expert(), client
    monkeypatch.setattr(w, "_should_release_x2dfd_for_experts", lambda: False)
    return w


def test_async_flag_returns_verdict_first_then_explanation(monkeypatch, tmp_path):
    c, img, calls = _client(monkeypatch, tmp_path)
    store = ExplanationStore(ttl_s=600, max_items=10)
    monkeypatch.setattr(LW, "EXPLANATIONS", store)
    monkeypatch.setattr(settings, "EXPLANATION_ASYNC", True)
    w = _worker(monkeypatch, c)

    async def run():
        r = await w.analyze_image(img, "rid-1")
        assert r.final.explanation is None and r.final.verdict == "REAL"
        assert r.provenance["explanation_status"] == "pending"
        assert calls == ["score"] and store.get("rid-1")["status"] == "pending"
        img.unlink()  # request workspace is deleted when the request returns
        await asyncio.gather(*list(w._explain_tasks))
        return store.get("rid-1")

    item = asyncio.run(run())
    assert calls == ["score", "explain"]
    assert item == {"status": "ready", "verdict": "REAL", "explanation": "This image is real. Natural skin.",
                    "explanation_consistent": True}


def test_flag_off_keeps_synchronous_explanation(monkeypatch, tmp_path):
    c, img, calls = _client(monkeypatch, tmp_path)
    w = _worker(monkeypatch, c)
    r = asyncio.run(w.analyze_image(img, "rid-2"))
    assert calls == ["score", "explain"] and r.final.explanation == "This image is real. Natural skin."
    assert "explanation_status" not in r.provenance


def test_get_explanation_endpoint(monkeypatch):
    from web.backend.app.main import app
    from web.model_worker import explanation_store as ES

    client = TestClient(app)
    assert client.get("/api/v1/analyze/explanation/x").status_code == 404  # flag off
    monkeypatch.setattr(settings, "EXPLANATION_ASYNC", True)
    assert client.get("/api/v1/analyze/explanation/x").status_code == 404  # unknown id
    ES.STORE.set_ready("x", "FAKE", "This image is fake.", True)
    r = client.get("/api/v1/analyze/explanation/x")
    assert r.status_code == 200 and r.json()["status"] == "ready" and r.json()["explanation"] == "This image is fake."
