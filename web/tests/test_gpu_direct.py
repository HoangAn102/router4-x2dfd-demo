"""V7 A2 fix 3: /gpu-api/origin for the direct path, and CORS limited to Render + local dev + extension."""
from fastapi.testclient import TestClient

from web.backend.app.config import settings
from web.backend.app.main import app

c = TestClient(app)


def test_origin_endpoint(monkeypatch):
    monkeypatch.setattr(settings, "GPU_API_ORIGIN", "https://abc.trycloudflare.com/")
    monkeypatch.setattr(settings, "GPU_DIRECT_ENABLED", True)
    r = c.get("/gpu-api/origin")
    assert r.status_code == 200 and r.json() == {"origin": "https://abc.trycloudflare.com"}
    assert r.headers["cache-control"] == "no-store"
    monkeypatch.setattr(settings, "GPU_DIRECT_ENABLED", False)
    assert c.get("/gpu-api/origin").json() == {"origin": None}
    monkeypatch.setattr(settings, "GPU_DIRECT_ENABLED", True)
    monkeypatch.setattr(settings, "GPU_API_ORIGIN", "http://plain.example")
    assert c.get("/gpu-api/origin").json() == {"origin": None}


def _acao(origin):
    r = c.options("/api/v1/health", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
    return r.headers.get("access-control-allow-origin")


def test_cors_allowlist():
    assert _acao("https://safevision-vhsu.onrender.com") == "https://safevision-vhsu.onrender.com"
    assert _acao("chrome-extension://" + "a" * 32) == "chrome-extension://" + "a" * 32
    assert _acao("http://localhost:5173") == "http://localhost:5173"
    assert _acao("https://evil.example") is None
    r = c.get("/api/v1/health", headers={"Origin": "https://safevision-vhsu.onrender.com"})
    assert "Server-Timing" in r.headers.get("access-control-expose-headers", "")
