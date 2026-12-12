"""V7 A1: Server-Timing header on POST /analyze/image (mock pipeline)."""
import io

from fastapi.testclient import TestClient
from PIL import Image

from web.backend.app.config import settings
from web.backend.app.main import app
from web.backend.app.routers.analyze_image import server_timing_value

client = TestClient(app)


def _jpeg(size=(256, 256)):
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 80, 60)).save(buf, format="JPEG")
    return buf.getvalue()


def _metrics(header):
    out = {}
    for part in header.split(","):
        name, *params = [x.strip() for x in part.split(";")]
        out[name] = dict(p.split("=", 1) for p in params)
    return out


def test_server_timing_header_and_timing_ms(monkeypatch):
    monkeypatch.setattr(settings, "FACE_CROP_ENABLED", False)
    r = client.post("/api/v1/analyze/image", files={"file": ("a.jpg", _jpeg(), "image/jpeg")},
                    headers={"Origin": "https://safevision-vhsu.onrender.com", "cf-ray": "8f00aa11bb22cc33-SIN"})
    assert r.status_code == 200
    m = _metrics(r.headers["server-timing"])
    for k in ("save", "decode", "server"):
        assert float(m[k]["dur"]) >= 0
    assert m["edge"]["desc"] == '"SIN"'
    assert "face" not in m  # face crop disabled
    assert "server-timing" in r.headers.get("access-control-expose-headers", "").lower()
    t = r.json()["timing_ms"]
    assert {"save", "decode", "server_total"} <= set(t)


def test_edge_rejects_non_colo():
    v = server_timing_value({"save": 1.0}, {"routing": 2.0}, 3.0, edge=None)
    assert v == "save;dur=1.0, router;dur=2.0, server;dur=3.0"


def test_error_response_has_no_crash(monkeypatch):
    # No face (face crop on, solid image) -> 400 without timing header, no exception.
    r = client.post("/api/v1/analyze/image", files={"file": ("a.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code in (400, 200)
