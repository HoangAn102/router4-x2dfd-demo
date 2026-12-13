"""V7 C1: /api/v1/models serves only manifest-listed files."""
import hashlib
import json

from fastapi.testclient import TestClient

from web.backend.app.config import settings
from web.backend.app.main import app

client = TestClient(app)


def test_serves_only_listed_files(tmp_path, monkeypatch):
    data = b"onnx-bytes" * 100
    (tmp_path / "m.onnx").write_bytes(data)
    (tmp_path / "secret.txt").write_text("no")
    sha = hashlib.sha256(data).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps({"files": [{"file": "m.onnx", "sha256": sha, "size": len(data)}]}))
    monkeypatch.setattr(settings, "ADDON_MODEL_DIR", str(tmp_path))
    r = client.get("/api/v1/models/m.onnx")
    assert r.status_code == 200 and r.content == data
    assert r.headers["x-content-sha256"] == sha and "immutable" in r.headers["cache-control"]
    assert client.get("/api/v1/models/secret.txt").status_code == 404
    assert client.get("/api/v1/models/..%2Fsecret.txt").status_code == 404
    assert client.get("/api/v1/models/manifest.json").json()["files"][0]["file"] == "m.onnx"


def test_missing_dir_is_404(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ADDON_MODEL_DIR", str(tmp_path / "none"))
    assert client.get("/api/v1/models/m.onnx").status_code == 404
