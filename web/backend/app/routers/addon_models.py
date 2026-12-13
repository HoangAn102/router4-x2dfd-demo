"""V7 C1: serve the extension's on-device model files (downloaded once, verified by SHA-256 in the extension).

Only files listed in ADDON_MODEL_DIR/manifest.json ({"files": [{"file", "sha256", "size"}]}) are served.
No user data is received: GET only, no body, no query.
"""
import json
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse

from ..config import settings

router = APIRouter(prefix="/api/v1/models", tags=["Addon models"])


def _manifest():
    p = Path(settings.ADDON_MODEL_DIR) / "manifest.json"
    if not p.is_file():
        return {}
    data = json.loads(p.read_text())
    return {f["file"]: f for f in data.get("files", []) if "/" not in f["file"] and not f["file"].startswith(".")}


def _not_found(name):
    return JSONResponse(status_code=404, content={"error": {"code": "MODEL_NOT_FOUND", "stage": "addon_models",
                                                            "message": f"Unknown model file: {name}"}})


@router.get("/manifest.json")
async def manifest():
    return {"files": list(_manifest().values())}


@router.get("/{name}")
async def model_file(name: str):
    entry = _manifest().get(name)
    path = Path(settings.ADDON_MODEL_DIR) / name
    if entry is None or not path.is_file():
        return _not_found(name)
    return FileResponse(path, media_type="application/octet-stream", headers={
        "Cache-Control": "public, max-age=31536000, immutable",
        "X-Content-SHA256": entry["sha256"],
    })
