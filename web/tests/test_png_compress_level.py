"""V7 A2: the normalized PNG is lossless at any zlib level, so a faster level cannot change what the models see."""
import numpy as np
from PIL import Image

from web.backend.app.config import settings
from web.backend.app.services.media_validator import MediaValidator


def _prepare(tmp_path, level, monkeypatch, rgb):
    monkeypatch.setattr(settings, "NORMALIZED_PNG_COMPRESS_LEVEL", level)
    d = tmp_path / f"l{level}"
    d.mkdir()
    src = d / "up.jpg"
    Image.fromarray(rgb).save(src, quality=92)
    out, w, h = MediaValidator.prepare_image_file(src)
    return np.asarray(Image.open(out).convert("RGB")), (w, h)


def test_levels_give_identical_pixels(tmp_path, monkeypatch):
    rgb = np.random.default_rng(0).integers(0, 256, (600, 900, 3), dtype=np.uint8)
    a, sa = _prepare(tmp_path, 6, monkeypatch, rgb)
    b, sb = _prepare(tmp_path, 1, monkeypatch, rgb)
    c, sc = _prepare(tmp_path, 0, monkeypatch, rgb)
    assert sa == sb == sc and np.array_equal(a, b) and np.array_equal(a, c)


def test_default_is_fast_level():
    assert settings.NORMALIZED_PNG_COMPRESS_LEVEL == 0
