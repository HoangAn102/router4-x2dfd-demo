"""V7 A2: DownscaledDetector maps rectangles from the small copy back to full resolution."""
import sys
import types

import numpy as np

from web.backend.app.services.dlib_face_backend import DownscaledDetector


class _Rect:
    def __init__(self, l, t, r, b):
        self._v = (l, t, r, b)

    def left(self): return self._v[0]
    def top(self): return self._v[1]
    def right(self): return self._v[2]
    def bottom(self): return self._v[3]


def _fake_dlib(monkeypatch):
    m = types.SimpleNamespace(rectangle=_Rect, rectangles=list)
    monkeypatch.setitem(sys.modules, "dlib", m)


def test_large_image_is_downscaled_and_mapped_back(monkeypatch):
    _fake_dlib(monkeypatch)
    seen = []

    def det(img, up):
        seen.append((img.shape, up))
        return [_Rect(100, 50, 300, 250)]

    d = DownscaledDetector(det, 1024)
    out = d(np.zeros((2048, 4096, 3), np.uint8), 1)
    assert seen == [((512, 1024, 3), 1)]
    assert [r._v for r in out] == [(400, 200, 1200, 1000)]


def test_small_image_and_disabled_pass_through(monkeypatch):
    _fake_dlib(monkeypatch)
    calls = []
    det = lambda img, up: calls.append(img.shape) or ["orig"]
    assert DownscaledDetector(det, 1024)(np.zeros((256, 256, 3), np.uint8), 1) == ["orig"]
    assert DownscaledDetector(det, 0)(np.zeros((3000, 4000, 3), np.uint8), 1) == ["orig"]
    assert calls == [(256, 256, 3), (3000, 4000, 3)]
