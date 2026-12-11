"""V6 streaming explanation: display-only partial text; final text and verdict unchanged. Off by default."""
import asyncio
import json

import torch
from PIL import Image

from web.backend.app.config import settings
from web.model_worker import x2dfd_worker_cli as W
from web.model_worker.explanation_store import ExplanationStore
from web.model_worker.x2dfd_client import X2DFDClient


def test_stream_flag_off_by_default():
    assert settings.EXPLANATION_STREAM is False


class _Tok:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"t{i}" for i in ids if i != 2)  # 2 = special (eos) token


def test_streamer_skips_prompt_and_emits_every_k():
    out = []
    st = W.PartialTextStreamer(out.append, every=2)
    st.tokenizer = _Tok()
    st.put(torch.tensor([[101, 102, 103]]))       # prompt ids: ignored
    for t in (5, 6, 7):
        st.put(torch.tensor([t]))
    st.put(torch.tensor([2]))                     # eos: decoded text unchanged ⇒ no duplicate emit
    st.end()
    assert out == ["t5 t6", "t5 t6 t7"]
    assert all(out[i + 1].startswith(out[i]) for i in range(len(out) - 1))


def test_store_partial_then_ready():
    s = ExplanationStore(ttl_s=10, max_items=4)
    s.set_pending("a", "FAKE")
    s.set_partial("a", "FAKE", "This image")
    assert s.get("a")["status"] == "streaming" and s.get("a")["partial"] == "This image"
    s.set_ready("a", "FAKE", "This image is fake.", True)
    g = s.get("a")
    assert g["status"] == "ready" and g["explanation"] == "This image is fake." and "partial" not in g


class _Stdout:
    def __init__(self, lines):
        self.lines = [(json.dumps(x) + "\n").encode() for x in lines]

    async def readline(self):
        return self.lines.pop(0)


class _Stdin:
    def write(self, b):
        self.sent = b

    async def drain(self):
        pass


class _Proc:
    returncode = None

    def __init__(self, lines):
        self.stdin, self.stdout = _Stdin(), _Stdout(lines)


def _client_with(lines, monkeypatch):
    c = X2DFDClient()
    c._proc = _Proc(lines)

    async def noop():
        pass

    monkeypatch.setattr(c, "_ensure_worker", noop)
    return c


def test_client_reads_partials_then_final(monkeypatch, tmp_path):
    final = "This image is fake. Blending artifacts."
    c = _client_with([{"ok": True, "partial": "This image"}, {"ok": True, "partial": "This image is fake."},
                      {"ok": True, "mode": "explain_stream", "answer": final, "done": True}], monkeypatch)
    img = tmp_path / "f.png"
    Image.new("RGB", (8, 8)).save(img)
    seen = []
    expl, consistent = asyncio.run(c.explain(img, "Blending", 0.9, "FAKE", on_partial=seen.append))
    assert expl == final and consistent is True
    assert seen == ["This image", "This image is fake."]
    assert json.loads(c._proc.stdin.sent)["mode"] == "explain_stream"


def test_client_non_stream_payload_unchanged(monkeypatch, tmp_path):
    c = _client_with([{"ok": True, "mode": "explain", "answer": "This image is real."}], monkeypatch)
    img = tmp_path / "f.png"
    Image.new("RGB", (8, 8)).save(img)
    expl, consistent = asyncio.run(c.explain(img, "Blending", 0.1, "REAL"))
    assert expl == "This image is real." and consistent is True
    assert json.loads(c._proc.stdin.sent)["mode"] == "explain"
