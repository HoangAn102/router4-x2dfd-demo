"""V5 option C: in-process store of background explanations, keyed by request_id (TTL + size cap).

Lost on restart (status unknown ⇒ 404). Single uvicorn worker (GpuLock invariant) ⇒ a module-level store is enough.
"""
import time
from collections import OrderedDict
from typing import Dict, Optional

from web.backend.app.config import settings


class ExplanationStore:
    def __init__(self, ttl_s: Optional[float] = None, max_items: Optional[int] = None, clock=time.monotonic):
        self.ttl_s = settings.EXPLANATION_CACHE_TTL_S if ttl_s is None else ttl_s
        self.max_items = settings.EXPLANATION_CACHE_MAX if max_items is None else max_items
        self.clock = clock
        self._items: "OrderedDict[str, Dict]" = OrderedDict()

    def _prune(self):
        now = self.clock()
        for rid in [r for r, v in self._items.items() if now - v["t"] > self.ttl_s]:
            del self._items[rid]
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)

    def _set(self, request_id: str, **fields):
        self._items[request_id] = dict(t=self.clock(), **fields)
        self._items.move_to_end(request_id)
        self._prune()

    def set_pending(self, request_id: str, verdict: str):
        self._set(request_id, status="pending", verdict=verdict, explanation=None, explanation_consistent=None)

    def set_partial(self, request_id: str, verdict: str, partial: str):
        """V6 streaming: text generated so far (display only; the final text comes with set_ready)."""
        self._set(request_id, status="streaming", verdict=verdict, explanation=None, explanation_consistent=None,
                  partial=partial)

    def set_ready(self, request_id: str, verdict: str, explanation: Optional[str], consistent: Optional[bool]):
        self._set(request_id, status="ready", verdict=verdict, explanation=explanation,
                  explanation_consistent=consistent)

    def set_failed(self, request_id: str, verdict: str, error: str):
        self._set(request_id, status="failed", verdict=verdict, explanation=None, explanation_consistent=None,
                  error=error[:300])

    def get(self, request_id: str) -> Optional[Dict]:
        self._prune()
        v = self._items.get(request_id)
        return None if v is None else {k: x for k, x in v.items() if k != "t"}


STORE = ExplanationStore()
