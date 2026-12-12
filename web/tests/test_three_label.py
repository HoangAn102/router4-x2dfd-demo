"""V7 B2: three-label display fields (score and binary verdict unchanged)."""
import pytest

from web.backend.app.config import settings
from web.model_worker.x2dfd_client import three_label_fields


def test_on_by_default_and_off_switch(monkeypatch):
    assert settings.THREE_LABEL_ENABLED is True
    monkeypatch.setattr(settings, "THREE_LABEL_ENABLED", False)
    assert three_label_fields(0.5) == {}


@pytest.mark.parametrize("score,label", [
    (0.0, "REAL"), (0.11757213, "REAL"), (0.11757214, "UNCERTAIN"), (0.4610168, "UNCERTAIN"),
    (0.8976952, "UNCERTAIN"), (0.8976953000000001, "FAKE"), (1.0, "FAKE"),
])
def test_boundaries(monkeypatch, score, label):
    monkeypatch.setattr(settings, "THREE_LABEL_ENABLED", True)
    f = three_label_fields(score)
    assert f["verdict_3"] == label
    assert f["three_label_thresholds"] == {"t_low": 0.11757214, "t_high": 0.8976953000000001}


def test_thresholds_match_dev_artifact():
    import json
    from pathlib import Path
    p = Path("/home/aiotlab/hoangan/eval_runs/v6/fpr_op/result.json")
    if not p.exists():
        pytest.skip("DEV artifact not on this machine")
    t = json.loads(p.read_text())["thresholds"]["frame"]["P0"]
    assert t["t_low"] == settings.THREE_LABEL_T_LOW and t["t_high"] == settings.THREE_LABEL_T_HIGH
