import json
from unittest.mock import Mock

from examples import nvd_retest as retest


def test_retest(tmp_path, monkeypatch):
    engine = Mock(
        folder=tmp_path,
        model="test",
        trace=[{"stop": "length", "content": "partial"}],
        timing={},
    )
    engine.guard.samples = []
    generate = Mock(return_value="partial")
    monkeypatch.setattr(retest, "generate_text", generate)
    retest.evaluate(engine)
    assert generate.call_count == engine.reset.call_count == 2
    for n in (8, 9):
        r = json.loads((tmp_path / f"{n}.json").read_text())
        assert r["stop"] == "length" and r["settings"]["context"] == 16384
        assert r["settings"]["max_tokens"] == 12000 and r["thinking_budget"] == 8000
        assert r["settings"]["timeout"] == 1800
