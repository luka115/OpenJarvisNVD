from unittest.mock import Mock

import pytest
from examples import nvd_actions

from openjarvis.resource_guard import Guard, Pressure


def sample(t, ram=2500, free=4000, full=0, paging=0):
    return dict(t=t, ram=ram, free_vram=free, full=full, paging=paging, swap=4000)


def test_cold_and_dynamic_thresholds(capsys):
    with pytest.raises(Pressure, match="900.*2200.*VRAM.*100.*3072"):
        Guard().check(sample(0, 900, 100), True)
    g = Guard()
    g.check(sample(0))
    assert not capsys.readouterr().err
    g.check(sample(1, 1000, 300, 5, 20))
    warning = capsys.readouterr().err
    for name in [
        "swap activity",
        "20.0",
        "16",
        "available RAM",
        "full PSI",
        "GPU-wide",
    ]:
        assert name in warning
    with pytest.raises(Pressure, match="swap activity"):
        g.check(sample(4, 900, 300, 5, 80))


def test_read_only_pair_and_mixed_calls(monkeypatch):
    engine = Mock()

    def call(name, action):
        return {"name": name, "arguments": {"action": action}}

    engine.generate.return_value = dict(
        finish_reason="tool_calls",
        tool_calls=[call("system_monitor", "memory"), call("system_monitor", "gpu")],
    )
    fake = Mock(
        side_effect=[
            Mock(success=True, content='["RAM"]'),
            Mock(success=True, content='["GPU"]'),
        ]
    )
    monkeypatch.setattr(nvd_actions.ChatMonitor, "execute", fake)
    assert nvd_actions.chat(engine, "both") == "RAM\nGPU"
    engine.generate.return_value["tool_calls"][1] = call("desktop", "time")
    assert "Invalid" in nvd_actions.chat(engine, "both")
    assert fake.call_count == 2
