"""Offline tests for the local assistant, without loading a model."""

import json
from unittest.mock import Mock

import pytest
from examples.monitor_chat import MODEL, ask, measurements


def test_ordinary_chat():
    engine = Mock()
    engine.generate.return_value = {"content": "Hi"}
    assert ask(engine, "Hello").content == "Hi"
    kwargs = engine.generate.call_args.kwargs
    assert kwargs["model"] == MODEL
    assert [t["function"]["name"] for t in kwargs["tools"]] == ["system_monitor"]


@pytest.mark.parametrize("reply", ["Uptime: 1h 2m 3s", "Running for 11 days"])
def test_verified_reply(monkeypatch, reply):
    monkeypatch.setattr(
        "openjarvis.tools.system_monitor.collect",
        lambda action: {"uptime": {"seconds": 3723.1}},
    )
    engine = Mock()
    engine.generate.side_effect = [
        {
            "tool_calls": [
                {"name": "system_monitor", "arguments": '{"action":"uptime"}'}
            ]
        },
        {"content": reply},
    ]
    result = ask(engine, "How long since boot?")
    assert result.tool_results[0].success
    assert json.loads(result.tool_results[0].content) == ["Uptime: 1h 2m 3s"]
    assert "11 days" not in result.content
    assert result.content.endswith("Uptime: 1h 2m 3s")
    assert bool(result.metadata.get("source_fallback")) == ("11 days" in reply)


def test_forbidden_tool():
    engine = Mock()
    engine.generate.side_effect = [
        {"tool_calls": [{"name": "shell_exec", "arguments": "{}"}]},
        {"content": "Done"},
    ]
    result = ask(engine, "Run a command")
    assert not result.tool_results[0].success
    assert "Done" not in result.content


def test_display():
    rows = measurements(
        {
            "disk": {
                "available_bytes": 2**30,
                "total_bytes": 3 * 2**30,
                "used_percent": 66.7,
            },
            "gpu": [],
            "network": {},
            "cpu": None,
        }
    )
    assert "1.00 GiB available of 3.00 GiB" in rows[0]
    assert all("unavailable" in row for row in rows[1:])
