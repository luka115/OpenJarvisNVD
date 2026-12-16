"""Offline integration, benchmark accounting and model ownership checks."""

import json
from unittest.mock import Mock

import pytest
from examples.monitor_bench import rate
from examples.monitor_chat import display, measurements
from examples.monitor_report import report
from examples.monitor_score import score

from openjarvis.monitor_runtime import Session
from openjarvis.resource_guard import Pressure


def record():
    return dict(
        actions="cpu",
        labels="CPU usage",
        group="direct",
        error=None,
        trace=[
            dict(
                calls=[dict(name="system_monitor", arguments='{"action":"cpu"}')],
                load_duration=0,
                first_output_s=1,
            )
        ],
        cold=False,
        latency=2,
        samples=[],
        gen_tps=None,
        prompt_tps=None,
        tools=[dict(success=True, content=json.dumps(["CPU usage: 32%"]))],
        raw="CPU usage: 99%",
        final="Unverified reply. Monitor readings:\nCPU usage: 32%",
        fallback=True,
    )


def test_source_fallback_does_not_credit_raw():
    result = score(record())
    assert result["raw"] is None and result["final"] and result["complete"]
    assert result["action"] and result["tool"]


def test_wrong_action():
    r = record()
    r.update(actions="memory", labels="RAM")
    assert not score(r)["complete"] and not score(r)["action"]


def test_unknown_and_incomplete():
    result = report([record(), dict(error="TimeoutError", samples=[])])
    assert result["errors"] == 1 and result["completed"] == 1
    assert result["raw"] == dict(yes=0, total=1, unscored=0)
    assert result["raw_fidelity"] == dict(yes=0, total=1, unscored=1)
    assert result["cold"]["median_s"] is None


def test_no_tool_and_missing_sensor():
    assert "no verified" in display(Mock(tool_results=[], content="wrong"))
    assert all(
        "unavailable" in s
        for s in measurements({"temperatures": {"cpu_c": None, "gpu_c": None}})
    )


def test_rates():
    assert rate([{"eval_count": 20, "eval_duration": 2_000_000_000}], "eval") == 10
    assert rate([], "eval") is None


def fake_session(monkeypatch, models):
    client = Mock()
    client.get.return_value.raise_for_status.return_value.json.return_value = {
        "models": [{"name": "local:1", "details": {}}]
    }
    monkeypatch.setattr("openjarvis.monitor_runtime.httpx.Client", lambda **kw: client)
    session = Session("local:1")
    session.loaded = Mock(return_value=models)
    return session


def test_refuse_existing(monkeypatch):
    session = fake_session(monkeypatch, [{"name": "local:1"}])
    with pytest.raises(Pressure), session:
        pytest.fail()
    session.client.post.assert_not_called()


@pytest.mark.parametrize("other", [True, False])
def test_release_only_own(monkeypatch, other):
    with fake_session(monkeypatch, []) as session:
        session.owned = True
        session.loaded.return_value = [{"name": "other" if other else "local:1"}]
    assert session.client.post.called != other


def test_stream_timing(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    session = fake_session(monkeypatch, [])
    client = Mock()
    response = Mock()

    async def chunks():
        yield '{"message":{"content":"Hi"}}'
        yield '{"done":true,"eval_count":1,"eval_duration":5000}'

    response.aiter_lines = chunks
    stream = AsyncMock()
    stream.__aenter__.return_value = response
    client.stream.return_value = stream
    transport = AsyncMock()
    transport.__aenter__.return_value = client
    monkeypatch.setattr(
        "openjarvis.monitor_runtime.httpx.AsyncClient", lambda **kw: transport
    )
    result = asyncio.run(session._stream({}))
    assert result["content"] == "Hi"
    assert session.trace[0]["first_output_s"] is not None
    assert session.trace[0]["eval_count"] == 1
    stream.__aexit__.assert_awaited_once()


def test_no_tool_matrix():
    r = record()
    r.update(actions="-", group="chat", fallback=False)
    assert score(r)["unnecessary"]
    r["trace"][0]["calls"] = []
    assert score(r)["tool"] and not score(r)["unnecessary"]


def test_plain_mode():
    from examples.monitor_chat import ask

    engine = Mock()
    engine.generate.return_value = {"content": "Hello"}
    assert ask(engine, "Hi", monitor=False).content == "Hello"
    assert not engine.generate.call_args.kwargs.get("tools")
