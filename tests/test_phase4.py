"""Offline checks for workload isolation, resumption and local engine lifecycle."""

import asyncio
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from examples import phase4
from examples.phase4_llama import Standalone

from openjarvis.resource_guard import Pressure


def test_background_resume(tmp_path, monkeypatch):
    old = tmp_path / "old"
    old.mkdir()
    prompts = [
        line.split("\t")[-1]
        for line in Path(phase4.__file__)
        .with_name("background_cases.tsv")
        .read_text()
        .splitlines()
    ]
    rows = [
        dict(prompt=p, model="local", error=e)
        for p, e in zip(prompts, [None, "Pressure"])
    ]
    rows.append(
        dict(prompt=prompts[2], model="local", error=None, trace=[{"stop": "length"}])
    )
    (old / "background.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    fake = Mock(spec=["model"], model="local")
    runner = Mock(return_value={"latency": 0.1, "error": None})
    monkeypatch.setattr(phase4, "run", runner)
    phase4.suite(fake, tmp_path, interactive=False, resume=old)
    assert [c.args[1][-1] for c in runner.call_args_list] == prompts[1:]
    assert not any(c.kwargs["monitor"] for c in runner.call_args_list)
    assert not (tmp_path / "monitor.jsonl").exists()
    fake.model = "other"
    with pytest.raises(ValueError):
        phase4.suite(fake, tmp_path, resume=old)


def test_stop_at_first_pressure(tmp_path, monkeypatch):
    runner = Mock(return_value={"latency": 0.1, "error": "Pressure"})
    monkeypatch.setattr(phase4, "run", runner)
    phase4.suite(Mock(), tmp_path)
    runner.assert_called_once()
    assert not (tmp_path / "monitor.jsonl").exists()


def test_standalone_timing_and_cleanup(tmp_path):
    session = Standalone(
        "local", __file__, __file__, tmp_path, 99, settings=phase4.Settings(timeout=180)
    )
    assert session.settings.timeout == 180
    session.process = Mock()
    session.process.poll.return_value = None
    session.log = Mock()
    session.engine = Mock()

    def generate(*args, **kwargs):
        session.timing = {
            "predicted_ms": 12,
            "predicted_n": 3,
            "prompt_ms": 1,
            "prompt_n": 7,
        }
        return {"content": "ok"}

    session.engine.generate.side_effect = generate

    async def run(request):
        return await request()

    session.guard.run = run
    try:
        assert session.generate([])["content"] == "ok"
        assert session.trace[0]["eval_duration"] == 12000000
        assert session.trace[0]["prompt_eval_count"] == 7
    finally:
        session.__exit__()
    session.process.terminate.assert_called_once()
    session.engine.close.assert_called_once()


def test_no_launch_on_unsafe_preflight(tmp_path, monkeypatch):
    session = Standalone("local", __file__, __file__, tmp_path, 99)
    monkeypatch.setattr("openjarvis.monitor_runtime.Session.loaded", lambda self: [])

    async def unsafe(*args, **kwargs):
        raise Pressure("stop")

    session.guard.run = unsafe
    with pytest.raises(Pressure):
        session.__enter__()
    assert session.process is None
    assert session.log.closed


def test_cancel_only_private_server(tmp_path):
    session = Standalone("local", __file__, __file__, tmp_path, 99)
    session.process = Mock()
    session.process.poll.return_value = None
    session.engine = Mock()
    session.engine.generate.side_effect = asyncio.CancelledError()

    async def run(request):
        return await request()

    session.guard.run = run
    with pytest.raises(asyncio.CancelledError):
        session.generate([])
    session.process.terminate.assert_called_once()
    session.client.close()


@pytest.mark.parametrize("reason", ["length", "stop"])
def test_ollama_continuation_signal(reason, monkeypatch):
    monkeypatch.setattr(phase4.Session, "generate", lambda *args: {"content": "answer"})
    session = phase4.BenchmarkOllama("local")
    try:
        session.trace.append({"stop": reason})
        result = session.generate([])
        assert (result.get("finish_reason") == "length") == (reason == "length")
    finally:
        session.client.close()
