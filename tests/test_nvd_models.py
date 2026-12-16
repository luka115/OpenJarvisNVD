import asyncio
from unittest.mock import MagicMock

import pytest
from examples import nvd, phase4_llama

from openjarvis.resource_guard import Pressure


@pytest.mark.parametrize("choice,layers", [("e2b", 99), ("e4b", 41)])
def test_presets(tmp_path, monkeypatch, choice, layers):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    root = tmp_path / "phase4"
    server = root / "engine/llama-b13360/llama-server"
    server.parent.mkdir(parents=True)
    server.touch()
    (root / f"Nemotron-3.5-Bolt-{choice.upper()}-Q4_K_M.gguf").touch()
    fake = MagicMock()
    monkeypatch.setattr(nvd, "Standalone", fake)
    with nvd.session(model=choice):
        args = fake.call_args
        assert args.args[0] == "bolt-" + choice
        assert args.args[4] == layers
        assert args.kwargs["settings"].think
        assert args.kwargs["reasoning_budget"] is None


def test_pre_cancel(tmp_path, monkeypatch):
    stop = MagicMock()
    spawn = MagicMock()
    s = phase4_llama.Standalone("bolt-e2b", __file__, __file__, tmp_path, 99, stop=stop)
    monkeypatch.setattr(phase4_llama.subprocess, "Popen", spawn)
    try:
        with pytest.raises(InterruptedError):
            asyncio.run(s._start(0))
        spawn.assert_not_called()
    finally:
        s.client.close()


def test_pace_gate(tmp_path, monkeypatch):
    s = phase4_llama.Standalone("bolt-e4b", __file__, __file__, tmp_path, 41)
    try:
        with pytest.raises(ValueError, match="size"):
            asyncio.run(s.pace())
        s.checkpoint = MagicMock()
        s.checkpoint.stat.return_value.st_size = 6180446624
        monkeypatch.setattr(
            phase4_llama,
            "sample",
            lambda: dict(ram=500, free_vram=8000, paging=0, t=0, full=0),
        )
        s.checkpoint.open.return_value.__enter__.return_value.tell.return_value = 0
        with pytest.raises(Pressure):
            asyncio.run(s.pace())
        s.checkpoint.open.return_value.__enter__.return_value.read.assert_not_called()
    finally:
        s.client.close()


@pytest.mark.parametrize("model,lazy", [("bolt-e4b", True), ("bolt-e2b", False)])
def test_mapping(tmp_path, monkeypatch, model, lazy):
    s = phase4_llama.Standalone(model, __file__, __file__, tmp_path, 41)
    s.log = MagicMock()
    spawn = MagicMock(side_effect=OSError)
    monkeypatch.setattr(phase4_llama.subprocess, "Popen", spawn)
    try:
        with pytest.raises(OSError):
            asyncio.run(s._start(0))
        cmd = spawn.call_args.args[0]
        assert ("--lazy-mode" in cmd) == lazy
        assert ("--override-tensor" in cmd) != lazy
        assert cmd[cmd.index("--load-mode") + 1] == ("mmap" if lazy else "none")
    finally:
        s.client.close()
