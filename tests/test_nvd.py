from unittest.mock import MagicMock

import pytest
from examples import nvd


@pytest.fixture
def backend(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    for file in ["engine/llama-b13360/llama-server", "q4-llama.gguf", "q9-llama.gguf"]:
        path = tmp_path / "phase4" / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    fake = MagicMock()
    monkeypatch.setattr(nvd, "Standalone", fake)
    return fake


@pytest.mark.parametrize("bg", [True, False])
def test_session(backend, bg):
    with nvd.session(bg):
        a = backend.call_args
        assert a.args[0] == ("qwen3.5:9b" if bg else "qwen3.5:4b")
        assert a.args[2].name == ("q9-llama.gguf" if bg else "q4-llama.gguf")
        assert a.kwargs["settings"].think == bg
        with pytest.raises(RuntimeError, match="active"):
            with nvd.session():
                pytest.fail()
    backend.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize("end", ["/quit", EOFError(), KeyboardInterrupt()])
def test_cleanup(backend, monkeypatch, end):
    monkeypatch.setattr("sys.argv", ["jarvis-nvd"])
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=[end]))
    assert nvd.main() == (130 if isinstance(end, KeyboardInterrupt) else 0)
    backend.return_value.__exit__.assert_called_once()


def test_missing_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        with nvd.session():
            pytest.fail()
