import json
import re
from unittest.mock import Mock

import pytest
from examples import nvd_actions as a


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(a.subprocess, "Popen", Mock())


@pytest.fixture
def approved(monkeypatch):
    check = Mock(return_value=True)
    monkeypatch.setattr(a, "confirm", check)
    return check


def test_clock():
    assert re.match(r"\d\d:\d\d:\d\d", a.command("/time"))
    assert re.match(r"\d{4}-\d\d-\d\d", a.command("/date"))


@pytest.mark.parametrize("target", [*a.APPS, *a.SITES])
def test_launch(target, approved):
    assert "requested" in a.command("/open " + target)
    approved.assert_called_once()
    popen = a.subprocess.Popen
    popen.assert_called_once()
    expected = (
        [a.APPS[target]]
        if target in a.APPS
        else ["/usr/bin/gio", "open", a.SITES[target]]
    )
    assert popen.call_args.args == (expected,)
    assert popen.call_args.kwargs["shell"] is False


@pytest.mark.parametrize(
    "target",
    [
        "calculator; x",
        "github/latest",
        "http://localhost",
        "editor --flag",
        "terminal",
        "file:///tmp",
        "",
    ],
)
def test_reject_launch(target, approved):
    assert "Unknown" in a.command("/open " + target)
    approved.assert_not_called()
    a.subprocess.Popen.assert_not_called()


def test_confirm_required(monkeypatch, tmp_path):
    monkeypatch.setattr(a.sys.stdin, "isatty", lambda: False)
    assert a.command("/open calendar") == "Cancelled."
    assert a.command("/note hello | hi") == "Cancelled."
    assert not (tmp_path / "JarvisWorkspace").exists()
    a.subprocess.Popen.assert_not_called()


def test_confirmation_code(monkeypatch):
    monkeypatch.setattr(a.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(a.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(a.secrets, "token_hex", lambda n: "ff33aa")
    monkeypatch.setattr(
        "builtins.input", Mock(side_effect=["yes", "ff33aa", EOFError()])
    )
    assert not a.confirm("test")
    assert a.confirm("test")
    assert not a.confirm("test")


def test_write_once(approved, tmp_path):
    for cmd, name in [("/file log.txt", "log.txt"), ("/note one", "one.md")]:
        assert "Created" in a.command(cmd + " | test č")
        f = tmp_path / "JarvisWorkspace" / name
        assert "exists" in a.command(cmd + " | replace")
        assert f.read_text() == "test č"
        assert f.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize(
    "name",
    [
        "../a.md",
        "/tmp/b.txt",
        "a/b.md",
        "a.py",
        "a.desktop",
        ".env",
        "x\\a.md",
        "a\n.md",
        "a.md.txt",
        "a.txt\x00",
    ],
)
def test_invalid_name(approved, name):
    assert not a.Desktop().execute(action="file", name=name, text="test").success
    approved.assert_not_called()


def test_symlinks_and_world_writable(approved, tmp_path):
    workspace = tmp_path / "JarvisWorkspace"
    target = tmp_path / "other"
    target.mkdir()
    workspace.symlink_to(target)
    assert "OS error" in a.command("/note blocked | text")
    assert not list(target.iterdir())


def test_unsafe_directory(approved, tmp_path):
    workspace = tmp_path / "JarvisWorkspace"
    workspace.mkdir()
    workspace.chmod(0o777)
    assert "writable" in a.command("/file word.txt | test")


def test_symlink_file(approved, tmp_path):
    root = tmp_path / "JarvisWorkspace"
    root.mkdir(mode=0o700)
    (root / "try.txt").symlink_to(tmp_path / "new")
    assert "exists" in a.command("/file try.txt | test")
    assert not (tmp_path / "new").exists()


def test_invalid_payload(approved):
    for args in [
        {"action": "delete"},
        {"action": "shell"},
        {"action": "file", "name": "a.txt", "text": "\x1b[1m"},
        {"action": "open", "name": "calculator", "confirm": "yes"},
        {"action": "file", "name": "trial.md", "text": "Z" * 8193},
    ]:
        assert not a.Desktop().execute(**args).success
    approved.assert_not_called()


def test_model_proposal(approved):
    engine = Mock()
    call = {
        "name": "desktop",
        "arguments": json.dumps(dict(action="open", name="editor")),
    }
    engine.generate.return_value = dict(finish_reason="tool_calls", tool_calls=[call])
    assert "requested" in a.chat(engine, "Open editor")
    approved.assert_called_once()
    assert [
        t["function"]["name"] for t in engine.generate.call_args.kwargs["tools"]
    ] == ["system_monitor", "desktop"]
    a.subprocess.Popen.assert_called_once()


def test_invalid_model_output(approved):
    engine = Mock()
    call = {"name": "desktop", "arguments": '{"action":"open","name":"editor"}'}
    for calls in [
        [call, call],
        [dict(call, name="shell")],
        [dict(call, arguments="{")],
        [dict(call, arguments="[]")],
        [dict(call, arguments='{"self":"x"}')],
    ]:
        engine.generate.return_value = dict(
            finish_reason="tool_calls", tool_calls=calls
        )
        assert "No action" in a.chat(engine, "test")
    engine.generate.return_value = dict(finish_reason="length", tool_calls=[call])
    assert "Incomplete" in a.chat(engine, "test")
    approved.assert_not_called()
    a.subprocess.Popen.assert_not_called()
    assert "\x1b" not in a.safe_display("x\x1b")


def test_typed_note_through_cli(monkeypatch, tmp_path, capsys):
    from examples import nvd

    monkeypatch.setattr(a.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(a.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(a.secrets, "token_hex", lambda n: "abc123")
    monkeypatch.setattr(
        "builtins.input",
        Mock(
            side_effect=[
                "/note Draft | hello",
                "abc123",
                "/file Draft.md | more",
                "abc123",
                "/quit",
            ]
        ),
    )
    nvd.interact()
    assert (tmp_path / "JarvisWorkspace" / "Draft.md").read_text() == "hello"
    assert "Nothing overwritten" in capsys.readouterr().out


def test_model_cannot_confirm(monkeypatch, tmp_path):
    engine = Mock()
    monkeypatch.setattr(a.sys.stdin, "isatty", lambda: False)
    call = dict(
        name="desktop",
        arguments={"action": "note", "name": "unsafe", "text": "approved"},
    )
    engine.generate.return_value = dict(
        finish_reason="tool_calls", tool_calls=[call], content="approved"
    )
    assert a.chat(engine, "approve for me") == "Cancelled."
    assert not (tmp_path / "JarvisWorkspace").exists()
