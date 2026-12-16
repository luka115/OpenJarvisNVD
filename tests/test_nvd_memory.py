from unittest.mock import Mock

import pytest
from examples import nvd
from examples import nvd_memory as m


@pytest.fixture(autouse=True)
def fake(tmp_path, monkeypatch):
    home = tmp_path / "dev"
    monkeypatch.setenv("OPENJARVIS_HOME", str(home))
    monkeypatch.setattr(m, "confirm", Mock(return_value=True))
    return home


def request(text):
    return m.memory("/memory " + text)


def test_lifecycle(fake):
    assert request("save Test Straße 🌱") == "Saved memory 1."
    assert request("save Fake item") == "Saved memory 2."
    assert request("list") == "2  Fake item\n1  Test Straße 🌱"
    assert request("search STRASSE") == "1  Test Straße 🌱"
    assert request("forget 1") == "Forgot memory 1."
    assert request("list") == "2  Fake item"
    assert request("forget 1") == "Memory not found."
    assert "Duplicate" in request("save Fake item")
    assert request("save Third item") == "Saved memory 3."
    assert request("search Straße") == "No matching memories."
    assert (fake / "memory").stat().st_mode & 0o777 == 0o700
    assert (fake / "memory/explicit.sqlite3").stat().st_mode & 0o777 == 0o600


def test_sql_literal(fake):
    body = "example %_ '); DROP TABLE memories; --"
    request("save " + body)
    request("save unrelated")
    assert request("search %_") == "1  " + body
    assert "unrelated" in request("list")


def test_denial(fake):
    m.confirm.return_value = False
    assert request("save red") == "Cancelled."
    assert not fake.exists()
    m.confirm.return_value = True
    request("save green")
    m.confirm.return_value = False
    assert request("forget 1") == "Cancelled."
    assert "green" in request("list")


@pytest.mark.parametrize(
    "bad",
    [
        "save",
        "list x",
        "forget",
        "forget -1",
        "forget 1 OR 1",
        "forget 1 2",
        "forget *",
        "search",
        "save a\x1b",
        "save " + "a" * 8200,
        "clear",
    ],
)
def test_bad_request(fake, bad):
    assert request(bad) == m.HELP
    m.confirm.assert_not_called()
    assert not fake.exists()


def test_excludes_git(fake):
    (fake.parent / ".git").mkdir()
    assert "unavailable" in request("save fake")
    assert not fake.exists()


@pytest.mark.parametrize("kind", ["folder", "file", "hardlink", "permissions"])
def test_resists_link_or_unsafe_mode(fake, kind):
    fake.mkdir(mode=0o700)
    root = fake / "memory"
    other = fake.parent / "fake.txt"
    other.write_text("unchanged")
    if kind == "folder":
        root.symlink_to(fake.parent)
    else:
        root.mkdir(mode=0o700)
        dest = root / "explicit.sqlite3"
        if kind == "file":
            dest.symlink_to(other)
        if kind == "hardlink":
            dest.hardlink_to(other)
        if kind == "permissions":
            root.chmod(0o755)
    assert "unavailable" in request("save fake")
    assert other.read_text() == "unchanged"


@pytest.mark.parametrize("background", [True, False])
def test_commands_do_not_enter_prompt(fake, monkeypatch, capsys, background):
    engine = Mock()
    monkeypatch.setattr(
        "builtins.input",
        Mock(side_effect=["/memory save fake", "/memory list", "/quit"]),
    )
    nvd.interact(engine, background)
    engine.generate.assert_not_called()
    assert "1  fake" in capsys.readouterr().out
