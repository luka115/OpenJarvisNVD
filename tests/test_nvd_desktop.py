from unittest.mock import MagicMock

import pytest


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt5.QtWidgets")
    from examples import nvd_desktop as gui

    app = gui.W.QApplication.instance() or gui.W.QApplication([])
    assert app.platformName() == "offscreen"
    w = gui.Window()
    w.controls()
    yield w, gui
    w.close()


def test_chat(ui, monkeypatch):
    w, g = ui
    server = MagicMock()
    server.__enter__.return_value.process.poll.return_value = None
    monkeypatch.setattr(g.nvd, "session", lambda *a, **kw: server)
    call = MagicMock(return_value="test answer")
    monkeypatch.setattr(g, "chat", call)
    assert not w.send_btn.isEnabled()
    w.toggle()
    w.pending.result(3)
    w.tick()
    w.input.setText("hello")
    w.send()
    w.pending.result(3)
    w.tick()
    assert call.call_args.kwargs["allow_changes"] is False
    assert "test answer" in w.chatlog.toPlainText()
    w.clear_chat()
    assert not w.chatlog.toPlainText()
    w.toggle()
    server.__exit__.assert_called_once()


def test_review(ui, monkeypatch):
    w, g = ui
    w.draft.setText("sample note")
    for yes in (False, True):
        monkeypatch.setattr(g, "approve", MagicMock(return_value=yes))
        w.mutate("save")
        w.search()
        assert ("sample note" in w.records.toPlainText()) == yes


def test_pages(ui, monkeypatch):
    w, g = ui
    monkeypatch.setattr(g, "collect", lambda: {})
    w.select(1)
    w.period.setCurrentIndex(1)
    assert w.refresh.isActive()
    w.select(3)
    assert not w.refresh.isActive()
    w.add()
    w.show_jobs()
    w.jobs.setCurrentRow(0)
    w.cancel()
    assert w.jobs.count() == 1
    w.select(4)
    assert "RAM" in w.resources.text()
