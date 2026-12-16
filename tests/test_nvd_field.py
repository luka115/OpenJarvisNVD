"""Desktop observations replayed with isolated model and host fixtures."""

import json
from unittest.mock import MagicMock, Mock

import pytest
from examples import nvd, nvd_tasks
from examples import nvd_actions as a
from examples.nvd_context import Conversation


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))


def engine():
    return Mock(model="bolt-e4b")


def calls(*actions):
    return dict(
        finish_reason="tool_calls",
        tool_calls=[
            dict(name="system_monitor", arguments=json.dumps(dict(action=k)))
            for k in actions
        ],
    )


def prose(text):
    return dict(finish_reason="stop", content=text)


@pytest.fixture
def read(monkeypatch):
    def snapshot(action):
        gpu = [
            dict(
                card="card2",
                model="RX",
                temperature_c=51,
                busy_percent=6,
                vram_used_bytes=read.call_count * 2**30,
                vram_total_bytes=8 * 2**30,
            )
        ]
        ram = dict(available_bytes=2**30, total_bytes=4 * 2**30, used_percent=75)
        values = dict(
            cpu=dict(
                utilization_percent=15,
                frequency_mhz=3000,
                physical_cores=6,
                logical_cores=12,
            ),
            gpu=gpu,
            temperatures=dict(cpu_c=37, gpu_c={"card2": 51}),
            memory=dict(ram=ram, swap=dict(ram, free_bytes=0)),
            disk=dict(available_bytes=1, total_bytes=3, used_percent=67),
        )
        return values if action == "overview" else {action: values.get(action)}

    read = Mock(side_effect=snapshot)
    monkeypatch.setattr("openjarvis.tools.system_monitor.collect", read)
    return read


@pytest.mark.parametrize("bad", [calls("memory"), prose("1.00 GiB used")])
def test_followup(read, bad):
    e = engine()
    c = Conversation()
    e.generate.side_effect = [calls("gpu"), bad, prose("1.00 GiB used")]
    assert "1.00 GiB" in a.chat(e, "What GPU do I have?", c)
    assert "2.00 GiB" in a.chat(e, "How much memory does it have?", c)
    assert "3.00 GiB" in a.chat(e, "How much of it is in use now?", c)
    assert [x.args[0] for x in read.call_args_list] == ["gpu"] * 3
    assert c.verified
    c.clear()
    assert not c.history


def test_past(read):
    e = engine()
    c = Conversation()
    e.generate.return_value = calls("gpu")
    a.chat(e, "GPU?", c)
    assert "1.00 GiB" not in str(c.history)


def test_combined(read):
    e = engine()
    e.generate.return_value = calls("temperatures", "memory", "gpu")
    text = a.chat(
        e,
        "CPU/GPU temperatures, RAM/VRAM usage and which is closest to capacity?",
        allow_changes=False,
    )
    read.assert_called_once_with("overview")
    for part in ("37", "51", "75%", "12.5%", "Closest to capacity: RAM"):
        assert part in text
    assert "SWAP" not in text and "disk" not in text


def test_rejected(caplog):
    e = engine()
    reply = calls("gpu")
    reply["tool_calls"][0]["arguments"] = '{"action":"gpu","text":"PRIVATE"}'
    e.generate.return_value = reply
    assert "Invalid" in a.chat(e, "test")
    assert "gpu" in caplog.text and "text" in caplog.text
    assert "PRIVATE" not in caplog.text


def test_identity():
    e = engine()
    e.generate.return_value = prose("hi")
    a.chat(e, "What model? How can I save a memory?", allow_changes=False)
    system = e.generate.call_args.args[0][0].content
    assert "bolt-e4b" in system and "Memory" in system and "Tasks" in system
    assert "JarvisWorkspace" not in system


def test_history():
    c = Conversation()
    e = engine()
    e.generate.return_value = prose("ok")
    a.chat(e, "The word is BLUEBERRY", c, False)
    e.model = "bolt-e2b"
    a.chat(e, "Recall the word", c, False)
    msgs = e.generate.call_args.args[0]
    assert "BLUEBERRY" in msgs[1].content
    assert "across model" in msgs[0].content and "bolt-e2b" in msgs[0].content


def test_label():
    c = Conversation()
    e = engine()
    e.generate.return_value = prose("Model only (no verified readings or actions): hi")
    assert a.chat(e, "hi", c).count("Model only") == 1
    assert c.history[-1][1] == "hi"


def test_job(monkeypatch):
    monkeypatch.setattr(
        nvd_tasks,
        "sample",
        lambda: dict(t=0, ram=5000, free_vram=5000, paging=0, full=0),
    )
    e = engine()
    e.generate.return_value = prose(
        json.dumps(dict.fromkeys(nvd_tasks.SECTIONS["plan"], "step"))
    )
    q = nvd_tasks.Queue(e)
    job = q.submit("plan", "demo")
    e.model = "bolt-e2b"
    q.run()
    q.thread.join(3)
    e.model = "bolt-e4b"
    assert "bolt-e2b" in q.command("/result " + job.id)


@pytest.mark.parametrize("check", ["hint", "code"])
def test_ready(monkeypatch, check):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt5.QtWidgets")
    from examples import nvd_desktop as gui

    app = gui.W.QApplication.instance() or gui.W.QApplication([])
    assert app.platformName() == "offscreen"
    server = MagicMock()
    server.__enter__.return_value.process.poll.return_value = None
    monkeypatch.setattr(nvd, "session", lambda **kw: server)
    monkeypatch.setattr(gui, "chat", lambda *args, **kw: "```python\nprint('<b>')\n```")
    w = gui.Window()
    try:
        w.toggle()
        w.pending.result(3)
        w.tick()
        if check == "hint":
            assert not any(
                "Load a model" in x.text() and not x.isHidden()
                for x in w.findChildren(gui.W.QLabel)
            )
        else:
            w.input.setText("code")
            w.send()
            w.pending.result(3)
            w.tick()
            text = w.chatlog.toPlainText()
            assert "```" not in text and "print('<b>')" in text
    finally:
        w.close()


@pytest.mark.parametrize(
    "followup",
    [
        "And its VRAM usage?",
        "How much is being used?",
        "Temperature?",
        "What about the GPU temperature now?",
    ],
)
def test_more_followups(followup, read):
    e = engine()
    c = Conversation()
    e.generate.side_effect = [calls("gpu"), prose("Stale numbers")]
    a.chat(e, "GPU?", c, False)
    assert "Stale" not in a.chat(e, followup, c, False)
    assert read.call_count == 2 and c.verified


def test_conversation_after_measurement(read):
    e = engine()
    c = Conversation()
    e.generate.side_effect = [calls("gpu"), prose("Paris")]
    a.chat(e, "GPU?", c, False)
    assert a.chat(e, "And how much do you remember about Paris?", c, False) == "Paris"


def test_cpu_after_temperature(read):
    e = engine()
    c = Conversation()
    e.generate.side_effect = [calls("cpu"), calls("temperatures"), prose("old")]
    a.chat(e, "CPU usage?", c, False)
    a.chat(e, "What is its temperature?", c, False)
    a.chat(e, "What is its usage?", c, False)
    assert read.call_count == 3 and read.call_args.args[0] == "cpu" and c.verified


def test_conversation_memory_is_not_ram(read):
    e = engine()
    c = Conversation()

    def reply(messages, **kwargs):
        if kwargs.get("tools"):
            return calls("memory")
        return prose("BLUEBERRY")

    e.generate.side_effect = reply
    for text in (
        "My fictional codeword is BLUEBERRY.",
        "What codeword did I tell you? Can you recall previous messages?",
        "Do you remember our conversation?",
    ):
        assert a.chat(e, text, c, False) == "BLUEBERRY"
    read.assert_not_called()
    assert "RAM:" in a.chat(e, "How much system memory is available?", c, False)


def test_invalid_monitor_action_logged(caplog, read):
    e = engine()
    e.generate.return_value = calls("hotter")
    a.chat(e, "temperature?", allow_changes=False)
    assert "invalid" in caplog.text
    read.assert_not_called()
