"""Opt-in Qt client. No listener, browser bridge, or automatic inference."""

import re
import sys
import sysconfig
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from examples import nvd, nvd_context, nvd_memory, nvd_tasks
from examples.monitor_chat import measurements
from examples.nvd_actions import chat
from PyQt5 import QtCore as C
from PyQt5 import QtGui as G
from PyQt5 import QtWidgets as W

from openjarvis.host_metrics import collect
from openjarvis.resource_guard import Pressure, sample

plugins = Path("/usr/lib") / sysconfig.get_config_var("MULTIARCH") / "qt5/plugins"
if plugins.is_dir():
    C.QCoreApplication.addLibraryPath(str(plugins))

STYLE = """
QWidget {background:#0f141b; color:#e9eff6; font:14px 'DejaVu Sans'}
#rail,#rail * {background:#151d27}
#brand {font:bold 24px 'DejaVu Sans'; color:#69def5}
#title {font:bold 24px 'DejaVu Sans'}
#small {color:#92a5bb; font-size:12px}
#status {color:#71e3d1; font-weight:bold}
#card {background:#17222e;border:1px solid #293948;border-radius:10px;
padding:14px;color:#a6edff;font-weight:bold}
QPushButton,QComboBox,QSpinBox {border:1px solid #344559;background:#1b2634;
border-radius:7px;padding:9px 13px}
QPushButton:hover {background:#263748;border-color:#54cce7}
QPushButton:disabled {color:#69798b}
QPushButton#primary {background:#65dbef;color:#0d1b24;border:0;font-weight:bold}
#rail QPushButton {text-align:left;border:0;padding:13px;color:#a6b8cc}
#rail QPushButton:checked {background:#20394a;color:#73e3f6;font-weight:bold}
QPlainTextEdit,QLineEdit,QListWidget {background:#131d28;border:1px solid #293949;
padding:12px;border-radius:9px;selection-background-color:#275574}
QLineEdit:focus,QPlainTextEdit:focus {border-color:#4eb9cf}
QListWidget::item {padding:9px}
QListWidget::item:selected {background:#264358}
QScrollBar:vertical {width:10px}
"""


def reading(s, key, unit="MiB"):
    return "unavailable" if s.get(key) is None else f"{s[key]:.1f} {unit}"


def label(text="", style=""):
    item = W.QLabel()
    item.setTextFormat(C.Qt.PlainText)
    item.setText(text)
    item.setObjectName(style)
    item.setWordWrap(True)
    return item


def button(text, callback, primary=False):
    b = W.QPushButton(text)
    b.clicked.connect(lambda: callback())
    if primary:
        b.setObjectName("primary")
    return b


def row(layout, *widgets):
    h = W.QHBoxLayout()
    for w in widgets:
        if w is None:
            h.addStretch()
        else:
            h.addWidget(w)
    layout.addLayout(h)


def append_reply(box, text):
    """Format fenced code without parsing HTML or fetching linked content."""
    cursor = box.textCursor()
    cursor.movePosition(G.QTextCursor.End)
    code = G.QTextCharFormat()
    code.setFont(G.QFontDatabase.systemFont(G.QFontDatabase.FixedFont))
    code.setBackground(G.QColor("#213443"))
    code.setForeground(G.QColor("#9ce5ed"))
    plain = G.QTextCharFormat()
    for i, part in enumerate(re.split(r"(?ms)^```[^\n]*\n(.*?)^```[ \t]*$", text)):
        cursor.insertText(part, code if i % 2 else plain)
    cursor.insertText("\n", plain)
    box.setTextCursor(cursor)
    box.ensureCursorVisible()


def output():
    box = W.QPlainTextEdit()
    box.setReadOnly(True)
    box.setMaximumBlockCount(1500)
    return box


def approve(description):
    dialog = W.QMessageBox()
    dialog.setTextFormat(C.Qt.PlainText)
    dialog.setWindowTitle("Jarvis • confirm local change")
    dialog.setText(description)
    dialog.setStandardButtons(W.QMessageBox.Yes | W.QMessageBox.Cancel)
    dialog.setDefaultButton(W.QMessageBox.Cancel)
    return dialog.exec() == W.QMessageBox.Yes


class Window(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Jarvis  /  Stryker Technologies")
        self.resize(1100, 735)
        self.setStyleSheet(STYLE)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = self.server = self.engine = None
        self.stop = threading.Event()
        self.queue = nvd_tasks.Queue()
        self.context = nvd_context.Conversation()
        self.poll = C.QTimer(self)
        self.poll.timeout.connect(self.tick)
        self.refresh = C.QTimer(self)
        self.refresh.timeout.connect(self.snapshot)
        layout = W.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        rail = W.QWidget()
        rail.setObjectName("rail")
        rail.setFixedWidth(220)
        nav = W.QVBoxLayout(rail)
        nav.setContentsMargins(18, 30, 18, 24)
        nav.addWidget(label("JARVIS", "brand"))
        nav.addWidget(label("STRYKER TECHNOLOGIES", "small"))
        nav.addSpacing(36)
        layout.addWidget(rail)
        body = W.QVBoxLayout()
        body.setContentsMargins(26, 25, 32, 28)
        layout.addLayout(body, 1)
        self.state = label("Model offline", "status")
        self.model = W.QComboBox()
        self.model.addItems(nvd.MODELS)
        self.power = button("Load model", self.toggle)
        row(
            body,
            self.state,
            None,
            label("LOCAL  /  VULKAN", "small"),
            self.model,
            self.power,
        )
        body.addSpacing(16)
        self.pages = W.QStackedWidget()
        body.addWidget(self.pages, 1)
        self.nav = []
        for index, (name, build) in enumerate(
            [
                ("Chat", self.chat_page),
                ("System monitor", self.monitor_page),
                ("Memory", self.memory_page),
                ("Tasks", self.tasks_page),
                ("Settings", self.settings_page),
            ]
        ):
            b = button(name, lambda i=index: self.select(i))
            b.setCheckable(True)
            nav.addWidget(b)
            self.nav.append(b)
            panel = W.QWidget()
            col = W.QVBoxLayout(panel)
            col.setContentsMargins(0, 0, 0, 0)
            col.setSpacing(14)
            col.addWidget(label(name, "title"))
            build(col)
            self.pages.addWidget(panel)
        nav.addStretch()
        nav.addWidget(label("NVD   /   LOCAL PROTOTYPE", "small"))
        self.select(0)

    def select(self, i):
        for j, b in enumerate(self.nav):
            b.setChecked(i == j)
        self.pages.setCurrentIndex(i)
        self.refresh.stop()
        if i == 1:
            self.snapshot()
            self.schedule()
        if i == 3:
            self.show_jobs()
        if i == 4:
            s = sample()
            self.resources.setText(
                f"Available RAM {reading(s, 'ram')}   •   GPU-wide free VRAM "
                f"{reading(s, 'free_vram')}\nSwap used {reading(s, 'swap')}   •   "
                f"Full PSI {reading(s, 'full', '%')}"
            )

    def chat_page(self, col):
        self.hint = label(
            "Load a model to chat. Desktop actions stay in the CLI.", "small"
        )
        col.addWidget(self.hint)
        self.chatlog = output()
        self.chatlog.setPlaceholderText(
            "Ask about this workstation or start a conversation."
        )
        col.addWidget(self.chatlog, 1)
        self.input = W.QLineEdit()
        self.input.setPlaceholderText("Message Jarvis")
        self.input.returnPressed.connect(self.send)
        self.clear = button("Clear", self.clear_chat)
        self.send_btn = button("Send", self.send, True)
        self.stop_btn = button("Stop", self.stop.set)
        row(col, self.input, self.send_btn, self.stop_btn, self.clear)

    def clear_chat(self):
        self.context.clear()
        self.chatlog.clear()
        self.input.clear()

    def submit(self, fn, done, status):
        self.stop.clear()
        self.pending = self.pool.submit(fn)
        self.done = done
        self.state.setText(status)
        self.poll.start(150)
        self.controls()

    def controls(self):
        idle = not self.pending and not self.queue.busy
        self.model.setEnabled(idle and self.engine is None)
        self.hint.setVisible(self.engine is None)
        self.power.setEnabled(idle)
        self.power.setText("Unload" if self.engine else "Load model")
        self.clear.setEnabled(idle)
        self.send_btn.setEnabled(idle and bool(self.engine))
        self.stop_btn.setEnabled(bool(self.pending))
        self.run_btn.setEnabled(idle)
        self.apply.setEnabled(idle)

    def toggle(self):
        if self.pending or self.queue.busy:
            return
        if self.engine:
            self.unload()
            return
        self.server = nvd.session(model=self.model.currentText(), stop=self.stop)

        def ready(engine):
            self.engine = self.queue.engine = engine
            self.state.setText("Ready")
            if self.stop.is_set():
                self.unload()

        self.submit(
            self.server.__enter__,
            ready,
            "Pacing E4B, then loading…"
            if self.model.currentText() == "e4b"
            else "Loading model…",
        )

    def unload(self):
        if self.engine:
            self.server.__exit__(None, None, None)
        self.engine = self.queue.engine = self.server = None
        self.state.setText("Model offline")
        self.controls()

    def send(self):
        text = self.input.text().strip()
        if not text or self.pending or self.queue.busy or not self.engine:
            return
        self.input.clear()
        self.chatlog.appendPlainText("YOU\n" + text + "\n")
        bg = self.model.currentText() == "9b"

        def check():
            if self.stop.is_set():
                raise InterruptedError

        def run():
            self.engine.reset()
            self.engine.check_job = check
            try:
                if bg:
                    return nvd.generate_text(self.engine, text, desktop=True), False
                result = chat(self.engine, text, self.context, allow_changes=False)
                return result, self.context.verified
            finally:
                self.engine.check_job = None

        def done(result):
            text, verified = result
            tag = "VERIFIED MONITOR" if verified else "MODEL"
            self.chatlog.appendPlainText("JARVIS   /   " + tag + "\n")
            append_reply(self.chatlog, text)
            self.state.setText("Ready")

        self.submit(run, done, "Generating…")

    def tick(self):
        if self.pending and self.pending.done():
            future, self.pending = self.pending, None
            try:
                self.done(future.result())
            except Exception as exc:
                self.unload()
                self.state.setText(
                    "Stopped • "
                    + (str(exc) if isinstance(exc, Pressure) else type(exc).__name__)
                )
        if (
            self.engine
            and not self.pending
            and not self.queue.busy
            and self.engine.process.poll() is not None
        ):
            self.unload()
        if self.pages.currentIndex() == 3:
            self.show_jobs()
        if not self.pending and not self.queue.busy:
            self.poll.stop()
        self.controls()

    def monitor_page(self, col):
        self.period = W.QComboBox()
        self.period.addItems(["Manual", "5 s", "15 s", "60 s"])
        self.period.currentIndexChanged.connect(self.schedule)
        self.stamp = label("", "small")
        self.stamp.setWordWrap(False)
        row(col, self.stamp, None, self.period, button("Refresh", self.snapshot, True))
        self.cards = [label("", "card") for _ in range(6)]
        for i in [0, 3]:
            row(col, *self.cards[i : i + 3])
        self.metrics = output()
        col.addWidget(self.metrics, 1)

    def schedule(self):
        self.refresh.stop()
        if self.pages.currentIndex() == 1 and self.period.currentIndex():
            self.refresh.start(int(self.period.currentText().split()[0]) * 1000)

    def snapshot(self):
        rows = measurements(collect())
        self.stamp.setText(time.strftime("LOCAL SNAPSHOT   /   %H:%M:%S"))
        for card, k in zip(
            self.cards, ["CPU usage", "RAM", "Root disk", "GPU", "VRAM", "SWAP"]
        ):
            value = next(
                (s.partition(": ")[2] for s in rows if s.startswith(k + ":")),
                "Unavailable",
            )
            card.setText(k + "\n" + value)
        self.metrics.setPlainText("\n\n".join(rows))

    def memory_page(self, col):
        col.addWidget(
            label(
                "Local plaintext   /   Separate from chat. Changes require review.",
                "small",
            )
        )
        self.query = W.QLineEdit()
        self.query.setPlaceholderText("Search saved records")
        self.query.returnPressed.connect(self.search)
        row(col, self.query, button("Search", self.search))
        self.records = output()
        col.addWidget(self.records, 1)
        self.ident = W.QLineEdit()
        self.ident.setPlaceholderText("Record ID")
        self.draft = W.QLineEdit()
        self.draft.setPlaceholderText("[projects #tag] Text for a new or edited record")
        col.addWidget(self.draft)
        row(
            col,
            self.ident,
            *[
                button(v.title(), lambda v=v: self.mutate(v))
                for v in ("inspect", "save", "edit", "forget")
            ],
        )

    def search(self):
        q = self.query.text().strip()
        self.records.setPlainText(
            nvd_memory.memory("/memory search " + q if q else "/memory list")
        )

    def mutate(self, verb):
        ident = self.ident.text().strip()
        if verb != "save" and not ident.isdecimal():
            self.records.setPlainText("Enter a record ID.")
            return
        arg = "" if verb == "save" else ident + " "
        if verb in ("edit", "save"):
            arg += self.draft.text()
        self.records.setPlainText(
            nvd_memory.memory("/memory " + verb + " " + arg, approve)
        )

    def tasks_page(self, col):
        self.kind = W.QComboBox()
        self.kind.addItems(["health", *nvd_tasks.SECTIONS])
        self.run_btn = button("Run queue", self.run, True)
        row(
            col,
            self.kind,
            button("Add", self.add),
            self.run_btn,
            button("Cancel", self.cancel),
            button("Save health note", self.save_note),
        )
        self.data = W.QPlainTextEdit()
        self.data.setPlaceholderText(
            "Paste task input. Health needs no text. Reason requires 9B."
        )
        self.data.setMaximumHeight(102)
        col.addWidget(self.data)
        self.jobs = W.QListWidget()
        self.jobs.currentRowChanged.connect(self.result)
        col.addWidget(self.jobs, 1)
        self.detail = output()
        col.addWidget(self.detail, 2)

    def current(self):
        i = self.jobs.currentRow()
        return list(self.queue.jobs.values())[i] if i >= 0 else None

    def show_jobs(self):
        for i, j in enumerate(self.queue.jobs.values()):
            if self.jobs.count() <= i:
                self.jobs.addItem(j.status())
            else:
                self.jobs.item(i).setText(j.status())
        self.result()

    def result(self):
        j = self.current()
        if j:
            value = j.status() + "\n" + j.result
            if self.detail.toPlainText() != value:
                self.detail.setPlainText(value)

    def add(self):
        try:
            self.queue.submit(self.kind.currentText(), self.data.toPlainText())
            self.data.clear()
            self.show_jobs()
            self.jobs.setCurrentRow(self.jobs.count() - 1)
        except ValueError as exc:
            self.detail.setPlainText(str(exc))

    def run(self):
        if self.pending:
            return
        for j in self.queue.jobs.values():
            if j.state == "pending" and j.kind != "health":
                if not self.engine or (
                    j.kind == "reason" and self.model.currentText() != "9b"
                ):
                    self.detail.setPlainText("Load the requested model before running.")
                    return
        self.detail.setPlainText(self.queue.run())
        self.poll.start(250)
        self.controls()

    def cancel(self):
        j = self.current()
        if j:
            self.queue.cancel(j)
        self.show_jobs()

    def save_note(self):
        j = self.current()
        if j:
            try:
                self.detail.setPlainText(self.queue.approve(j, approve))
            except (OSError, ValueError):
                self.detail.setPlainText("Unable to save.")

    def settings_page(self, col):
        self.resources = label("", "card")
        col.addWidget(self.resources)
        col.addWidget(
            label(
                "Session preferences   /   Manual model. 9B runs tool-free.",
                "small",
            )
        )
        self.recall = W.QCheckBox(
            "Include relevant saved facts in chat (tools disabled on recall)"
        )
        col.addWidget(self.recall)
        self.turns = W.QSpinBox()
        self.turns.setRange(0, 8)
        self.turns.setValue(3)
        row(col, label("Recent turns"), self.turns, None)
        self.fields = {}
        form = W.QFormLayout()
        for k, v in self.context.identity.items():
            self.fields[k] = W.QLineEdit(v)
            form.addRow(k.title(), self.fields[k])
        col.addLayout(form)
        self.apply = button("Apply and clear conversation", self.apply_settings, True)
        col.addWidget(self.apply)
        col.addStretch()

    def apply_settings(self):
        try:
            self.context = nvd_context.Conversation(
                self.turns.value(),
                self.recall.isChecked(),
                {k: w.text() for k, w in self.fields.items()},
            )
            self.clear_chat()
            self.state.setText("Preferences applied")
        except ValueError:
            self.state.setText("Check profile fields")

    def closeEvent(self, event):
        self.refresh.stop()
        self.stop.set()
        self.queue.close()
        self.pool.shutdown(wait=True)
        if self.pending:
            self.tick()
        self.unload()
        event.accept()


def main():
    app = W.QApplication([])
    window = Window()
    window.controls()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
