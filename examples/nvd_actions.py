"""Single-call, local-only desktop tools. User consent stays outside the LLM."""

import json
import os
import re
import secrets
import stat
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from examples.monitor_chat import ChatMonitor

from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

APPS = {
    "calculator": "/usr/bin/gnome-calculator",
    "calendar": "/usr/bin/gnome-calendar",
    "editor": "/usr/bin/gnome-text-editor",
}
SITES = {
    "github": "https://github.com/",
    "wikipedia": "https://www.wikipedia.org/",
    "notion": "https://www.notion.com/",
}
HELP = (
    "/time  /date  /open NAME  /note NAME | TEXT  /file NAME.txt | TEXT  /quit\n"
    "Open targets: " + ", ".join([*APPS, *SITES]) + "\n"
    "New files only in ~/JarvisWorkspace (.md or .txt). Notes use .md."
)


def safe_display(text):
    return "".join(c if c.isprintable() or c == "\n" else "?" for c in text)


def confirm(description):
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    code = secrets.token_hex(3)
    try:
        print("Review requested change:", ascii(description))
        return input(f"Type {code} to approve, or Enter to cancel: ") == code
    except EOFError:
        return False


def valid_text(value):
    return (
        isinstance(value, str)
        and 0 < len(value) <= 8192
        and bool(value.strip())
        and all(c.isprintable() or c in "\n\t" for c in value)
    )


def create(name, body, approve=None):
    # Only a single basename can be resolved relative to this pinned directory.
    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9 _-]{0,79}\.(?:txt|md)", name
    ) or not valid_text(body):
        raise ValueError("Use a simple .txt or .md name and nonempty plain text.")
    if not (approve or confirm)(f"Create ~/JarvisWorkspace/{name} with text: {body}"):
        return "Cancelled."
    root = Path.home() / "JarvisWorkspace"
    root.mkdir(mode=0o700, exist_ok=True)
    parent = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(parent)
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o022:
            raise ValueError("Workspace must be yours and not writable by others.")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        with os.fdopen(
            os.open(name, flags, 0o600, dir_fd=parent), "w", encoding="utf8"
        ) as out:
            out.write(body)
    finally:
        os.close(parent)
    return f"Created ~/JarvisWorkspace/{name}"


def launch(name):
    if name in APPS:
        argv = [APPS[name]]
    elif name in SITES:
        argv = ["/usr/bin/gio", "open", SITES[name]]
    else:
        raise ValueError("Unknown target. See /help.")
    if not confirm(f"Open {name} ({argv[-1]})"):
        return "Cancelled."
    subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        shell=False,
    )
    return f"Launch requested for {name}."


def perform(action, **params):
    if action in ("time", "date") and not params:
        now = datetime.now().astimezone()
        return now.strftime("%H:%M:%S %Z" if action == "time" else "%Y-%m-%d %A")
    if action == "open" and set(params) == {"name"}:
        return launch(params["name"])
    if action in ("note", "file") and set(params) == {"name", "text"}:
        name = params["name"]
        if action == "note" and not name.endswith(".md"):
            name += ".md"
        return create(name, params["text"])
    raise ValueError("Unsupported operation or missing arguments. See /help.")


class Desktop(BaseTool):
    tool_id = "desktop"

    @property
    def spec(self):
        return ToolSpec(
            name=self.tool_id,
            description=(
                "Read local time/date, open a fixed target, or propose a new "
                "note or text file. Never edit or delete. Allowed open names: "
                + ", ".join([*APPS, *SITES])
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["time", "date", "open", "note", "file"],
                    },
                    "name": {
                        "type": "string",
                        "description": "Open name or simple filename. Omit for clock.",
                    },
                    "text": {
                        "type": "string",
                        "description": "Only for a new note or file.",
                    },
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        )

    def execute(self, **params):
        try:
            if "action" not in params or not all(
                isinstance(v, str) for v in params.values()
            ):
                raise ValueError("Invalid arguments.")
            result = perform(**params)
            return ToolResult(self.tool_id, result, success=result != "Cancelled.")
        except FileExistsError:
            return ToolResult(
                self.tool_id, "Already exists. Nothing overwritten.", success=False
            )
        except OSError:
            return ToolResult(
                self.tool_id, "OS error. Check target before retrying.", success=False
            )
        except ValueError as exc:
            return ToolResult(self.tool_id, str(exc), success=False)


def command(line):
    verb, _, arg = line.partition(" ")
    if verb == "/help":
        return HELP
    if verb in ("/time", "/date") and not arg:
        return Desktop().execute(action=verb[1:]).content
    if verb == "/open":
        return Desktop().execute(action="open", name=arg.strip()).content
    if verb in ("/note", "/file"):
        name, _, body = arg.partition("|")
        return (
            Desktop()
            .execute(action=verb[1:], name=name.strip(), text=body.strip())
            .content
        )
    return "Unknown command. See /help."


PROMPT = (
    "You are Jarvis. Ask for clarification if a request lacks a clear subject. "
    "For an allowed desktop action call desktop once with only relevant fields. "
    "Files and notes can ONLY go in JarvisWorkspace. Decline other destinations. "
    "Use system_monitor for computer facts. Use system for processor identity "
    "or OS, cpu for load and frequency, processes for top consumers, gpu for "
    "graphics and VRAM, memory for RAM or swap, overview for multiple metrics. "
    "Answer ordinary conversation directly. Never claim an action succeeded or "
    "invent measurements. Decline unsupported actions. Never authorize changes."
)


def parse_call(call, tools):
    tool = tools[call["name"]]
    args = call["arguments"]
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict) or not all(isinstance(v, str) for v in args.values()):
        raise ValueError
    if not set(args) <= set(tool.spec.parameters["properties"]):
        raise ValueError
    return tool, args


def chat(engine, text, conversation=None, allow_changes=True):
    if conversation is None:
        from examples.nvd_context import Conversation

        conversation = Conversation(identity={})
    messages, recalled = conversation.messages(PROMPT, text)
    conversation.verified = False
    result = dispatch(engine, messages, recalled, allow_changes, conversation)
    # Do not carry retrieved instructions into later tool-enabled turns.
    if not recalled:
        conversation.remember(text, result)
    return result


def dispatch(engine, messages, recalled, allow_changes, conversation):
    tools = {t.tool_id: t for t in (ChatMonitor(), Desktop())}
    if recalled:
        tools = {}
    if not allow_changes:
        tools.pop("desktop", None)
    reply = engine.generate(
        messages,
        model=engine.model,
        max_tokens=engine.settings.max_tokens,
        temperature=0,
        **(
            {"tools": [t.to_openai_function() for t in tools.values()]} if tools else {}
        ),
    )
    if reply.get("finish_reason") not in ("tool_calls", "stop"):
        return "Incomplete response. No action taken."
    calls = reply.get("tool_calls") or []
    if not calls:
        return "Model only (no verified readings or actions): " + reply["content"]
    try:
        if not isinstance(calls, list) or len(calls) > 2:
            raise ValueError
        parsed = [parse_call(c, tools) for c in calls]
        if len(parsed) > 1 and (
            not all(isinstance(t, ChatMonitor) for t, _ in parsed)
            or parsed[0][1] == parsed[1][1]
        ):
            raise ValueError
    except (ValueError, TypeError, KeyError, RecursionError):
        return "Invalid tool request. No action taken."
    rows = []
    for tool, args in parsed:
        result = tool.execute(**args)
        if not isinstance(tool, ChatMonitor):
            return result.content
        if not result.success:
            return "No verified readings."
        rows.extend(json.loads(result.content))
    conversation.verified = True
    return "\n".join(dict.fromkeys(rows))
