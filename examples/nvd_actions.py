"""Single-call, local-only desktop tools. User consent stays outside the LLM."""

import json
import logging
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
from openjarvis.host_metrics import ACTIONS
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


MODEL_LABEL = "Model only (no verified readings or actions): "
TABS = ("Chat", "System monitor", "Memory", "Tasks", "Settings")


def capabilities(model, desktop):
    names = {
        "bolt-e4b": "NVIDIA Nemotron 3.5 Bolt E4B",
        "bolt-e2b": "NVIDIA Nemotron 3.5 Bolt E2B",
        "qwen3.5:4b": "Qwen3.5 4B",
        "qwen3.5:9b": "Qwen3.5 9B",
    }
    info = f"Loaded language model: {names.get(model, model)} (ID {model}). "
    if desktop:
        return (
            info
            + "Desktop tabs: "
            + ", ".join(TABS)
            + (
                ". Memory tab: save, search, inspect, edit or forget. "
                "Changes need user review. Tasks runs manual jobs. Settings controls "
                "style, history and recall. Chat cannot save records "
                "or perform desktop actions. Switching keeps the chat. "
            )
        )
    return info + "Explicit /memory commands manage saved records. /tasks lists jobs. "


PROMPT = (
    "You are Jarvis. Ask for clarification if a request lacks a clear subject. "
    "Answer ordinary conversation directly. Never claim an action succeeded or "
    "invent measurements. Decline unsupported actions. Never authorize changes."
)

MONITOR_HINT = (
    " For combined measurements use one overview call. "
    "Use system_monitor for computer facts. Use system for processor identity "
    "or OS, cpu for load and frequency, processes for top consumers, gpu for "
    "graphics and VRAM, memory for RAM or swap, overview for multiple metrics. "
    "The memory action reads physical RAM only."
)


def rejected(calls):
    # Preserve the schema failure without recording notes, paths or free text.
    details = []
    for call in calls[:8] if isinstance(calls, list) else []:
        if not isinstance(call, dict):
            details.append("malformed")
            continue
        name = call.get("name")
        args = call.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (ValueError, RecursionError):
                args = None
        item = {"tool": name if name in ("desktop", "system_monitor") else "unknown"}
        if isinstance(args, dict):
            item["keys"] = [
                k if k in ("action", "text", "name") else "unknown"
                for k in list(args)[:10]
            ]
            action = args.get("action")
            item["action"] = (
                action
                if action in (*ACTIONS, "open", "file", "note", "time", "date")
                else "invalid"
            )
        else:
            item["arguments"] = "malformed"
        details.append(item)
    logging.getLogger(__name__).warning("Rejected tool arguments: %s", details)


def parse_call(call, tools):
    tool = tools[call["name"]]
    args = call["arguments"]
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict) or not all(isinstance(v, str) for v in args.values()):
        raise ValueError
    if not set(args) <= set(tool.spec.parameters["properties"]):
        raise ValueError
    if isinstance(tool, ChatMonitor) and args.get("action") not in ACTIONS:
        raise ValueError
    return tool, args


def measurement_request(text, device):
    """Resolve linked readings without trusting generated values or tool names."""
    q = text.casefold()
    if (
        re.search(r"\bcpu\b", q)
        and re.search(r"\bgpu\b", q)
        and re.search(r"\btemp(?:s|eratures?)?\b", q)
        and re.search(r"\bram\b", q)
        and re.search(r"\bvram\b", q)
    ):
        return "overview"
    if not device:
        return None
    words = set(re.findall(r"\w+", q))
    named = {
        name
        for name, aliases in {
            "cpu": {"cpu", "processor"},
            "gpu": {"gpu", "vram", "graphics"},
            "memory": {"ram", "swap"},
            "disk": {"disk", "storage"},
        }.items()
        if words & aliases
    }
    if len(named) > 1 or words & {
        "remember",
        "recall",
        "explain",
        "save",
        "write",
        "open",
    }:
        return None
    target = next(iter(named), device)
    if words & {"temperature", "temp", "hot", "warm", "degrees"}:
        return {"gpu": "gpu", "cpu": "temperatures"}.get(target)
    if (
        words
        & {
            "usage",
            "used",
            "using",
            "free",
            "available",
            "left",
            "busy",
            "load",
            "capacity",
            "utilization",
            "vram",
            "ram",
        }
        or re.search(
            r"\b(in use|how much memory|its memory|how much of (it|that))\b", q
        )
        or re.fullmatch(r"(?:and |what about )?(now|again)\??", q)
    ):
        return target
    return None


def comparison(data):
    temps = data.get("temperatures") or {}
    ram = (data.get("memory") or {}).get("ram") or {}

    def unit(x, suffix):
        return "unavailable" if x is None else f"{x:g}{suffix}"

    rows = ["CPU temperature: " + unit(temps.get("cpu_c"), "°C")]
    cards = data.get("gpu") or []
    percentages = {"RAM": ram.get("used_percent")}
    rows.append("RAM: " + unit(percentages["RAM"], "% used"))
    for card in cards or [{}]:
        tag = " " + card["card"] if len(cards) > 1 else ""
        rows.append(
            "GPU" + tag + " temperature: " + unit(card.get("temperature_c"), "°C")
        )
        total, used = card.get("vram_total_bytes"), card.get("vram_used_bytes")
        pct = 100 * used / total if total and used is not None else None
        percentages["VRAM" + tag] = pct
        rows.append("VRAM" + tag + ": " + unit(pct, "% used"))
    closest = "unavailable"
    if None not in percentages.values():
        peak = max(percentages.values())
        closest = " and ".join(k for k, v in percentages.items() if v == peak)
    return "\n".join(rows + ["Closest to capacity: " + closest])


def chat(engine, text, conversation=None, allow_changes=True):
    if conversation is None:
        from examples.nvd_context import Conversation

        conversation = Conversation(identity={})
    about_chat = bool(
        re.search(
            r"\b(recall|remember|code ?word|chat history|conversation|"
            r"previous messages?|earlier messages?|did i (tell|say|ask)|"
            r"(persistent|saved|long.term|short.term) memor(?:y|ies)|memory tab)\b",
            text,
            re.I,
        )
    )
    prompt = capabilities(engine.model, not allow_changes) + PROMPT
    if about_chat:
        prompt += " Answer from the conversation or app description. Do not query RAM."
    elif allow_changes:
        prompt += (
            " Use desktop once for allowed actions. Files and notes can ONLY "
            "go in JarvisWorkspace. Decline other destinations."
        )
    messages, recalled = conversation.messages(prompt, text)
    conversation.verified = False
    tools = {t.tool_id: t for t in (ChatMonitor(), Desktop())}
    if recalled or about_chat:
        tools = {}
    else:
        messages[0].content += MONITOR_HINT
    if not allow_changes:
        tools.pop("desktop", None)
    messages[0].content += (
        " Available chat tools: " + (", ".join(tools) or "none") + "."
    )
    request = None if about_chat else measurement_request(text, conversation.device)
    if request and recalled:
        return "No verified readings. Tools disabled during saved recall."
    reply = engine.generate(
        messages,
        model=engine.model,
        max_tokens=engine.settings.max_tokens,
        temperature=0,
        **(
            {"tools": [t.to_openai_function() for t in tools.values()]} if tools else {}
        ),
    )
    result, device, model_only = dispatch(
        reply, tools, request, text, conversation.device
    )
    conversation.verified = device is not None
    if not recalled:
        conversation.remember(text, result, device if device != "overview" else None)
    if model_only and allow_changes:
        return MODEL_LABEL + result
    return result


def dispatch(reply, tools, request, text, previous):
    if reply.get("finish_reason") not in ("tool_calls", "stop"):
        return "Incomplete response. No action taken.", None, False
    calls = reply.get("tool_calls") or []
    if not calls and not request:
        body = (reply.get("content") or "").strip()
        while body.startswith(MODEL_LABEL):
            body = body[len(MODEL_LABEL) :].lstrip()
        return body, None, True
    try:
        if not isinstance(calls, list) or len(calls) > 8:
            raise ValueError
        parsed = [parse_call(c, tools) for c in calls]
        if request:
            if any(not isinstance(t, ChatMonitor) for t, _ in parsed):
                raise ValueError
            if len(parsed) > 2 or any(
                args != {"action": request} for _, args in parsed
            ):
                rejected(calls)
            parsed = [(tools["system_monitor"], {"action": request})]
        if len(parsed) > 2 or (
            len(parsed) > 1
            and (
                not all(isinstance(t, ChatMonitor) for t, _ in parsed)
                or parsed[0][1] == parsed[1][1]
            )
        ):
            raise ValueError
    except (ValueError, TypeError, KeyError, RecursionError):
        rejected(calls)
        return "Invalid tool request. No action taken.", None, False
    rows = []
    for tool, args in parsed:
        result = tool.execute(**args)
        if not isinstance(tool, ChatMonitor):
            return result.content, None, False
        if not result.success:
            return "No verified readings.", None, False
        if request == "overview":
            return comparison(result.metadata["measurements"]), "overview", False
        rows.extend(json.loads(result.content))
    device = parsed[0][1]["action"] if len(parsed) == 1 else "overview"
    if request == "temperatures":
        device = "cpu"
    elif device in ("temperatures", "system", "overview"):
        gpu = bool(re.search(r"\b(gpu|graphics|vram)\b", text, re.I))
        cpu = bool(re.search(r"\b(cpu|processor)\b", text, re.I))
        if gpu != cpu:
            device = "gpu" if gpu else "cpu"
        elif not gpu and device == "temperatures" and previous in ("cpu", "gpu"):
            device = previous
        else:
            device = "overview"
    return "\n".join(dict.fromkeys(rows)), device, False
