"""Local NVD launcher. No global configuration or model discovery."""

import argparse
import fcntl
import os
import signal
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from examples import nvd_memory, nvd_tasks
from examples.nvd_actions import chat, command, safe_display
from examples.nvd_context import Conversation
from examples.phase4_llama import Standalone

from openjarvis.monitor_runtime import Settings


@contextmanager
def session(background=False, *, settings=None, budget=None, diagnostic=False):
    home = Path(os.environ["OPENJARVIS_HOME"]).resolve()
    if home.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Use the private development home outside the repository.")
    root = home / "phase4"
    size = 9 if background else 4
    model = f"qwen3.5:{size}b"
    binary = root / "engine/llama-b13360/llama-server"
    weights = root / f"q{size}-llama.gguf"
    for path in (binary, weights):
        if not path.is_file():
            raise FileNotFoundError(f"Missing local file {path}")
    with (home / "nvd.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another NVD session is active.") from None
        folder = home / "nvd-runs" / str(time.time_ns())
        folder.mkdir(mode=0o700, parents=True)
        if settings is None:
            settings = (
                Settings(context=8192, think=True, max_tokens=6144, timeout=1800)
                if background
                else Settings()
            )
        if settings.think and budget is None:
            budget = 3072
        with Standalone(
            model,
            binary,
            weights,
            folder,
            99,
            settings=settings,
            reasoning_budget=budget,
            diagnostic=diagnostic,
        ) as engine:
            yield engine


def answer(engine, text, background, conversation=None):
    engine.reset()
    if background:
        return generate_text(engine, text)
    return chat(engine, text, conversation)


def generate_text(engine, text):
    from openjarvis.core.types import Message, Role

    result = engine.generate(
        [
            Message(
                role=Role.SYSTEM,
                content=(
                    "You are Jarvis. No tools or live measurements are available. "
                    "Never claim to read or change the computer."
                ),
            ),
            Message(role=Role.USER, content=text),
        ],
        model=engine.model,
        max_tokens=engine.settings.max_tokens,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        seed=41,
    )
    body = result.get("content") or ""
    if result.get("finish_reason") != "stop":
        return "Incomplete response. " + body
    return body or "No answer returned."


def interrupt(*_):
    raise KeyboardInterrupt


def interact(engine=None, background=False, conversation=None):
    tasks = nvd_tasks.Queue(engine)
    try:
        return loop(engine, background, conversation, tasks)
    finally:
        tasks.close()


def loop(engine, background, conversation, tasks):
    print("Ready. /help for commands. /quit to stop.", flush=True)
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if text == "/quit":
            break
        if not text:
            continue
        if text in ("/clear", "/new"):
            if conversation:
                conversation.clear()
            print("Conversation cleared.")
            continue
        if text.partition(" ")[0] in nvd_tasks.COMMANDS:
            print(safe_display(tasks.command(text)), tasks.warning, flush=True)
            continue
        if text == "/help":
            print(nvd_tasks.HELP, "/clear  /new")
        if tasks.busy and not text.startswith("/"):
            print("Task in progress. Use /tasks or /cancel ID.")
            continue
        if text.split(maxsplit=1)[0].casefold() == "/memory":
            result = nvd_memory.memory(text)
        elif text == "/help":
            result = ("/quit" if background else command(text)) + "\n" + nvd_memory.HELP
        elif background and text.startswith("/"):
            result = "Unsupported command. See /help."
        elif engine is None or text.startswith("/"):
            result = command(text)
        else:
            try:
                result = answer(engine, text, background, conversation)
            except ValueError:
                result = "Invalid input. Check length or settings."
        print(safe_display(result), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Start private local Jarvis. Use /clear to reset chat."
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--local", action="store_true", help="Commands only. No model.")
    modes.add_argument(
        "--background",
        action="store_true",
        help="Use 9B with thinking and no tools instead of 4B chat.",
    )
    modes.add_argument("--desktop", action="store_true", help="Optional Qt window")
    parser.add_argument(
        "--recall", action="store_true", help="Opt in to 4B saved context"
    )
    parser.add_argument("--history", type=int, choices=range(9), default=3)
    args = parser.parse_args()
    if args.desktop:
        from examples.nvd_desktop import main as desktop

        return desktop()
    previous = {
        sig: signal.signal(sig, interrupt) for sig in (signal.SIGTERM, signal.SIGHUP)
    }
    try:
        if args.local:
            interact()
            return 0
        print(
            "Starting local",
            "9B background" if args.background else "4B chat",
            flush=True,
        )
        with session(args.background) as engine:
            interact(
                engine,
                args.background,
                None if args.background else Conversation(args.history, args.recall),
            )
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Stopped ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 0


if __name__ == "__main__":
    sys.exit(main())
