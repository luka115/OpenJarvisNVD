"""One protected model at a time. Keep raw evidence outside the checkout."""

import argparse
import json
import os
import time
from pathlib import Path

from examples.monitor_bench import run
from examples.monitor_chat import ask, display

from openjarvis.monitor_runtime import Session, Settings


class BenchmarkOllama(Session):
    """Expose Ollama truncation to the same upstream continuation logic."""

    def generate(self, *args, **kwargs):
        result = super().generate(*args, **kwargs)
        if self.trace[-1].get("stop") == "length":
            result["finish_reason"] = "length"
        return result


def suite(session, folder, interactive=True, background=True, resume=None):
    """Resume only identical, successfully recorded prompts from the same run."""
    done = set()
    if resume:
        for saved in resume.glob("*.jsonl"):
            for line in saved.read_text().splitlines():
                row = json.loads(line)
                if row["model"] != session.model or row.get("backend", "ollama") != (
                    "llamacpp" if hasattr(session, "binary") else "ollama"
                ):
                    raise ValueError("Resume requires the same model and backend")
                trace = row.get("trace") or [{}]
                if not row["error"] and trace[-1].get("stop") != "length":
                    done.add(row["prompt"])
    for name in ("background", "monitor"):
        if name == "background" and not background:
            continue
        if name == "monitor" and not interactive:
            continue
        path = folder / f"{name}.jsonl"
        cases = Path(__file__).with_name(name + "_cases.tsv").read_text().splitlines()
        with path.open("x") as out:
            for i, line in enumerate(cases, 1):
                if line.split("\t")[-1] in done:
                    continue
                row = run(session, line.split("\t"), monitor=name == "monitor")
                row["backend"] = "llamacpp" if hasattr(session, "binary") else "ollama"
                print(json.dumps(row), file=out, flush=True)
                print(name, i, round(row["latency"], 2), row["error"], flush=True)
                if row["error"]:
                    return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--monitor-only", action="store_true")
    mode.add_argument("--background-only", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--server", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--layers", type=int, default=99)
    parser.add_argument(
        "--timeout",
        type=int,
        default=Settings().timeout,
        help="Wall-time limit in seconds per generation",
    )
    args = parser.parse_args()
    settings = Settings(timeout=args.timeout)
    folder = Path(os.environ["OPENJARVIS_HOME"]) / "phase4" / str(time.time_ns())
    if folder.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Use isolated storage outside Git")
    folder.mkdir(mode=0o700, parents=True)
    print(folder, flush=True)
    if args.server and args.gguf:
        from examples.phase4_llama import Standalone

        backend = Standalone(
            args.model, args.server, args.gguf, folder, args.layers, settings=settings
        )
    elif args.server or args.gguf:
        parser.error("Specify both --server and --gguf")
    else:
        backend = BenchmarkOllama(args.model, settings=settings)
    with backend as session:
        if args.chat:
            try:
                while True:
                    question = input("> ").strip()
                    if question == "/quit":
                        break
                    if question:
                        session.reset()
                        print(
                            display(
                                ask(
                                    session,
                                    question,
                                    session.model,
                                    monitor=not args.background_only,
                                )
                            )
                        )
            except (EOFError, KeyboardInterrupt):
                pass
            return
        if args.server and not args.background_only:
            case = ["direct", "memory", "RAM", "How much RAM is available?"]
            row = run(session, case)
            (folder / "probe.json").write_text(json.dumps(row))
            print("probe", row["error"], row["scores"], flush=True)
            if row["error"]:
                return
            if not any(t["success"] for t in row["tools"]):
                case = [
                    "direct",
                    "gpu",
                    "GPU",
                    "Check the GPU temperature on this machine.",
                ]
                second = run(session, case)
                (folder / "probe2.json").write_text(json.dumps(second))
                if second["error"]:
                    return
                if any(t["success"] for t in second["tools"]):
                    return suite(
                        session, folder, True, not args.monitor_only, args.resume
                    )
                print("Neither probe invoked the tool. Background only.")
                args.background_only = True
        suite(
            session,
            folder,
            not args.background_only,
            not args.monitor_only,
            args.resume,
        )


if __name__ == "__main__":
    main()
