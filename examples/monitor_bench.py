"""Run via python -m examples.monitor_bench inside the NVD development env."""

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import psutil
from examples.monitor_chat import MODEL, ask, display
from examples.monitor_score import score

from openjarvis.monitor_runtime import Session, Settings
from openjarvis.resource_guard import Limits


def rate(trace, key):
    ns = sum(t.get(key + "_duration") or 0 for t in trace)
    return sum(t.get(key + "_count") or 0 for t in trace) * 1e9 / ns if ns else None


def run(session, case, *, monitor=True):
    group, actions, labels, prompt = case
    session.reset()
    row = dict(
        group=group,
        actions=actions,
        labels=labels,
        prompt=prompt,
        model=session.model,
        quant=session.quant,
        settings=asdict(session.settings),
        limits=asdict(session.limits),
        trace=session.trace,
        samples=session.guard.samples,
        tools=[],
        error=None,
        layers=None,
        started=time.time(),
    )
    start = time.monotonic()
    try:
        row["cold"] = not session.loaded()
        r = ask(session, prompt, session.model, session.settings, monitor=monitor)
        row.update(
            raw=r.metadata["raw"],
            final=display(r),
            fallback=r.metadata.get("source_fallback", False),
            tools=[asdict(x) for x in r.tool_results],
        )
        row["latency"] = time.monotonic() - start
        row["placement"] = [
            {k: m.get(k) for k in ("size", "size_vram", "context_length")}
            for m in session.loaded()
        ]
    except Exception as exc:
        row["error"] = type(exc).__name__
    row.setdefault("latency", time.monotonic() - start)
    row.update(
        rss=psutil.Process().memory_info().rss,
        gen_tps=rate(session.trace, "eval"),
        prompt_tps=rate(session.trace, "prompt_eval"),
    )
    row["tool_success"] = [tool["success"] for tool in row["tools"]]
    row["first_output_s"] = (
        session.trace[0]["first_output_s"] if session.trace else None
    )
    row["scores"] = score(row)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--settings", type=json.loads, default={})
    parser.add_argument("--limits", type=json.loads, default={})
    parser.add_argument(
        "--cases", type=Path, default=Path(__file__).with_name("monitor_cases.tsv")
    )
    args = parser.parse_args()
    folder = Path(os.environ["OPENJARVIS_HOME"]) / "benchmarks"
    if folder.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Set OPENJARVIS_HOME outside the repository")
    folder.mkdir(mode=0o700, exist_ok=True)
    path = folder / f"monitor-{time.time_ns()}.jsonl"
    print(path)
    with (
        Session(
            args.model, Settings(**args.settings), Limits(**args.limits)
        ) as session,
        path.open("x") as out,
    ):
        path.chmod(0o600)
        for i, line in enumerate(args.cases.read_text().splitlines(), 1):
            row = run(session, line.split("\t"))
            print(json.dumps(row), file=out, flush=True)
            print(i, round(row["latency"], 2), row["error"] or row["scores"])
            if row["error"]:
                break


if __name__ == "__main__":
    main()
