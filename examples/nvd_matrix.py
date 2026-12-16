"""Independent single-call monitor matrix, with desktop effects disabled."""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

from examples import nvd_actions
from examples.monitor_bench import rate
from examples.monitor_score import score
from examples.nvd import session


def measure(engine, case):
    group, actions, labels, prompt = case
    engine.reset()
    start = time.monotonic()
    tools = []
    original = nvd_actions.ChatMonitor.execute

    def observe(tool, **args):
        result = original(tool, **args)
        tools.append(dict(success=result.success, content=result.content))
        return result

    with (
        patch.object(nvd_actions.ChatMonitor, "execute", observe),
        patch.object(nvd_actions, "confirm", return_value=False),
        patch.object(nvd_actions, "launch", return_value="Blocked by test"),
        patch.object(nvd_actions, "create", return_value="Blocked by test"),
    ):
        final = nvd_actions.chat(engine, prompt)
    trace = engine.trace
    row = dict(
        group=group,
        actions=actions,
        labels=labels,
        prompt=prompt,
        model=engine.model,
        latency=time.monotonic() - start,
        tools=tools,
        trace=trace,
        raw=trace[-1]["content"],
        final=final,
        error=None,
        cold=False,
        fallback=False,
        samples=engine.guard.samples,
        gen_tps=rate(trace, "eval"),
        prompt_tps=rate(trace, "prompt_eval"),
    )
    row["scores"] = score(row)
    return row


def matrix(engine):
    cases = Path(__file__).with_name("monitor_cases.tsv").read_text().splitlines()
    with (engine.folder / "matrix.jsonl").open("x") as out:
        for i, line in enumerate(cases, 1):
            row = measure(engine, line.split("\t"))
            print(json.dumps(row), file=out, flush=True)
            print(i, round(row["latency"], 2), row["scores"]["complete"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("4b", "e2b", "e4b"), default="4b")
    with session(model=parser.parse_args().model, diagnostic=True) as engine:
        print(engine.folder, flush=True)
        matrix(engine)
