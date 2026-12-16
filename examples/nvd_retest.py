"""Repeat only the two unresolved 9B tasks from Phase 4.1."""

import json
import time
from pathlib import Path

from examples.nvd import generate_text, session

from openjarvis.monitor_runtime import Settings

SETTINGS = Settings(
    context=16384, think=True, max_tokens=12000, timeout=1800, temperature=1.0
)
BUDGET = 8000


def evaluate(engine):
    source = Path(__file__).with_name("nvd_retest.tsv")
    for line in source.read_text().splitlines():
        number, prompt = line.split("\t")
        engine.reset()
        began = time.monotonic()
        record = {
            "task": number,
            "model": engine.model,
            "prompt": prompt,
            "thinking_budget": BUDGET,
            "settings": vars(SETTINGS),
        }
        try:
            answer = generate_text(engine, prompt)
            record.update(
                stop=engine.trace[-1]["stop"],
                raw=engine.trace[-1]["content"],
                final=answer,
                timing=engine.timing,
            )
        except Exception as exc:
            record.update(error=type(exc).__name__)
            raise
        finally:
            record.update(
                samples=engine.guard.samples, latency=time.monotonic() - began
            )
            with (engine.folder / f"{number}.json").open("x") as out:
                json.dump(record, out)
            print(number, record.get("stop"), round(record["latency"], 2), flush=True)


if __name__ == "__main__":
    with session(True, settings=SETTINGS, budget=BUDGET, diagnostic=True) as engine:
        print(engine.folder, flush=True)
        evaluate(engine)
