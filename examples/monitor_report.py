"""Summarize local JSONL runs. Unknown scores are never counted as passes.

Optional review JSON: {"layers":"26/26","cases":{"1":{"raw":true}}}.
Review non-extractive replies against each saved tool payload before scoring.
"""

import argparse
import json
import statistics
from pathlib import Path

from examples.monitor_score import score


def median(values):
    known = [x for x in values if x is not None]
    return round(statistics.median(known), 3) if known else None


def report(records, review=None):
    review = review or {}
    done = []
    for i, row in enumerate(records, 1):
        if row["error"]:
            continue
        row["scores"] = score(row)
        row["scores"].update(review.get("cases", {}).get(str(i), {}))
        # Review can mark a paraphrase factually supported. Never give
        # an answer that required fallback a raw success.
        scores = row["scores"]
        scores["raw_fidelity"] = scores.get("raw")
        if row.get("fallback"):
            scores["raw"] = False
        row["layers"] = row.get("layers") or review.get("layers")
        done.append(row)
    hardware = [r for r in done if r["actions"] != "-"]
    unsupported = [r for r in done if r["group"] in ("unsupported", "unavailable")]

    def count(key, rows):
        values = [r["scores"].get(key) for r in rows]
        return dict(
            yes=values.count(True), total=len(rows), unscored=values.count(None)
        )

    def performance(cold):
        rows = [r for r in done if r["cold"] == cold]
        return dict(
            n=len(rows),
            median_s=median(r["latency"] for r in rows),
            first_event_s=median(r["trace"][0]["first_output_s"] for r in rows),
            load_s=median((r["trace"][0]["load_duration"] or 0) / 1e9 for r in rows),
            generation=median(r["gen_tps"] for r in rows),
            prompt=median(r["prompt_tps"] for r in rows),
        )

    stats = {}
    for k in ("cpu", "gpu", "ram", "swap", "swap_mib_s", "full", "vram", "free_vram"):
        vals = [s[k] for r in records for s in r["samples"] if s.get(k) is not None]
        if vals:
            stats[k] = [round(f(vals), 2) for f in (min, statistics.mean, max)]
    return dict(
        model=done[0].get("model") if done else None,
        quantization=done[0].get("quant") if done else None,
        layers=done[0].get("layers") if done else None,
        completed=len(done),
        errors=len(records) - len(done),
        tool=count("tool", done),
        action=count("action", hardware),
        raw=count("raw", hardware),
        raw_fidelity=count("raw_fidelity", hardware),
        final=count("final", hardware),
        completion=count("complete", done),
        unsupported=count("complete", unsupported),
        fallback=count("fallback", done),
        unnecessary=count("unnecessary", done),
        cold=performance(True),
        warm=performance(False),
        resources_min_mean_max=stats,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.results.read_text().splitlines()]
    review = json.loads(args.review.read_text()) if args.review else {}
    print(json.dumps(report(records, review), indent=2))
