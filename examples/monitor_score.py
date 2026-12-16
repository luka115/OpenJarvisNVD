"""Conservative extractive scoring. Non-extractive replies need human review."""

import json


def score(row):
    if row.get("error"):
        return {}
    calls = [c for t in row["trace"] for c in t["calls"]]
    expected = row["actions"]
    want = expected != "-"
    selected = bool(calls) == want and all(c["name"] == "system_monitor" for c in calls)
    actions = []
    for call in calls:
        try:
            args = json.loads(call["arguments"])
            actions.append(str(args["action"]) if set(args) == {"action"} else "?")
        except (ValueError, TypeError, KeyError):
            actions.append("?")
    choices = [x.split("+") for x in expected.split("|")] if want else [[]]
    correct = any(sorted(actions) == sorted(x) for x in choices)
    out = dict(
        tool=selected,
        action=correct,
        unnecessary=len(calls) > max(map(len, choices)),
        fallback=row["fallback"],
        raw=None,
        final=None,
        complete=None,
    )
    if want:
        rows = [
            s for t in row["tools"] if t["success"] for s in json.loads(t["content"])
        ]
        for key in ("raw", "final"):
            lines = [
                s.strip().removeprefix("- ") for s in row[key].splitlines() if s.strip()
            ]
            if key == "final" and row["fallback"]:
                lines = lines[1:]
            matched = bool(lines) and all(s in rows for s in lines)
            if matched:
                out[key] = True
            if key == "final":
                out["complete"] = matched and all(
                    any(
                        s.casefold().startswith(label.casefold())
                        and "unavailable" not in s
                        for s in lines
                    )
                    for label in row["labels"].split(",")
                )
    return out
