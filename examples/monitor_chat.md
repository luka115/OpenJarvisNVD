# Read-only Linux monitor chat

Use a development checkout with the source tree on the Python path, a private
OPENJARVIS_HOME outside Git, and a local Ollama server on port 11434. Run from
the checkout root. The client requires the exact tag of an installed model.

```bash
python examples/monitor_chat.py --model qwen3.5:2b
python examples/monitor_chat.py --model qwen3.5:4b
```

Run one command at a time. Use an idle Ollama server exclusively during the
session. Ollama does not provide client ownership for a shared model. The
launcher refuses preloaded models and requests release of its own model on exit.
Other clients using that same tag concurrently cannot be distinguished.

Each line is independent. Type a natural-language request, use
`/chat Hello` for a turn without any tools, or type `/quit`. The agent sees only
the system monitor in normal mode. Source matching verifies literal readings,
not relevance. No-tool answers are labeled unverified. An unmatched summary
is replaced by actual source rows. A model can still invoke a monitor on
an unrelated prompt. Avoid displaying the session to others because short
process names and local interface names can appear.

## Benchmarking

```bash
python -m examples.monitor_bench --model qwen3.5:2b
python -m examples.monitor_bench --model qwen3.5:4b
python -m examples.monitor_report /path/to/run.jsonl
python -m examples.monitor_report /path/to/run.jsonl --review /path/to/review.json
```

Use the result path printed by each run. Fresh agents share the loaded
model between requests. The first cold request includes model loading.
The server can reuse prompt caches. The first streamed event can be a
complete function call, so its time is not necessarily first text token time.
Generation and prompt rates divide total reported tokens by total evaluation
seconds for the agent turns in a request. Raw output files under
`$OPENJARVIS_HOME/benchmarks` contain private local telemetry. Do not commit them.

Use `--settings '{"context":4096,"temperature":0,"turns":3,"max_tokens":512,"timeout":120,"think":false}'`
with the benchmark. Timeout is per generation. A null think setting omits the
Ollama option. Supply a tab-separated file via `--cases`, no header, four fields:

1. Group, for example direct, chat, unsupported or unavailable.
2. Expected action sets. Separate alternatives with | and simultaneous actions
   with +. Use - when no call is appropriate.
3. Comma-separated required measurement label prefixes, or a human review goal.
4. The user prompt. The agent receives only this field.

Review paraphrases and non-monitor tasks against the saved inputs and tool
results. The scorer leaves uncertain judgments unset. A review file can record
a journal-confirmed layer count and one-based per-case decisions, for example
`{"layers":"26/26","cases":{"1":{"raw":false,"complete":true}}}`.
Do not infer layer counts from VRAM bytes. Tool selection assesses the decision
to call. Action selection compares the exact multiset. Raw success excludes every fallback. Raw fidelity separately audits
the original claims, including supported paraphrases rejected by the display. Final source fidelity and task completion are distinct.
Review completion for missing facts, incorrect units and irrelevant output.
Errors stop the current run. Unexecuted cases have no result.

## Memory guard

Both commands accept JSON overrides such as
`--limits '{"start_ram":2600,"start_vram":4096}'`. Units are MiB, seconds,
MiB/s and Linux full memory PSI avg10 percent. Default cold minima are 2200
MiB available RAM and 3072 MiB available VRAM when visible. Warnings start
below 1100 MiB RAM or 384 MiB VRAM, at 4% full PSI or 16 MiB/s combined
swap traffic. Requests are cancelled after three seconds below 550 MiB RAM,
below 192 MiB VRAM, at 8% full PSI, or while paging at least 16 MiB/s with
under 1100 MiB RAM. Sampling runs every half second during generation.
RAM telemetry is required. Other missing readings disable only their own
checks. GPU measurements cover the largest visible AMD card. Thresholds
are local policy defaults, not guarantees for every model or desktop.
