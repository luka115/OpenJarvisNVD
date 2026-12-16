# Comparing local inference backends

Start with an idle Ollama service, no other benchmark or standalone server,
a trusted local checkpoint and the development environment activated.
Check available RAM, VRAM and model size first. The guard's minimum
headroom is a floor and does not establish that a specific model fits.
Run only one command at a time. No models are fetched by this runner.

```bash
source .venv/bin/nvd-env
P="$OPENJARVIS_HOME/phase4"
python -m examples.phase4 qwen3.5:4b --background-only
python -m examples.phase4 qwen3.5:4b --server "$P/engine/llama-b13360/llama-server" --gguf "$P/q4-llama.gguf" --monitor-only
```

With neither workload flag the runner requests both suites. A private
llama-server uses the embedded Jinja template and one 4096-token slot.
Inspect the startup log for actual GPU placement. Use `--layers N` for
a partial split. The optional `--timeout` controls seconds per generation
(default 120) and leaves resource limits unchanged. The Vulkan0 tensor placement assumes the first Vulkan GPU.
The example path refers to a locally adapted text GGUF. Ollama's original
multimodal Qwen blob is incompatible with this build. Use a verified
llama.cpp-compatible file and keep the source intact.

Use `--chat` instead of a benchmark for independent interactive turns,
optionally with `--background-only` to disable tools. Exit with `/quit`.
Only the benchmark probes monitor compatibility. Plain-text tool names
are never executed. Failed probes skip the monitor suite. Background
requests have no tools and generated code must be reviewed as text.

## Evidence and scoring

Keep timestamped run directories private. The server log and JSONL may
contain live system details. Startup samples, probes and the two workloads
are separate. After an interruption, inspect the last row and guard state.
Use `--resume PATH` with the same model, checkpoint, settings and backend.
The runner checks model and backend and skips recorded prompts except errors
and terminal length stops. It writes a new directory, leaving the old one
intact. Combine by prompt in TSV order before using the monitor report.
Do not concatenate duplicate attempts or score missing rows as passes.

Use the existing monitor scoring and manual review in [monitor_chat.md](monitor_chat.md).
Standalone generation is nonstreaming. Add server startup to the first
request for a cold-path measurement. Prompt rates can reflect prefix reuse.
Report warm medians separately and record GPU-wide memory separately from
weight buffers.

For each background task record pass, wrong, incomplete or unrun. Require
the whole answer, including the requested explanation. Review independently
of timing. Never treat a terminal length stop as success.

1. Isolate the set per call, preserve order in expected linear time and
   explain the second call with the original and corrected function.
2. Reject reversed intervals, skip empty ones, merge touching intervals
   using a sorted copy, give complexity and return (1,7) and (8,10).
3. Prove the 10-hour lower bound and show both ABCD and ACBD.
4. Show 9 favorable pairs out of 12 qualifying pairs and simplify to 3/4.
5. Require three bullets, the conditional Monday pilot at 5%, Iva
   monitoring, Mark fixing duplicate charges and unsigned QA.
6. Justify optimality of A+C with cost 9 and value 21.
