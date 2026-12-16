# Jarvis NVD on Stryker

This development launcher uses the existing private home and local llama.cpp Vulkan files. From any directory in Bash, run

```bash
source ~/Dev/OpenJarvisNVD/.venv/bin/nvd-env
jarvis-nvd
```

Run one command at a time. Exit with `/quit` or close the desktop before switching models. No model downloads or automatic routing.

| Command | Mode |
| --- | --- |
| `jarvis-nvd --local` | No model. Try /time, /date, /health and /run |
| `jarvis-nvd --model 4b` | Default Qwen chat, monitor and confirmed desktop requests |
| `jarvis-nvd --model 9b` | Same as --background. Independent thinking prompts without model tools |
| `jarvis-nvd --model e2b` | Experimental Bolt chat with reasoning |
| `jarvis-nvd --model e4b` | Experimental lazy Bolt. Allow minutes for paced loading. Pressure may block startup |
| `jarvis-nvd --desktop` | Optional Qt client. Select a model and click Load model. No desktop action tool |

The launcher can also be called as `~/Dev/OpenJarvisNVD/bin/jarvis-nvd`. For a permanent user-local shortcut, if ~/.local/bin is on PATH and the name is free, run

```bash
mkdir -p ~/.local/bin
ln -sT "$HOME/Dev/OpenJarvisNVD/bin/jarvis-nvd" "$HOME/.local/bin/jarvis-nvd"
```

The default chat uses one inference call per turn. Measurements come directly from the monitor. Check relevance even when the numbers are verified. Model prose is unverified. Use /help for the exact allowlist. Changes require an interactive confirmation. Only new .md and .txt files in ~/JarvisWorkspace are supported. No arbitrary shell or source edits.

## Local context

Try “What is my GPU temperature?” then “And how much memory does it have?” Use /clear or /new to reset. Set --history 0 through 8 (default 3, at most 900 retained UTF-8 bytes). Chat history is temporary. 9B direct prompts do not use the profile or recall.

Optional ~/.openjarvis-nvd/personality.json accepts name, owner, organization, computer, language and style as short strings. For example, `{"style":"Brief and precise"}`. Desktop settings apply only to this session.

Explicit records live in ~/.openjarvis-nvd/memory/explicit.sqlite3 in plaintext. Do not store secrets. First access upgrades earlier databases. Forget removes a selected record, without guarantees about backups or forensic recovery. Replace 1 with the ID you received.

```text
/memory save [projects #demo] The sample project is called Plum.
/memory search demo
/memory list
/memory inspect 1
/memory edit 1 The sample project is called Mint.
/memory forget 1
```

Only enable `jarvis-nvd --recall` after reviewing saved data. Up to three keyword matches of 240 characters each may enter chat. Matched turns disable tool dispatch and stay out of history. Conflict suggestions use keyword overlap and may miss contradictions.

## Manual jobs

Enter one or more lines, then /run. Wait for completion before quitting. Use /tasks, then /status ID, /result ID or /cancel ID. Reason requires 9B. Health also works in --local.

```text
/health
/task summary Demo is Friday. Team must test before Thursday.
/task plan Prepare a three-minute local demo
/task code def average(xs): return sum(xs)/len(xs)
/run
/tasks
```

```text
/task reason Why can a sample mean differ from the population mean?
/run
```

Jobs use pasted text, one at a time. Up to three steps, one inference and 30 minutes per job, subject to shorter engine limits. Outputs are format-checked drafts. Only /approve ID on a health report can propose saving a note, once within five minutes, with separate confirmation. Results expire on exit. /history reads metadata only from task-events.jsonl. No replay. Cancelling active generation may stop the private server. Review results before relaunching. If a guard stops loading or inference, wait for headroom.

## Optional interfaces and testing

Desktop uses PyQt5 5.15.11 and PyQt5-sip 12.20.1 in the development venv with the installed Linux Qt 5 libraries. On this machine the host provides Qt 5.15.17. `uv pip check` flags the absent PyQt5-Qt5 wheel even though the bindings load the host runtime. The CLI does not import Qt. Monitor updates are manual unless a refresh interval is selected, and pause when hidden. Speech is an unconnected adapter for offline fixtures. No microphone, wake word or automatic playback.

```bash
cd ~/Dev/OpenJarvisNVD
source .venv/bin/nvd-env
QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_nvd*.py
python -m examples.nvd_matrix --model 4b
```

The last command runs live inference with side effects mocked. Keep diagnostic output under ~/.openjarvis-nvd/nvd-runs private. Control prompts require manual review.
