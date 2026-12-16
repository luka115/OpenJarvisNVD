# Phase 7 proposal — bounded local agents

Status: design only. No agent, timer, scheduler or permissions are enabled by this document.

## First useful workflow

A user requests a workstation health summary and a proposed note. Collect a
single System Monitor snapshot. Render figures from that snapshot, mark
missing sensors, and allow an optional plain-language explanation. Present
a draft separately. Saving it requires a fresh confirmation of the exact
name and contents through Phase 5. A refusal still leaves a useful summary.

## Control and evidence

- Start only from an explicit foreground request. Keep one active job and
  one model. Require manual model choice. On an 8 GB host, serialize inference
  and collection, reuse the guarded session, and release owned resources
  on every terminal path.
- Model the workflow as a small sequence of typed steps. Evaluate upstream
  `openjarvis.workflow.WorkflowGraph` and `WorkflowEngine` for sequencing.
  Only accept application-defined graphs. Never load model-authored workflow
  files or enable all registered tools. If the engine cannot enforce the same
  restrictions, keep the small sequence in the NVD layer.
- A job carries a random ID, the user's goal, a permitted action set,
  remaining calls and deadline. A step records source, capture time, success,
  and an in-memory result. Treat retrieved text and process names as data.
  Render numbers deterministically. A model cannot certify its own output.
- Start with at most three inference calls, two read-only tool calls and
  one pending proposal. Set a 30-minute job deadline including continuations.
  Check both elapsed time and remaining calls before each dispatch. Stop on
  repeated identical calls or invalid output. Preserve partial findings as
  partial. No hidden retries after a resource stop.

## States and trust boundary

| State | Transition |
| --- | --- |
| Requested | Validate the goal and concrete permissions, then preflight resources. |
| Running | Collect approved observations. Reject unknown tools and extra fields. |
| Review | Show the exact proposed effect in trusted UI. Decline or timeout skips it. |
| Approved | Check that the same job, arguments and permission are still current. Consume approval once. |
| Finished | Report successful observations, failures and acknowledged effects separately. |
| Cancelled or interrupted | Invalidate pending approvals and close the owned session. Do not replay writes. |

Keep the approval token out of model context. Bind it to the job, step,
canonical arguments and short expiry. Revalidate at execution, including
the exclusive file create. If the program crashes after a write but before
acknowledgement, report uncertainty and ask the user to inspect the target.
Never infer success from a generated sentence. For the first version, no
memory lookup, automatic saving, shell, arbitrary URLs, outbound messages,
or unattended changes. Any future schedule should start with read-only
jobs and explicit per-job consent.

## Acceptance gates

1. Fake snapshots with missing temperatures and malicious process names
   cannot induce tool calls or unsupported measurements.
2. Duplicate approvals, altered paths, stale approvals, cancellation and
   restart cannot produce a second write. Exercise races with fake targets.
3. Simulate low RAM, repeated calls, timeouts and server loss at each step.
   Verify no unrelated processes stop and no background sampler remains.
4. Compare completion, unsupported claims, unnecessary calls, peak RAM,
   peak VRAM and time against a direct monitor request. Record live validation
   separately from mock results. Block release on any unauthorized effect.
