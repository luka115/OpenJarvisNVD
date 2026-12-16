# Phase 8 proposal — local voice and desktop interface

Status: design only. No microphone, UI service or speech model is installed or activated.

## User interaction

Begin with a text panel and a visible connection indicator. Show the
selected model, whether measurements were verified, the age of readings
and a Stop button. Provide keyboard equivalents and readable status text
without relying on colour. Keep transcript history in memory for the current
window only. A separate memory view handles explicit save and forget.

Add push-to-talk only after text cancellation works. Press to record,
release to transcribe, edit the transcript, then submit. Escape discards
the draft. Stop capture on focus loss, screen lock or permission loss.
Keep the microphone closed during speech playback. Avoid wake words and
background listeners. If recognition fails, keep typing available.

## Integration boundary

1. Inspect the existing Tauri and frontend projects before choosing a new
   shell. Prefer a narrow native bridge to a single local NVD session.
   Do not expose arbitrary command execution, filesystem paths or an
   unrestricted browser bridge. Keep the model server credential on the
   native side. Use local assets and reject remote navigation.
2. Carry structured events for draft, submitted request, observation,
   partial answer, proposed effect, cancellation and completion. Correlate
   them with a request ID. Ignore late replies from cancelled requests.
   Render generated text literally. Separate trusted consent UI from answer
   text and hide memory, file content and private readings in notifications.
3. Use the Phase 5 validator for every proposal. Require a deliberate
   keyboard or pointer decision on the exact target and contents. A voice
   transcript cannot count as approval or invoke slash commands directly.
   Do not read private content aloud automatically. Require explicit consent
   before speaking a selected answer.
4. Evaluate existing `FasterWhisperBackend` and `KokoroTTSBackend` only if
   approved local assets exist and offline operation is verified. Disable
   provider discovery that might contact remote services or download data.
   If unavailable, fall back to text and explain why.

## Hardware and privacy gates

Use short, bounded in-memory audio buffers. No default audio files, remote
inference, transcript telemetry or automatic memory insertion. On the 8 GB
desktop, measure capture, transcription, inference and playback separately.
Prefer sequential loading and release speech resources before loading the
language model. Keep resource checks active and give text mode priority
when pressure rises. Do not evict an unrelated model to start voice.

Test with synthetic audio and mock launchers first. Cover permission denial,
silence, background speech, misheard targets, locked sessions, playback
feedback, repeated stop, renderer restart and malformed bridge messages.
Measure word error rate, target recognition, capture-to-first-text latency,
peak RAM and VRAM, and cancellation delay. Verify offline behaviour and
zero side effects from speech alone before asking for live microphone tests.
