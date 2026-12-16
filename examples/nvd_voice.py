"""Optional push-to-talk state. No device access or automatic submission.

Inject reviewed offline adapters for SpeechBackend, TTSBackend and playback.
The caller supplies WAV bytes on release. Accepted text is a draft for the
text-only channel, never an action, command or confirmation.
"""


class Voice:
    def __init__(self, recognizer=None, synth=None, player=None):
        for provider in (recognizer, synth, player):
            if provider is not None and getattr(provider, "offline", False) is not True:
                raise ValueError("Requires explicitly offline adapters")
        self.recognizer = recognizer
        self.synth = synth
        self.player = player
        self.held = self.playing = False
        self.draft = ""

    def press(self):
        self.cancel()
        self.held = self.recognizer is not None
        return self.held

    def release(self, wav, language=None):
        if not self.held:
            return ""
        self.held = False
        if not wav or len(wav) > 2_000_000:
            return ""
        try:
            self.draft = self.recognizer.transcribe(
                wav, format="wav", language=language
            ).text.strip()
        except (OSError, RuntimeError, ValueError):
            self.draft = ""
        return self.draft

    def accept(self):
        text = self.draft.strip()
        if self.held or not text or text.startswith("/") or not text.isprintable():
            raise ValueError("Review or type one line of plain chat")
        self.draft = ""
        return text

    def cancel(self):
        self.held = False
        self.draft = ""
        self.stop()

    def play(self, text):
        if self.held or not self.synth or not self.player or not text.strip():
            return False
        self.stop()
        try:
            result = self.synth.synthesize(text, output_format="wav")
            if result.format != "wav" or not result.audio:
                return False
            self.playing = True
            self.player.play(result.audio)
            return True
        except (OSError, RuntimeError, ValueError):
            self.stop()
            return False

    def stop(self):
        if self.playing:
            self.playing = False
            self.player.stop()
