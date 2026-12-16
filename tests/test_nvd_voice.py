from unittest.mock import Mock

import pytest
from examples.nvd_voice import Voice


def test_hold():
    provider = Mock(offline=True)
    provider.transcribe.return_value.text = "sample"
    v = Voice(provider)
    assert v.press()
    v.cancel()
    assert not v.release(b"fixture")
    provider.transcribe.assert_not_called()
    v.press()
    assert v.release(b"fixture", "sr") == "sample"
    v.draft = "reviewed"
    assert v.accept() == "reviewed"
    assert not v.draft
    provider.transcribe.side_effect = RuntimeError()
    v.press()
    assert v.release(b"fixture") == ""


def test_fallback():
    with pytest.raises(ValueError):
        Voice(Mock())
    v = Voice()
    assert not v.press()
    v.draft = "/approve test"
    with pytest.raises(ValueError):
        v.accept()
    v.draft = "typed"
    assert v.accept() == "typed"


def test_play():
    player = Mock(offline=True)
    synth = Mock(offline=True)
    synth.synthesize.return_value = Mock(audio=b"fixture", format="wav")
    v = Voice(None, synth, player)
    player.play.assert_not_called()
    assert v.play("test")
    player.play.assert_called_once_with(b"fixture")
    v.stop()
    player.stop.assert_called_once()
