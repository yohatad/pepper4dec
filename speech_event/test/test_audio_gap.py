"""Unit tests for speech_recognition's audio-gap watchdog (check_audio_gap).

A speech segment ends on silence, so when the audio stream itself stops
mid-sentence the segment would never be transcribed. These tests drive
check_audio_gap on a stand-in for the node, without ROS spinning or models.
"""

import sys
import time
import types
from unittest import mock

import numpy as np

# The module imports the model runtimes at load time; stub any that are absent
# (they live in the sound venv, not the system Python colcon tests with).
for _name, _attrs in (('onnxruntime', ()), ('faster_whisper', ('WhisperModel',))):
    try:
        __import__(_name)
    except ImportError:
        _stub = types.ModuleType(_name)
        for _attr in _attrs:
            setattr(_stub, _attr, object)
        sys.modules[_name] = _stub

from speech_event.speech_event_implementation import SpeechRecognitionNode  # noqa: E402
from speech_event.speech_event_voice import SpeechSegmenter  # noqa: E402

check_audio_gap = SpeechRecognitionNode.check_audio_gap


def node(speech_active, seconds_since_audio, timeout=1.0, handled=False):
    """Stand-in carrying only what check_audio_gap touches."""
    n = types.SimpleNamespace()
    n.audio_gap_timeout_s = timeout
    n.last_audio_time = (None if seconds_since_audio is None
                         else time.monotonic() - seconds_since_audio)
    n.gap_handled = handled
    n.segmenter = SpeechSegmenter(0.7, 0.35, 25, 1000, 3200)
    n.segmenter.active = speech_active
    n.segmenter.lookback.extend([0.1] * 100)
    n.segmenter.pending = np.ones(300, dtype=np.float32)
    n.finalize_speech_segment = mock.Mock()
    n.reset_vad_state = mock.Mock()
    n.get_logger = mock.Mock(return_value=mock.Mock())
    n._vlog = mock.Mock()
    return n


def test_a_sentence_cut_off_by_the_stream_is_transcribed():
    n = node(speech_active=True, seconds_since_audio=1.5)
    check_audio_gap(n)
    n.finalize_speech_segment.assert_called_once_with(0.0, reason='audio_gap')
    assert n.gap_handled


def test_audio_from_before_the_gap_is_dropped():
    n = node(speech_active=True, seconds_since_audio=1.5)
    check_audio_gap(n)
    assert len(n.segmenter.lookback) == 0
    assert n.segmenter.pending.size == 0


def test_a_gap_outside_speech_only_resets_the_vad():
    n = node(speech_active=False, seconds_since_audio=1.5)
    check_audio_gap(n)
    n.finalize_speech_segment.assert_not_called()
    n.reset_vad_state.assert_called_once()
    assert len(n.segmenter.lookback) == 0


def test_nothing_happens_before_the_timeout():
    n = node(speech_active=True, seconds_since_audio=0.5)
    check_audio_gap(n)
    n.finalize_speech_segment.assert_not_called()
    n.reset_vad_state.assert_not_called()
    assert len(n.segmenter.lookback) == 100
    assert not n.gap_handled


def test_a_gap_is_handled_once():
    n = node(speech_active=True, seconds_since_audio=1.5)
    check_audio_gap(n)
    n.segmenter.active = True       # even if state changed, no second flush
    check_audio_gap(n)
    n.finalize_speech_segment.assert_called_once()


def test_no_audio_yet_is_not_a_gap():
    n = node(speech_active=False, seconds_since_audio=None)
    check_audio_gap(n)
    n.reset_vad_state.assert_not_called()


def test_every_message_rearms_the_watchdog():
    n = node(speech_active=False, seconds_since_audio=5.0, handled=True)
    n.process_audio = mock.Mock()
    SpeechRecognitionNode.audio_callback(n, object())
    assert not n.gap_handled
    assert time.monotonic() - n.last_audio_time < 0.5


def test_the_watchdog_is_rearmed_even_if_processing_fails():
    n = node(speech_active=False, seconds_since_audio=5.0, handled=True)
    n.process_audio = mock.Mock(side_effect=RuntimeError('bad message'))
    try:
        SpeechRecognitionNode.audio_callback(n, object())
    except RuntimeError:
        pass
    assert not n.gap_handled
