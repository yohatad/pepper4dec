"""Unit tests for which finished speech segments speech_recognition transcribes.

vad_always_active keeps VAD running without an action goal, for barge-in
monitoring; segments heard then are dropped, as nobody is waiting for them.
That applies to action server mode only: standalone mode (action_server false)
never has a goal and must transcribe every segment to /speech_event/text.
These tests drive finalize_speech_segment on a stand-in for the node, without
ROS spinning or models.
"""

import sys
import threading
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

finalize_speech_segment = SpeechRecognitionNode.finalize_speech_segment


def node(action_server, vad_always_active, goal_active):
    """Stand-in carrying only what finalize_speech_segment touches, 1 s of speech."""
    n = types.SimpleNamespace()
    n.action_server_enabled = action_server
    n.vad_always_active = vad_always_active
    n.action_started = goal_active
    n.action_server_lock = threading.Lock()
    n.transcription_lock = threading.Lock()
    n.is_transcribing = False
    n.sample_rate = 16000
    n.min_speech_duration = 0.3
    n.max_speech_duration_s = 10.0
    n.segmenter = SpeechSegmenter(0.7, 0.35, 25, 1000, 3200)
    n.segmenter.active = True
    n.segmenter.silence_chunks = 25
    n.segmenter.buffer = [np.zeros(16000, dtype=np.float32)]
    n.transcribe_worker = mock.Mock()
    n.transcription_executor = mock.Mock()
    n.transcription_submitted_event = mock.Mock()
    n.publish_feedback = mock.Mock()
    n.reset_vad_state = mock.Mock()
    n.logger = mock.Mock()
    n.get_logger = mock.Mock(return_value=n.logger)
    n._vlog = mock.Mock()
    return n


def finalize(n):
    finalize_speech_segment(n, 0.1, reason='silence')
    n.logger.error.assert_not_called()


def test_standalone_mode_transcribes_with_vad_always_active():
    n = node(action_server=False, vad_always_active=True, goal_active=False)
    finalize(n)
    n.transcription_executor.submit.assert_called_once()
    assert n.transcription_executor.submit.call_args.args[3] is False  # publish to topic


def test_standalone_mode_transcribes_without_vad_always_active():
    n = node(action_server=False, vad_always_active=False, goal_active=False)
    finalize(n)
    n.transcription_executor.submit.assert_called_once()


def test_action_mode_without_a_goal_only_monitors():
    n = node(action_server=True, vad_always_active=True, goal_active=False)
    finalize(n)
    n.transcription_executor.submit.assert_not_called()
    assert not n.is_transcribing


def test_action_mode_with_a_goal_transcribes_for_the_goal():
    n = node(action_server=True, vad_always_active=True, goal_active=True)
    finalize(n)
    n.transcription_executor.submit.assert_called_once()
    assert n.transcription_executor.submit.call_args.args[3] is True
    n.transcription_submitted_event.set.assert_called_once()
