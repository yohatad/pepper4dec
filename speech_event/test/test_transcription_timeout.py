"""Unit tests for the /speech_recognition goal's transcript wait.

transcription_timeout_s counts from the end of the utterance, not from
speech onset, and a failed transcription returns an empty transcript, not
the previous goal's. Driven on a stand-in for the node, without ROS
spinning or models.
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


def test_a_failed_transcription_gives_an_empty_transcript_not_the_previous_one():
    n = types.SimpleNamespace()
    n.do_transcribe = mock.Mock(side_effect=RuntimeError('CUDA out of memory'))
    n.get_logger = mock.Mock(return_value=mock.Mock())
    n.transcription_lock = threading.Lock()
    n.is_transcribing = True
    n.action_goal_complete = threading.Event()
    n.transcribed_text = 'the previous goal'
    SpeechRecognitionNode.transcribe_worker(n, np.zeros(1600, np.float32), 0.1, True)
    assert n.transcribed_text == ''
    assert n.action_goal_complete.is_set()
    assert n.is_transcribing is False


def run_goal(speech_end_s, transcript_s):
    """Run a goal on simulated time; returns (result, goal handle mock).

    The visitor starts speaking at t=1 s, the segment ends (goes to
    transcription) at speech_end_s and the transcript arrives at
    transcript_s.
    """
    clock = [0.0]
    n = types.SimpleNamespace()
    n.action_server_lock = threading.Lock()
    n.action_started = False
    n._current_goal_handle = None
    n.speech_detected_event = threading.Event()
    n.transcription_submitted_event = threading.Event()
    n.action_goal_complete = threading.Event()
    n.transcription_timeout_s = 5.0
    n.max_speech_duration_s = 10.0
    n.min_silence_duration_ms = 800
    n.audio_gap_timeout_s = 1.0
    n.transcribed_text = ''
    n._stopping = lambda: False
    n._vlog = mock.Mock()
    n.publish_feedback = mock.Mock()
    n.get_logger = mock.Mock(return_value=mock.Mock())

    def waiter(event):
        def wait(timeout=None):
            clock[0] += timeout
            if clock[0] >= 1.0:
                n.speech_detected_event.set()
            if clock[0] >= speech_end_s:
                n.transcription_submitted_event.set()
            if clock[0] >= transcript_s:
                n.transcribed_text = 'a long sentence'
                n.action_goal_complete.set()
            return threading.Event.is_set(event)
        return wait
    n.speech_detected_event.wait = waiter(n.speech_detected_event)
    n.action_goal_complete.wait = waiter(n.action_goal_complete)

    goal = mock.Mock()
    goal.request.wait = 20.0
    goal.is_cancel_requested = False
    with mock.patch('speech_event.speech_event_implementation.time.monotonic',
                    lambda: clock[0]):
        result = SpeechRecognitionNode.execute_asr_action_callback(n, goal)
    return result, goal


def test_a_long_sentence_does_not_eat_the_transcription_timeout():
    """A 6 s sentence and a 3 s transcription both fit a 5 s timeout."""
    result, goal = run_goal(speech_end_s=7.0, transcript_s=10.0)
    assert result.transcription == 'a long sentence'
    goal.succeed.assert_called_once()
    goal.abort.assert_not_called()


def test_a_slow_transcription_still_times_out():
    result, goal = run_goal(speech_end_s=3.0, transcript_s=9.0)
    goal.abort.assert_called_once()
    goal.succeed.assert_not_called()
