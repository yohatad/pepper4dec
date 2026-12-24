"""Unit tests for speech_recognition's pre-speech lookback (feed_vad).

A segment must start with the audio from just before the chunk that started
speech, in order, then that chunk, with nothing repeated. The signal's value
is its own sample index, so the segment shows exactly which audio it holds.
Driven on a stand-in for the node, without ROS spinning or models.
"""

import sys
import threading
import types
from collections import deque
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

MESSAGE = 1365       # one Pepper message (4096 samples at 48 kHz) at 16 kHz
LOOKBACK = 3200      # pre_speech_buffer_ms 200 at 16 kHz


def node(speech_from):
    """Stand-in whose VAD calls a chunk speech once it reaches sample `speech_from`."""
    n = types.SimpleNamespace()
    n.vad_chunk_size = 512
    n.pre_speech_ring = deque(maxlen=LOOKBACK)
    n.vad_pending_buffer = np.zeros(0, dtype=np.float32)
    n.action_server_lock = threading.Lock()
    n._drop_stale_segment = False
    n.speech_threshold, n.neg_threshold = 0.7, 0.35
    n.max_speech_chunks, n.min_silence_chunks = 1000, 25
    n.speech_active = False
    n.speech_start_time = None
    n.silence_chunks = n.speech_chunk_count = 0
    n.speech_buffer = []
    n.run_silero_vad = lambda chunk: 1.0 if chunk[0] >= speech_from else 0.0
    n.vad_prob_pub = mock.Mock()
    n.speech_detected_event = mock.Mock()
    n.publish_feedback = mock.Mock()
    n.finalize_speech_segment = mock.Mock()
    n.reset_speech_state = mock.Mock()
    n.reset_vad_state = mock.Mock()
    n._vlog = mock.Mock()
    n.process_vad_chunk = lambda chunk: SpeechRecognitionNode.process_vad_chunk(n, chunk)
    return n


def feed(n, signal, quiet=()):
    """Feed `signal` in Pepper-sized messages; message indexes in `quiet` fail the gate."""
    for m, start in enumerate(range(0, signal.size, MESSAGE)):
        SpeechRecognitionNode.feed_vad(n, signal[start:start + MESSAGE], m not in quiet)


def test_segment_starts_with_the_200_ms_before_the_speech_chunk_in_order():
    n = node(speech_from=7000)
    feed(n, np.arange(12 * MESSAGE, dtype=np.float32))
    segment = np.concatenate(n.speech_buffer).astype(int)
    trigger = 7168                               # the first 512-sample chunk at or after 7000
    assert segment[0] == trigger - LOOKBACK      # exactly 200 ms of lookback...
    assert np.array_equal(segment[:LOOKBACK + 512],
                          np.arange(trigger - LOOKBACK, trigger + 512))   # ...then the chunk
    # The whole segment is contiguous: nothing repeated, nothing out of order.
    assert np.all(np.diff(segment) == 1)


def test_quiet_messages_fill_the_lookback_in_order():
    n = node(speech_from=6000)
    feed(n, np.arange(12 * MESSAGE, dtype=np.float32), quiet={2, 3})   # skip the VAD
    segment = np.concatenate(n.speech_buffer).astype(int)
    assert segment.size > LOOKBACK
    assert np.all(np.diff(segment) == 1)
    assert segment[LOOKBACK] >= 6000             # the speech chunk follows a full lookback


def test_a_segment_at_the_very_start_has_only_the_audio_there_was():
    n = node(speech_from=0)
    feed(n, np.arange(3 * MESSAGE, dtype=np.float32))
    segment = np.concatenate(n.speech_buffer).astype(int)
    assert segment[0] == 0 and np.all(np.diff(segment) == 1)
