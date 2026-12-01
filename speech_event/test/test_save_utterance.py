"""Unit tests for save_utterances_dir: each utterance passed to Whisper is saved.

save_utterance() writes the WAV and transcript; do_transcribe() calls it
(only) when the directory is set. Driven on a stand-in for the node, without
ROS spinning or models.
"""

import os
import sys
import types
import wave
from datetime import datetime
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

from speech_event.speech_event_implementation import (  # noqa: E402
    save_utterance, SpeechRecognitionNode)


def read_wav(path):
    with wave.open(path, 'rb') as wav:
        params = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth())
        return params, np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2')


def test_save_utterance_writes_the_samples_and_the_transcript(tmp_path):
    audio = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
    path = save_utterance(str(tmp_path), audio, 'hello there',
                          when=datetime(2026, 12, 1, 9, 30, 5, 123456))
    assert os.path.basename(path) == 'utterance_20261201-093005-123.wav'
    params, pcm = read_wav(path)
    assert params == (16000, 1, 2)
    assert pcm.tolist() == [0, 16384, -16384, 32767, -32768]
    with open(path[:-4] + '.txt', encoding='utf-8') as f:
        assert f.read() == 'hello there\n'


def node(directory):
    """Stand-in carrying only what do_transcribe touches."""
    segment = types.SimpleNamespace(text=' Hello there. ')
    info = types.SimpleNamespace(duration=1.0)
    n = types.SimpleNamespace()
    n.whisper = mock.Mock()
    n.whisper.transcribe.return_value = ([segment], info)
    n.language = 'en'
    n.sample_rate = 16000
    n.save_utterances_dir = directory
    n._vlog = mock.Mock()
    n.get_logger = mock.Mock(return_value=mock.Mock())
    return n


def test_do_transcribe_saves_exactly_what_whisper_got(tmp_path):
    n = node(str(tmp_path))
    audio = (np.sin(np.arange(16000) / 10.0) * 0.25).astype(np.float32)
    assert SpeechRecognitionNode.do_transcribe(n, audio, 1.0) == 'Hello there.'
    assert n.whisper.transcribe.call_args[0][0] is audio
    wavs = sorted(p for p in os.listdir(tmp_path) if p.endswith('.wav'))
    assert len(wavs) == 1
    _, pcm = read_wav(os.path.join(tmp_path, wavs[0]))
    assert np.max(np.abs(pcm - np.round(audio * 32768))) == 0


def test_nothing_is_saved_when_the_directory_is_empty(tmp_path):
    n = node('')
    SpeechRecognitionNode.do_transcribe(n, np.zeros(1600, np.float32), 0.1)
    assert os.listdir(tmp_path) == []
