"""Unit tests for asr_engine elevenlabs (speech_event_elevenlabs.py and its use).

The HTTP call is replaced by a fake urlopen: no network, no key. Also
covers do_transcribe's engine branch, the transcript on a failed request,
the transcription timeout counting from the end of the utterance, and the
launch file's asr_engine override.
"""

import email
import importlib.util
import io
import json
import os
import sys
import threading
import types
import urllib.error
from unittest import mock

import numpy as np
import pytest
import yaml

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

from speech_event import speech_event_elevenlabs as el  # noqa: E402
from speech_event.speech_event_implementation import SpeechRecognitionNode  # noqa: E402


def form_fields(request):
    """Parse a multipart request body into {name: bytes}."""
    raw = (b'Content-Type: ' + request.get_header('Content-type').encode() + b'\r\n\r\n'
           + request.data)
    message = email.message_from_bytes(raw)
    return {part.get_param('name', header='content-disposition'): part.get_payload(decode=True)
            for part in message.get_payload()}


class Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_urlopen(result, seen):
    def urlopen(request, timeout):
        seen.append((request, timeout))
        return Reply(json.dumps(result).encode('utf-8'))
    return urlopen


def test_pcm16_rounds_and_clips_once():
    pcm = np.frombuffer(el.pcm16([0.0, 0.5, -0.5, 1.0, -1.0, 2.0]), dtype='<i2')
    assert pcm.tolist() == [0, 16384, -16384, 32767, -32768, 32767]


def test_request_carries_the_key_model_language_and_raw_pcm():
    scribe = el.ElevenLabsScribe('k123', model_id='scribe_v2', language='am')
    audio = np.array([0.0, 0.25, -0.25], dtype=np.float32)
    request = scribe.request(audio)
    assert request.full_url == el.API_URL
    assert request.get_method() == 'POST'
    assert request.get_header('Xi-api-key') == 'k123'
    fields = form_fields(request)
    assert fields['model_id'] == b'scribe_v2'
    assert fields['language_code'] == b'am'
    assert fields['file_format'] == b'pcm_s16le_16'
    assert fields['file'] == el.pcm16(audio)


@pytest.mark.parametrize('language', ['', 'auto', 'AUTO', '  '])
def test_no_language_lets_scribe_detect_it(language):
    scribe = el.ElevenLabsScribe('k', language=language)
    assert scribe.language == ''
    assert 'language_code' not in form_fields(scribe.request(np.zeros(16, np.float32)))


def test_a_missing_key_is_refused():
    with pytest.raises(ValueError, match='ELEVENLABS_API_KEY'):
        el.ElevenLabsScribe('')


def test_transcribe_returns_the_text_and_language():
    seen = []
    scribe = el.ElevenLabsScribe('k', language='amh', timeout_s=4.0)
    with mock.patch('urllib.request.urlopen',
                    fake_urlopen({'text': ' አበበ በሶ በላ ', 'language_code': 'amh'}, seen)):
        assert scribe.transcribe(np.zeros(1600, np.float32)) == ('አበበ በሶ በላ', 'amh')
    assert seen[0][1] == 4.0


def test_an_http_error_carries_the_server_message():
    def urlopen(request, timeout):
        raise urllib.error.HTTPError(el.API_URL, 401, 'Unauthorized', {},
                                     io.BytesIO(b'{"detail": "invalid_api_key"}'))
    scribe = el.ElevenLabsScribe('bad')
    with mock.patch('urllib.request.urlopen', urlopen):
        with pytest.raises(RuntimeError, match='HTTP 401.*invalid_api_key'):
            scribe.transcribe(np.zeros(16, np.float32))


def node(scribe=None):
    """Stand-in carrying only what do_transcribe / transcribe_worker touch."""
    n = types.SimpleNamespace()
    n.scribe = scribe
    n.whisper = mock.Mock()
    n.language = 'am'
    n.sample_rate = 16000
    n.save_utterances_dir = ''
    n._vlog = mock.Mock()
    n.get_logger = mock.Mock(return_value=mock.Mock())
    n.do_transcribe = lambda audio, d: SpeechRecognitionNode.do_transcribe(n, audio, d)
    n.transcription_lock = threading.Lock()
    n.is_transcribing = True
    n.action_goal_complete = threading.Event()
    n.transcribed_text = 'the previous goal'
    return n


def test_do_transcribe_uses_elevenlabs_and_not_whisper():
    scribe = mock.Mock()
    scribe.transcribe.return_value = ('ሰላም', 'amh')
    n = node(scribe)
    audio = np.zeros(16000, np.float32)
    assert SpeechRecognitionNode.do_transcribe(n, audio, 1.0) == 'ሰላም'
    assert scribe.transcribe.call_args[0][0] is audio
    n.whisper.transcribe.assert_not_called()


def test_a_failed_request_gives_an_empty_transcript_not_the_previous_one():
    scribe = mock.Mock()
    scribe.transcribe.side_effect = OSError('network is unreachable')
    n = node(scribe)
    SpeechRecognitionNode.transcribe_worker(n, np.zeros(1600, np.float32), 0.1, True)
    assert n.transcribed_text == ''
    assert n.action_goal_complete.is_set()
    assert n.is_transcribing is False


def test_the_transcription_timeout_counts_from_the_end_of_the_utterance():
    """A 4 s sentence and a 3 s transcription both fit a 5 s timeout."""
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

    # Simulated time: each wait() advances the clock by its timeout; the
    # visitor starts at t=1, stops at t=5 (segment submitted), and the
    # transcript arrives 3 s later, at t=8.
    def wait_for(event, at):
        def wait(timeout=None):
            clock[0] += timeout
            if clock[0] >= 1.0:
                n.speech_detected_event.set()
            if clock[0] >= 5.0:
                n.transcription_submitted_event.set()
            if clock[0] >= 8.0:
                n.transcribed_text = 'a long sentence'
                n.action_goal_complete.set()
            return threading.Event.is_set(event)
        return wait
    n.speech_detected_event.wait = wait_for(n.speech_detected_event, 1.0)
    n.action_goal_complete.wait = wait_for(n.action_goal_complete, 8.0)

    goal = mock.Mock()
    goal.request.wait = 20.0
    goal.is_cancel_requested = False
    with mock.patch('speech_event.speech_event_implementation.time.monotonic',
                    lambda: clock[0]):
        result = SpeechRecognitionNode.execute_asr_action_callback(n, goal)
    assert result.transcription == 'a long sentence'
    goal.succeed.assert_called_once()
    goal.abort.assert_not_called()


def load_launch_module():
    path = os.path.join(os.path.dirname(__file__), '..', 'launch', 'speech_event.launch.py')
    spec = importlib.util.spec_from_file_location('speech_event_launch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_launch_asr_engine_override_goes_in_a_second_yaml():
    launch = load_launch_module()
    assert launch.asr_engine_parameters('cfg.yaml', '') == ['cfg.yaml']
    files = launch.asr_engine_parameters('cfg.yaml', 'elevenlabs')
    assert files[0] == 'cfg.yaml'
    with open(files[1]) as f:
        assert yaml.safe_load(f) == {
            'speech_recognition': {'ros__parameters': {'asr_engine': 'elevenlabs'}}}
    os.unlink(files[1])
    with pytest.raises(RuntimeError, match='asr_engine'):
        launch.asr_engine_parameters('cfg.yaml', 'kaldi')
