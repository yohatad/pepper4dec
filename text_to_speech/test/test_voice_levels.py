"""Unit tests for the voices' level matching: engine gains, limiter, calibration."""

import math

import numpy as np
import pytest

from text_to_speech import text_to_speech_implementation as tts
from text_to_speech.calibrate_voice_levels import speech_level_db, suggested_gains


def test_gain_from_db():
    assert tts.gain_from_db(0.0) == 1.0
    assert math.isclose(tts.gain_from_db(-6.0), 0.501, abs_tol=0.001)
    assert math.isclose(tts.gain_from_db(20.0), 10.0)


def test_soft_limit_leaves_quiet_audio_alone_and_keeps_loud_audio_in_range():
    quiet = np.array([0.0, 0.5, -0.88], dtype=np.float32)
    assert np.array_equal(tts.soft_limit(quiet), quiet)
    loud = np.array([0.95, 1.5, 4.0, -4.0], dtype=np.float32)
    out = tts.soft_limit(loud)
    assert np.all(np.abs(out) <= 1.0)
    assert out[0] < out[1] < 1.0                 # still rises: rounded off, not cut flat
    assert out[3] == -out[2]


def test_to_int16_does_not_wrap_around():
    out = tts.to_int16(np.array([3.0, -3.0], dtype=np.float32))
    assert out[0] > 30000 and out[1] < -30000


def test_streamed_audio_gets_the_volume_and_stays_within_full_scale():
    pytest.importorskip('soundfile')
    audio = (0.6 * np.sin(np.linspace(0, 200 * np.pi, 24000))).astype(np.float32)
    wav = tts.audio_to_wav_bytes(audio, 24000)
    quiet = np.concatenate([np.frombuffer(bytes(a), dtype=np.int16)
                            for a, _ in tts.prepare_stream_audio(wav, 1.0)])
    loud = np.concatenate([np.frombuffer(bytes(a), dtype=np.int16)
                           for a, _ in tts.prepare_stream_audio(wav, 4.0)])
    assert np.abs(quiet).max() < 0.65 * 32767
    assert np.abs(loud).max() <= 32767 and np.abs(loud).max() > 0.95 * 32767


def test_speech_level_ignores_pauses():
    rate = 16000
    tone = (3000 * np.sin(np.linspace(0, 2000 * np.pi, rate))).astype(np.int16)
    silence = np.zeros(rate, dtype=np.int16)
    room = -90.0
    with_pause = speech_level_db(np.concatenate([tone, silence, tone]), rate, room)
    without = speech_level_db(tone, rate, room)
    assert abs(with_pause - without) < 0.2
    assert math.isnan(speech_level_db(silence, rate, room))


def test_suggested_gains_bring_each_engine_to_peppers_own_voice():
    levels = {'naoqi': -30.0, 'kokoro': -36.0, 'elevenlabs': -28.0}
    gains = {'kokoro': 0.0, 'elevenlabs': -8.0}
    assert suggested_gains(levels, gains) == {'kokoro_gain_db': 6.0, 'elevenlabs_gain_db': -10.0}
    assert suggested_gains({'kokoro': -30.0}, gains) == {}
