"""Tests for remote_dialogue_vad: speech_event's segmentation, chunk by chunk.

A scripted VAD returns each chunk's first sample as its speech probability,
so the audio itself says which chunks are speech.
"""

import os

from ament_index_python.packages import get_package_share_directory
import numpy as np
import pytest

from remote_dialogue.remote_dialogue_vad import CHUNK, SileroVad, SpeechSegmenter


class ScriptedVad:
    """Probability = the chunk's first sample; counts calls and resets."""

    def __init__(self):
        self.calls = 0
        self.resets = 0

    def reset(self):
        self.resets += 1

    def __call__(self, chunk):
        self.calls += 1
        return float(chunk[0])


def chunks(*probabilities):
    """One 512-sample chunk per probability, filled with it."""
    return np.concatenate([np.full(CHUNK, p, dtype=np.float32) for p in probabilities])


def segmenter(**kwargs):
    vad = ScriptedVad()
    return SpeechSegmenter(vad, **kwargs), vad


def kinds(events):
    return [(k, v) if isinstance(v, str) else k for k, v in events]


def test_start_carries_the_lookback_before_the_chunk_in_order():
    seg, _ = segmenter()
    quiet = [0.01 * (i + 1) for i in range(10)]    # 10 distinct quiet chunks
    assert seg.push(chunks(*quiet)) == []
    events = seg.push(chunks(0.9))
    assert kinds(events) == ['start']
    audio = events[0][1]
    expected = np.concatenate([chunks(*quiet)[-3200:], chunks(0.9)])   # 200 ms, then the chunk
    assert np.array_equal(audio, expected)


def test_lookback_after_an_utterance_holds_its_end_as_in_speech_event():
    # speech_event's ring takes every chunk once the VAD has seen it, also
    # during speech, so speech resuming right after a segment ended starts
    # with that segment's last 200 ms.
    seg, _ = segmenter()
    tail = [0.10 + 0.001 * i for i in range(25)]   # 25 distinct silent chunks: 800 ms
    seg.push(chunks(0.9, 0.9))
    assert kinds(seg.push(chunks(*tail)))[-1] == ('end', 'silence')
    events = seg.push(chunks(0.9))
    assert kinds(events) == ['start']
    expected = np.concatenate([chunks(*tail)[-3200:], chunks(0.9)])
    assert np.array_equal(events[0][1], expected)


def test_a_lookback_of_zero_keeps_no_audio():
    seg, _ = segmenter(pre_speech_ms=0)
    seg.push(chunks(0.1, 0.1))
    assert np.array_equal(seg.push(chunks(0.9))[0][1], chunks(0.9))


def test_ends_after_800_ms_of_silence():
    seg, vad = segmenter()
    seg.push(chunks(0.9))
    events = seg.push(chunks(*[0.1] * 24))         # 24 x 32 ms = 768 ms
    assert kinds(events) == ['audio'] * 24
    events = seg.push(chunks(0.1))                 # 25 chunks = 800 ms
    assert kinds(events) == ['audio', ('end', 'silence')]
    assert not seg.active and vad.resets == 1


def test_chunks_between_the_thresholds_continue_without_resetting_the_silence():
    seg, _ = segmenter()
    seg.push(chunks(0.9))
    assert ('end', 'silence') not in kinds(seg.push(chunks(*([0.1] * 20 + [0.5] * 5))))
    assert kinds(seg.push(chunks(*[0.1] * 5)))[-1] == ('end', 'silence')


def test_speech_resets_the_silence_count():
    seg, _ = segmenter()
    seg.push(chunks(0.9))
    seg.push(chunks(*([0.1] * 24 + [0.9])))
    assert kinds(seg.push(chunks(*[0.1] * 24)))[-1] == 'audio'
    assert kinds(seg.push(chunks(0.1)))[-1] == ('end', 'silence')


def test_a_segment_is_cut_at_the_maximum_duration():
    seg, _ = segmenter(max_speech_s=10.0)          # int(10 * 16000 / 512) = 312 chunks
    events = seg.push(chunks(*[0.9] * 312))
    assert kinds(events)[0] == 'start'
    assert kinds(events)[-1] == ('end', 'max_duration')
    assert len(events) == 313                       # 312 chunks (start + 311 audio), end


def test_a_segment_shorter_than_the_minimum_is_cancelled():
    seg, _ = segmenter(min_speech_s=2.0, min_silence_ms=96, pre_speech_ms=0)
    seg.push(chunks(0.9))
    assert kinds(seg.push(chunks(0.1, 0.1, 0.1)))[-1] == ('cancel', 'too_short')


def test_quiet_audio_skips_the_vad_but_fills_the_lookback():
    seg, vad = segmenter()
    seg.push(chunks(0.2, 0.2), intense=False)
    assert vad.calls == 0
    start = seg.push(chunks(0.9))[0][1]
    assert start.size == 3 * CHUNK                  # both quiet chunks, then the speech
    # ...and once speech has started, the gate no longer applies.
    assert kinds(seg.push(chunks(0.9), intense=False)) == ['audio']


def test_events_do_not_depend_on_the_message_size():
    audio = chunks(*([0.1] * 10 + [0.9] * 30 + [0.1] * 30 + [0.9] * 20 + [0.1] * 26))
    whole, _ = segmenter()
    expected = whole.push(audio)
    pieces, _ = segmenter()
    got = []
    for i in range(0, audio.size, 1365):            # Pepper's 4096 frames at 48 kHz -> 16 kHz
        got += pieces.push(audio[i:i + 1365])
    assert kinds(got) == kinds(expected)
    assert np.array_equal(np.concatenate([v for k, v in got if k in ('start', 'audio')]),
                          np.concatenate([v for k, v in expected if k in ('start', 'audio')]))


def test_abort_and_finish():
    seg, _ = segmenter()
    assert seg.abort() == []
    seg.push(chunks(0.9))
    assert seg.abort() == [('cancel', 'stopped')]
    assert not seg.active
    seg.push(chunks(0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9))
    assert seg.finish('audio_gap') == [('end', 'audio_gap')]
    assert seg.finish('audio_gap') == []


def silero_model_path():
    path = os.path.join(get_package_share_directory('remote_dialogue'), 'models',
                        'silero_vad.onnx')
    return path if os.path.exists(path) else None


@pytest.mark.skipif(silero_model_path() is None,
                    reason='silero_vad.onnx not installed (scripts/fetch_models.sh)')
def test_silero_does_not_take_silence_or_white_noise_for_speech():
    vad = SileroVad(silero_model_path())
    rng = np.random.default_rng(0)
    for audio in (np.zeros(16000, np.float32), 0.05 * rng.standard_normal(16000)):
        vad.reset()
        probabilities = [vad(audio[i:i + CHUNK]) for i in range(0, 16000 - CHUNK + 1, CHUNK)]
        assert max(probabilities) < 0.35
