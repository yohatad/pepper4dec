"""Unit tests for speech_recognition's speech segments (SpeechSegmenter).

A segment must start with the audio from just before the chunk that started
speech, in order, then that chunk, with nothing repeated. The signal's value
is its own sample index, so the segment shows exactly which audio it holds.
"""

import numpy as np
from speech_event.speech_event_voice import SpeechSegmenter

MESSAGE = 1365       # one Pepper message (4096 samples at 48 kHz) at 16 kHz
LOOKBACK = 3200      # pre_speech_buffer_ms 200 at 16 kHz


def segmenter(min_silence_chunks=25, max_chunks=1000):
    return SpeechSegmenter(0.7, 0.35, min_silence_chunks, max_chunks, LOOKBACK)


def feed(s, signal, probability, quiet=()):
    """Feed `signal` in Pepper-sized messages; message indexes in `quiet` fail the gate.

    probability(chunk) gives each chunk's speech probability. Returns the events.
    """
    events = []
    for m, start in enumerate(range(0, signal.size, MESSAGE)):
        for chunk in s.chunks(signal[start:start + MESSAGE], m not in quiet):
            event = s.step(chunk, probability(chunk))
            if event is not None:
                events.append(event)
    return events


def speech_from(sample):
    """A detector that calls a chunk speech once it reaches `sample`."""
    return lambda chunk: 1.0 if chunk[0] >= sample else 0.0


def test_segment_starts_with_the_200_ms_before_the_speech_chunk_in_order():
    s = segmenter()
    assert feed(s, np.arange(12 * MESSAGE, dtype=np.float32), speech_from(7000)) == ['start']
    segment = np.concatenate(s.buffer).astype(int)
    trigger = 7168                               # the first 512-sample chunk at or after 7000
    assert segment[0] == trigger - LOOKBACK      # exactly 200 ms of lookback...
    assert np.array_equal(segment[:LOOKBACK + 512],
                          np.arange(trigger - LOOKBACK, trigger + 512))   # ...then the chunk
    # The whole segment is contiguous: nothing repeated, nothing out of order.
    assert np.all(np.diff(segment) == 1)


def test_quiet_messages_fill_the_lookback_in_order():
    s = segmenter()
    feed(s, np.arange(12 * MESSAGE, dtype=np.float32), speech_from(6000),
         quiet={2, 3})                           # skip the detector
    segment = np.concatenate(s.buffer).astype(int)
    assert segment.size > LOOKBACK
    assert np.all(np.diff(segment) == 1)
    assert segment[LOOKBACK] >= 6000             # the speech chunk follows a full lookback


def test_a_segment_at_the_very_start_has_only_the_audio_there_was():
    s = segmenter()
    feed(s, np.arange(3 * MESSAGE, dtype=np.float32), speech_from(0))
    segment = np.concatenate(s.buffer).astype(int)
    assert segment[0] == 0 and np.all(np.diff(segment) == 1)


def run(s, probabilities):
    """Step one zero chunk per probability; return the events, None included."""
    return [s.step(np.zeros(512, np.float32), p) for p in probabilities]


def test_a_segment_ends_after_min_silence_chunks_below_neg_threshold():
    s = segmenter(min_silence_chunks=3)
    assert run(s, [0.9, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1]) == [
        'start', None, None, None, None, None, 'silence']
    audio = s.end()
    assert audio.dtype == np.float32 and audio.size == 7 * 512   # no lookback yet
    assert not s.active and s.buffer == [] and s.silence_chunks == 0


def test_between_the_thresholds_speech_goes_on_without_counting_silence():
    s = segmenter(min_silence_chunks=2)
    assert run(s, [0.9, 0.1, 0.5, 0.5, 0.1]) == ['start', None, None, None, 'silence']


def test_a_segment_ends_at_max_chunks():
    s = segmenter(max_chunks=4)
    assert run(s, [0.5, 0.9, 0.9, 0.5, 0.1]) == [None, 'start', None, None, 'max_duration']


def test_a_dropped_segment_is_forgotten():
    s = segmenter()
    run(s, [0.9, 0.9])
    s.drop()
    assert not s.active and s.end() is None
