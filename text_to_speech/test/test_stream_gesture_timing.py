#!/usr/bin/env python3
"""
Co-speech gestures with ElevenLabs streamed to Pepper start when the first
audio reaches the robot, not when the request to ElevenLabs goes out (the
API's latency, 1.5-1.7 s measured, would put the gesture before the voice).

No ROS graph and no network: stream_elevenlabs_to_robot runs on a stand-in
node, with the chunker replaced by a generator that records when the
"request" is consumed.

Run via: colcon test --packages-select text_to_speech
"""

import threading

import numpy as np
import pytest

from text_to_speech import text_to_speech_application as app
from text_to_speech.text_to_speech_implementation import (
    LoudnessRamp, SentenceTimeline, split_into_sentences)


class FakeNode:
    """The attributes stream_elevenlabs_to_robot uses, recording the order of events."""

    def __init__(self, send_ok=True):
        self.events = []
        self.stream_volume = 1.0
        self._volume_scale = 1.0
        self.loudness = LoudnessRamp()
        self.state_lock = threading.Lock()
        self.stop_requested = False
        self.send_ok = send_ok
        self.gesture_start_delay_s = 0.0
        self.speaker_lag_s = 0.0      # end-of-speech waits: test_end_of_speech.py
        self.echo_tail_s = 0.0

    wait_for_echo = app.TextToSpeechNode.wait_for_echo
    gain = app.TextToSpeechNode.gain

    def set_mic_enabled(self, enabled):
        self.events.append(('mic', enabled))

    def playback_started(self):
        self.events.append(('gesture_start',))

    def send_audio_buffer(self, audio_list):
        self.events.append(('send', audio_list))
        return self.send_ok


@pytest.fixture
def chunks(monkeypatch):
    """Replace iter_robot_chunks with one yielding the given chunks, logging the API wait."""
    def install(node, n):
        def fake_iter(gen, api_rate, volume):
            node.events.append(('api_first_chunk',))   # the latency is spent here
            for i in range(n):
                yield [i], 0.0
        monkeypatch.setattr(app, 'iter_robot_chunks', fake_iter)
    return install


def run(node):
    app.TextToSpeechNode.stream_elevenlabs_to_robot(node, iter(()), 24000)


def test_gesture_starts_after_the_first_chunk_is_sent(chunks):
    node = FakeNode()
    chunks(node, 3)
    run(node)
    kinds = [e[0] for e in node.events]
    assert kinds == ['mic', 'api_first_chunk', 'send', 'gesture_start', 'send', 'send', 'mic']


def test_gesture_starts_once_per_sentence(chunks):
    node = FakeNode()
    chunks(node, 5)
    run(node)
    assert [e[0] for e in node.events].count('gesture_start') == 1


def test_no_gesture_when_no_audio_arrives(chunks):
    node = FakeNode()
    chunks(node, 0)
    run(node)
    assert ('gesture_start',) not in node.events
    assert node.events[-1] == ('mic', True)   # microphone back on


def test_no_gesture_when_the_robot_rejects_the_audio(chunks):
    node = FakeNode(send_ok=False)
    chunks(node, 3)
    run(node)
    assert ('gesture_start',) not in node.events
    assert node.events[-1] == ('mic', True)


def test_no_gesture_when_stopped_before_any_audio(chunks):
    node = FakeNode()
    node.stop_requested = True
    chunks(node, 3)
    run(node)
    assert ('gesture_start',) not in node.events
    assert ('send', [0]) not in node.events


# ── Whole text with character timestamps (SentenceTimeline) ───────────────────


TEXT = 'Hello, welcome to the center! I do not know. You can find it upstairs.'


def times_for(text, seconds_per_char=0.1, start=0.0):
    return [start + i * seconds_per_char for i in range(len(text))]


def test_timeline_places_each_sentence_at_its_first_character():
    tl = SentenceTimeline(TEXT, split_into_sentences(TEXT))
    tl.add_alignment(times_for(TEXT))
    second = TEXT.index('I do')
    third = TEXT.index('You can')
    assert tl.start_time(0) == 0.0
    assert tl.start_time(1) == pytest.approx(second * 0.1)
    assert tl.start_time(2) == pytest.approx(third * 0.1)


def test_timeline_reports_each_sentence_once_in_order():
    tl = SentenceTimeline(TEXT, split_into_sentences(TEXT))
    tl.add_alignment(times_for(TEXT))
    assert tl.due(0.0) == ['Hello, welcome to the center!']
    assert tl.due(1.0) == []
    assert tl.due(100.0) == ['I do not know.', 'You can find it upstairs.']
    assert tl.due(200.0) == []


def test_timeline_waits_for_times_that_have_not_arrived():
    tl = SentenceTimeline(TEXT, split_into_sentences(TEXT))
    times = times_for(TEXT)
    tl.add_alignment(times[:10])              # first segment only
    assert tl.due(100.0) == ['Hello, welcome to the center!']
    tl.add_alignment(times[10:])              # the rest arrives later
    assert tl.due(100.0) == ['I do not know.', 'You can find it upstairs.']


def test_timeline_uses_leading_silence():
    tl = SentenceTimeline(TEXT, split_into_sentences(TEXT))
    tl.add_alignment(times_for(TEXT, start=0.4))
    assert tl.due(0.3) == []
    assert tl.due(0.4) == ['Hello, welcome to the center!']


def test_timeline_without_timestamps_still_starts_the_first_sentence():
    tl = SentenceTimeline(TEXT, split_into_sentences(TEXT))
    assert tl.due(0.0) == ['Hello, welcome to the center!']
    assert tl.due(100.0) == []


def test_timeline_feed_passes_audio_and_records_times():
    tl = SentenceTimeline(TEXT, split_into_sentences(TEXT))
    a, b = np.zeros(3, dtype=np.float32), np.ones(2, dtype=np.float32)
    out = list(tl.feed([(a, times_for(TEXT)), (np.zeros(0, dtype=np.float32), None), (b, None)]))
    assert [len(x) for x in out] == [3, 2]
    assert len(tl.char_starts) == len(TEXT)


class FakeClock:
    """time.monotonic / time.sleep stand-in: sleeping advances the clock."""

    def __init__(self):
        self.t = 100.0

    def monotonic(self):
        return self.t

    def sleep(self, dt):
        self.t += max(0.0, dt)


class TimedNode(FakeNode):
    def __init__(self, clock):
        super().__init__()
        self.clock = clock
        self.started = []

    def playback_started(self):
        raise AssertionError('the timed path starts gestures per sentence')

    def sentence_audio_started(self, sentence):
        self.started.append((round(self.clock.t - 100.0, 2), sentence))


def test_timed_stream_starts_each_sentence_when_playback_reaches_it(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(app, 'time', clock)
    node = TimedNode(clock)
    # 0.1 s per character; 8 one-second robot chunks cover the 7 s text.
    n_chunks = 8
    second = TEXT.index('I do') * 0.1
    third = TEXT.index('You can') * 0.1

    def fake_iter(audio, api_rate, volume):
        list(audio)                                       # consumes the alignment
        node.events.append(('api_first_chunk',))
        for _ in range(n_chunks):
            yield [0] * (app.ROBOT_RATE * 4), 0.99         # 1 s of stereo int16
    monkeypatch.setattr(app, 'iter_robot_chunks', fake_iter)
    tl = SentenceTimeline(TEXT, split_into_sentences(TEXT))
    gen = iter([(np.zeros(10, dtype=np.float32), times_for(TEXT))])
    app.TextToSpeechNode.stream_elevenlabs_to_robot(node, gen, 24000, tl)

    names = [s for _, s in node.started]
    assert names == split_into_sentences(TEXT)
    assert node.started[0][0] == 0.0
    assert node.started[1][0] == pytest.approx(second, abs=0.06)
    assert node.started[2][0] == pytest.approx(third, abs=0.06)
    assert node.events[-1] == ('mic', True)


def test_timed_stream_gestures_start_after_the_delay(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(app, 'time', clock)
    node = TimedNode(clock)
    node.gesture_start_delay_s = 0.4
    second = TEXT.index('I do') * 0.1

    def fake_iter(audio, api_rate, volume):
        list(audio)
        for _ in range(8):
            yield [0] * (app.ROBOT_RATE * 4), 0.99
    monkeypatch.setattr(app, 'iter_robot_chunks', fake_iter)
    tl = SentenceTimeline(TEXT, split_into_sentences(TEXT))
    gen = iter([(np.zeros(10, dtype=np.float32), times_for(TEXT))])
    app.TextToSpeechNode.stream_elevenlabs_to_robot(node, gen, 24000, tl)

    assert node.started[0][0] == pytest.approx(0.4, abs=0.06)
    assert node.started[1][0] == pytest.approx(second + 0.4, abs=0.06)
    assert len(node.started) == 3


def test_a_sentence_at_the_very_end_still_gets_its_gesture(monkeypatch):
    """The last sentence starts within `delay` of the end of the audio."""
    clock = FakeClock()
    monkeypatch.setattr(app, 'time', clock)
    node = TimedNode(clock)
    node.gesture_start_delay_s = 0.4
    text = 'Hello there. Bye.'

    def fake_iter(audio, api_rate, volume):
        list(audio)
        yield [0] * (app.ROBOT_RATE * 4), 0.99   # 1 s of audio
    monkeypatch.setattr(app, 'iter_robot_chunks', fake_iter)
    tl = SentenceTimeline(text, split_into_sentences(text))
    starts = [0.0] * 13 + [0.9] * (len(text) - 13)   # "Bye." at 0.9 s
    app.TextToSpeechNode.stream_elevenlabs_to_robot(node, iter([(np.zeros(1), starts)]), 24000, tl)

    assert [s for _, s in node.started] == ['Hello there.', 'Bye.']
    assert node.started[1][0] == pytest.approx(1.3, abs=0.06)


class DelayNode(FakeNode):
    def __init__(self, clock):
        super().__init__()
        self.clock = clock
        self.gesture_start_delay_s = 0.4

    def playback_started(self):
        self.events.append(('gesture_start', round(self.clock.t - 100.0, 2)))


def test_first_chunk_gesture_waits_for_the_delay(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(app, 'time', clock)
    node = DelayNode(clock)

    def fake_iter(gen, api_rate, volume):
        for _ in range(3):
            yield [0] * (app.ROBOT_RATE * 4), 0.99
    monkeypatch.setattr(app, 'iter_robot_chunks', fake_iter)
    run(node)
    starts = [e for e in node.events if e[0] == 'gesture_start']
    assert len(starts) == 1 and starts[0][1] == pytest.approx(0.4, abs=0.06)
