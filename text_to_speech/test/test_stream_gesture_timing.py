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

import pytest

from text_to_speech import text_to_speech_application as app


class FakeNode:
    """The attributes stream_elevenlabs_to_robot uses, recording the order of events."""

    def __init__(self, send_ok=True):
        self.events = []
        self.stream_volume = 1.0
        self.state_lock = threading.Lock()
        self.stop_requested = False
        self.send_ok = send_ok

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
