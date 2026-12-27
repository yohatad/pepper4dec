#!/usr/bin/env python3
"""
Each chunk streamed to Pepper is also published on /text_to_speech/reference_audio,
one channel, stamped when it went to naoqi_driver. speech_event cancels Pepper's
voice from its microphones with these chunks, placing each by its stamp against
the microphones' own (naoqi_driver stamps those as it receives them).

No ROS graph: send_audio_buffer and publish_reference run on a stand-in node
whose service call takes 50 ms.

Run via: colcon test --packages-select text_to_speech
"""

from types import SimpleNamespace

from builtin_interfaces.msg import Time
import numpy as np

from text_to_speech import text_to_speech_application as app


class Clock:
    """rclpy clock stand-in, in nanoseconds."""

    def __init__(self):
        self.ns = 5_000_000_000

    def now(self):
        ns = self.ns
        return SimpleNamespace(
            to_msg=lambda: Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000))


class Done:
    """A finished future."""

    def __init__(self, result):
        self._result = result

    def add_done_callback(self, callback):
        callback(self)

    def result(self):
        return self._result


class Client:
    """send_audio_buffer service: answers after 50 ms of the clock."""

    def __init__(self, clock, success=True):
        self.clock = clock
        self.success = success

    def service_is_ready(self):
        return True

    def call_async(self, request):
        self.clock.ns += 50_000_000
        return Done(SimpleNamespace(success=self.success, message=''))


class Node:
    """The attributes send_audio_buffer and publish_reference use."""

    send_audio_buffer = app.TextToSpeechNode.send_audio_buffer
    publish_reference = app.TextToSpeechNode.publish_reference

    def __init__(self, success=True):
        self.node_name = 'text_to_speech'
        self.shutdown = False
        self.clock = Clock()
        self.published = []
        self.reference_pub = SimpleNamespace(publish=self.published.append)
        self._send_buffer_client = Client(self.clock, success)

    def get_clock(self):
        return self.clock

    def get_logger(self):
        return SimpleNamespace(warn=lambda *_: None, error=lambda *_: None)


def stereo(samples):
    """Interleaved stereo int16 bytes, both channels the same, as sent to Pepper."""
    s = np.asarray(samples, np.int16)
    return list(np.stack([s, s], axis=1).reshape(-1).tobytes())


def test_a_sent_chunk_is_published_stamped_when_it_was_sent():
    node = Node()
    assert node.send_audio_buffer(stereo([100, -200, 300, -400]))
    (msg,) = node.published
    assert list(msg.data) == [100, -200, 300, -400]
    assert msg.frequency == app.ROBOT_RATE
    assert list(msg.channel_map) == [msg.CHANNEL_FRONT_LEFT]
    # Before the 50 ms service call, not after it
    assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (5, 0)


def test_a_refused_chunk_is_not_published():
    node = Node(success=False)
    assert not node.send_audio_buffer(stereo([1, 2, 3]))
    assert node.published == []


def test_nothing_is_published_without_the_publisher():
    node = Node()
    node.reference_pub = None
    assert node.send_audio_buffer(stereo([1, 2, 3]))
