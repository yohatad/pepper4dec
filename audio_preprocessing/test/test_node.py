"""In-process tests of AudioPreprocessingNode: AudioBuffer in, AudioBuffer out.

Feeds the node four-channel 48 kHz messages shaped like naoqi_driver2's and
checks what it publishes: rate, channel label, sample count and stamp, and
that a message at the wrong rate is dropped.
"""

import time

import numpy as np
import pytest
import rclpy
from naoqi_bridge_msgs.msg import AudioBuffer
from rclpy.executors import SingleThreadedExecutor

from audio_preprocessing.audio_preprocessing_implementation import AudioPreprocessingNode

CM = [3, 5, 0, 2]


@pytest.fixture
def harness():
    rclpy.init()
    node = AudioPreprocessingNode()
    probe = rclpy.create_node('audio_preprocessing_probe')
    received = []
    probe.create_subscription(AudioBuffer, '/audio/enhanced', received.append, 50)
    pub = probe.create_publisher(AudioBuffer, '/audio', 50)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    ex.add_node(probe)
    deadline = time.monotonic() + 5.0
    while pub.get_subscription_count() == 0 and time.monotonic() < deadline:
        ex.spin_once(timeout_sec=0.05)
    yield pub, received, ex
    ex.shutdown()
    node.destroy_node()
    probe.destroy_node()
    rclpy.shutdown()


def message(stamp_s, frequency=48000, frames=4096):
    m = AudioBuffer()
    m.header.stamp.sec = stamp_s
    m.frequency = frequency
    m.channel_map = CM
    m.data = (np.random.default_rng(stamp_s).standard_normal(frames * 4) * 500).astype(
        np.int16).tolist()
    return m


def spin_until(ex, cond, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not cond() and time.monotonic() < deadline:
        ex.spin_once(timeout_sec=0.05)


def test_publishes_one_16k_channel_labelled_front_left(harness):
    pub, received, ex = harness
    for k in range(12):
        pub.publish(message(1000 + k))
    spin_until(ex, lambda: sum(len(m.data) for m in received) >= 12 * 4096 // 3 - 600)
    assert received, 'nothing published on /audio/enhanced'
    assert all(m.frequency == 16000 for m in received)
    assert all(list(m.channel_map) == [AudioBuffer.CHANNEL_FRONT_LEFT] for m in received)
    assert all(len(m.data) % 256 == 0 for m in received)
    total = sum(len(m.data) for m in received)
    # 12 x 4096 / 3 samples in, less what the filters still hold (< 600).
    assert 12 * 4096 // 3 - 600 <= total <= 12 * 4096 // 3
    assert received[0].header.stamp.sec >= 1000


def test_drops_input_at_the_wrong_rate(harness):
    pub, received, ex = harness
    for k in range(5):
        pub.publish(message(2000 + k, frequency=16000))
    spin_until(ex, lambda: bool(received), timeout=1.5)
    assert received == []
