#!/usr/bin/env python3
"""
Speech recognition stays muted, and a /text_to_speech goal does not end,
until Pepper has really finished speaking, for every engine. Before this,
speech_event transcribed the last word or two of Pepper's replies (all of
them with naoqi_ros), and a behaviour tree listening right after a goal could
hear them as the visitor's answer.

No ROS graph: the speaking methods run on a stand-in node with a fake clock
(sleeping advances it) and fake action clients.

Run via: colcon test --packages-select text_to_speech
"""

import threading

import pytest

from text_to_speech import text_to_speech_application as app
from text_to_speech.text_to_speech_implementation import LoudnessRamp


class FakeClock:
    """time.monotonic / time.sleep stand-in: sleeping advances the clock."""

    def __init__(self):
        self.t = 100.0

    def monotonic(self):
        return self.t

    def sleep(self, dt):
        self.t += max(0.0, dt)


@pytest.fixture
def clock(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(app, 'time', c)
    return c


class Node:
    """The attributes the speaking methods use; logs mic and playback events with times."""

    wait_for_echo = app.TextToSpeechNode.wait_for_echo
    gain = app.TextToSpeechNode.gain
    engine_gain = app.TextToSpeechNode.engine_gain
    stream_elevenlabs_to_robot = app.TextToSpeechNode.stream_elevenlabs_to_robot
    play_via_stream = app.TextToSpeechNode.play_via_stream
    play_via_file = app.TextToSpeechNode.play_via_file
    speak_naoqi = app.TextToSpeechNode.speak_naoqi

    def __init__(self, clock):
        self.clock = clock
        self.events = []
        self.node_name = 'text_to_speech'
        self.stream_volume = 1.0
        self.engine = 'kokoro_pepper'
        self.kokoro_gain_db = self.elevenlabs_gain_db = 0.0
        self.naoqi_volume = 100.0
        self._volume_scale = 1.0
        self.loudness = LoudnessRamp()
        self.state_lock = threading.Lock()
        self.stop_requested = False
        self.gesture_start_delay_s = 0.4
        self.speaker_lag_s = 0.6
        self.echo_tail_s = 0.3
        self.chars_per_second = 12.0
        self.speech_padding_s = 0.5
        self.naoqi_speech_action = '/naoqi_driver/speech_with_feedback'

    def log(self, *event):
        self.events.append((round(self.clock.t - 100.0, 2),) + event)

    def set_mic_enabled(self, enabled):
        self.log('mic', enabled)

    def playback_started(self):
        self.log('playback_started')

    def send_audio_buffer(self, audio_list):
        self.log('send')
        return True

    def get_logger(self):
        class Quiet:
            def __getattr__(self, _name):
                return lambda *a, **k: None
        return Quiet()

    def _vlog(self, _msg):
        pass

    def unmute_time(self):
        return [t for t, *e in self.events if e == ['mic', True]][-1]


def test_elevenlabs_stream_unmutes_after_the_speaker_lag_and_echo(clock, monkeypatch):
    node = Node(clock)

    def fake_iter(gen, api_rate, volume):
        for _ in range(3):
            yield [0] * (app.ROBOT_RATE * 4), 0.99     # 1 s of stereo int16 each
    monkeypatch.setattr(app, 'iter_robot_chunks', fake_iter)
    node.stream_elevenlabs_to_robot(iter(()), 24000)

    assert node.events[0][1:] == ('mic', False)
    # 3 s of audio from the first send, heard 0.6 s later, then 0.3 s of echo.
    assert node.unmute_time() == pytest.approx(3.0 + 0.6 + 0.3, abs=0.06)


def test_kokoro_stream_unmutes_after_the_speaker_lag_and_echo(clock, monkeypatch):
    node = Node(clock)
    second = [0] * (app.ROBOT_RATE * 4)                  # 1 s of stereo int16
    monkeypatch.setattr(app, 'prepare_stream_audio',
                        lambda wav, volume: iter([(second, 0.99), (second, 0.99)]))
    node.play_via_stream(b'wav')
    assert node.events[0][1:] == ('mic', False)
    assert node.unmute_time() == pytest.approx(2.0 + 0.6 + 0.3)


def test_stream_that_fails_unmutes_at_once(clock, monkeypatch):
    node = Node(clock)
    node.send_audio_buffer = lambda audio: False
    monkeypatch.setattr(app, 'prepare_stream_audio', lambda wav, volume: iter([([0], 1.0)]))
    node.play_via_stream(b'wav')
    assert node.unmute_time() == 0.0


class DoneFuture:
    """A future whose callbacks run when set() is called (or at once if already set)."""

    def __init__(self, value=None, done=True):
        self.value, self.done, self.callbacks = value, done, []

    def add_done_callback(self, cb):
        if self.done:
            cb(self)
        else:
            self.callbacks.append(cb)

    def result(self):
        return self.value

    def set(self):
        self.done = True
        for cb in self.callbacks:
            cb(self)


def test_file_playback_mutes_until_the_echo_is_over(clock):
    node = Node(clock)
    node.play_done_event = threading.Event()
    node.load_audio_file_from_bytes = lambda wav: 7
    node.unload_audio_file = lambda file_id: node.log('unload', file_id)

    class PlayClient:
        def send_goal_async(self, goal):
            node.log('play', goal.file_id)
            clock.sleep(2.0)                 # ALAudioPlayer plays 2 s ...
            node.play_done_event.set()       # ... and reports the end
            return DoneFuture()
    node._play_client = PlayClient()
    node.on_play_goal_response = lambda future: None
    node.play_via_file(b'wav')

    kinds = [e[1] for e in node.events]
    assert kinds == ['mic', 'playback_started', 'play', 'mic', 'unload']
    assert node.unmute_time() == pytest.approx(2.0 + 0.3)


class GoalHandle:
    def __init__(self, node, result_future):
        self.accepted = True
        self.node = node
        self.result_future = result_future

    def get_result_async(self):
        return self.result_future

    def cancel_goal_async(self):
        self.node.log('cancel')


class SpeechClient:
    """naoqi_driver's speech action: the result comes when NAOqi has finished speaking."""

    def __init__(self, node, speak_s):
        self.node, self.speak_s = node, speak_s
        self.goals = []
        self.result = DoneFuture(done=False)

    def wait_for_server(self, timeout_sec):
        return True

    def send_goal_async(self, goal):
        self.goals.append(goal)
        if self.speak_s is not None:
            # NAOqi finishes speaking after speak_s (real time: the node waits on an Event).
            threading.Timer(self.speak_s, self.result.set).start()
        return DoneFuture(GoalHandle(self.node, self.result))


def test_naoqi_ros_waits_for_pepper_to_finish_and_mutes(clock):
    node = Node(clock)
    node._speech_client = SpeechClient(node, speak_s=0.3)
    node.speak_naoqi('Hello! I am Pepper.')

    goal = node._speech_client.goals[0]
    assert goal.say == 'Hello! I am Pepper.'
    assert goal.body_language_mode == 'disabled'   # our own gestures move the arms
    kinds = [e[1] for e in node.events]
    assert kinds == ['mic', 'playback_started', 'mic']
    assert node.events[0][1:] == ('mic', False)
    assert node.events[-1][1:] == ('mic', True)
    assert node.events[-1][0] == pytest.approx(0.3)   # the echo, after NAOqi's end
    assert node._speech_client.result.done           # returned only after the result


def test_naoqi_ros_cancels_the_speech_when_stopped(clock):
    node = Node(clock)
    node._speech_client = SpeechClient(node, speak_s=None)   # never finishes by itself
    threading.Timer(0.2, lambda: setattr(node, 'stop_requested', True)).start()
    node.speak_naoqi('A long story.')
    kinds = [e[1] for e in node.events]
    assert 'cancel' in kinds
    assert node.events[-1][1:] == ('mic', True)


def test_naoqi_ros_without_the_driver_does_not_mute(clock):
    node = Node(clock)

    class NoServer:
        def wait_for_server(self, timeout_sec):
            return False
    node._speech_client = NoServer()
    node.speak_naoqi('Hello.')
    assert node.events == []
