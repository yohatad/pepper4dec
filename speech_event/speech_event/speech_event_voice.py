"""Publish whether someone other than Pepper is speaking, and whether to Pepper.

VoiceActivityMonitor connects speech_event_echo.VoiceActivity to ROS for the
speech_recognition node. It runs on every microphone message, whether or not
speech recognition is listening or muted (text_to_speech mutes it while
Pepper talks).

Subscribers:
    /text_to_speech/reference_audio (naoqi_bridge_msgs/AudioBuffer)
        Pepper's speech exactly as text_to_speech streams it to the robot
        (kokoro_pepper and elevenlabs_pepper with playback_method "stream").
        Without it, Pepper's voice is not cancelled, and counts as speech.
    /face_detection/data (dec_interfaces/FaceDetection)
        Mutual gaze, for /speech_event/addressed.

Publishers (on every microphone message, about 12 a second):
    /speech_event/voice_activity (std_msgs/Bool)
        Someone other than Pepper is speaking now.
    /speech_event/addressed (std_msgs/Bool)
        Someone is speaking and was looking at Pepper when they started
        (mutual gaze within gaze_window_s): a visitor speaking to Pepper.
        Stays true until they stop, even if they look away meanwhile.
"""

from collections import deque
import math
import time

import numpy as np
from scipy.signal import resample_poly
from std_msgs.msg import Bool

from .speech_event_echo import REFERENCE_RATE, RATE, RefreshedVad, VoiceActivity
from .speech_event_front_end import (beamformer_weights, CHANNEL_FRONT_LEFT, Decimator,
                                     HumRemover)


# speech_recognition parameters that set VoiceActivity, with their defaults
ACTIVITY_PARAMETERS = {
    'echo_initial_delay_s': 0.7,
    'echo_delay_min_s': 0.1,
    'echo_delay_max_s': 1.5,
    'echo_filter_ms': 256.0,
    'echo_tail_s': 0.3,
    'echo_speech_threshold': 0.8,
    'echo_margin_db': 0.0,
    'echo_min_reduction_db': 12.0,
    'voice_min_speech_s': 0.25,
    'voice_hangover_s': 0.4,
    'voice_vad_reset_s': 2.0,
    'echo_microphones': 'all',
    'echo_suppressor_enabled': True,
    'echo_suppressor_floor_db': -30.0,
    'echo_suppressor_overestimate': 4.0,
    'speech_threshold': 0.7,
    'neg_threshold': 0.35,
}


def voice_vad(make, reset_s):
    """Return the detector VoiceActivity runs on what the canceller leaves.

    Args:
        make: callable returning a new Silero VAD instance.
        reset_s: each of two instances is reset this often (RefreshedVad);
            0 runs a single instance without resets.
    """
    if reset_s <= 0:
        return make()
    return RefreshedVad(make, int(round(reset_s * RATE / VoiceActivity.FRAME)))


def activity_settings(values):
    """Return VoiceActivity's keyword arguments from speech_recognition parameter values.

    *values* maps parameter names to values; missing ones take their defaults
    (ACTIVITY_PARAMETERS). Used by the node and by tools/evaluate_voice_activity.py,
    so both run the same detector.
    """
    v = dict(ACTIVITY_PARAMETERS)
    v.update({k: values[k] for k in ACTIVITY_PARAMETERS if k in values})
    return dict(
        initial_delay_s=float(v['echo_initial_delay_s']),
        delay_range_s=(float(v['echo_delay_min_s']), float(v['echo_delay_max_s'])),
        filter_ms=float(v['echo_filter_ms']),
        echo_tail_s=float(v['echo_tail_s']),
        speech_threshold=float(v['speech_threshold']),
        neg_threshold=float(v['neg_threshold']),
        echo_speech_threshold=float(v['echo_speech_threshold']),
        echo_margin_db=float(v['echo_margin_db']),
        min_reduction_db=float(v['echo_min_reduction_db']),
        min_speech_s=float(v['voice_min_speech_s']),
        hangover_s=float(v['voice_hangover_s']),
        microphones=str(v['echo_microphones']),
        suppressor=(dict(floor_db=float(v['echo_suppressor_floor_db']),
                         overestimate=float(v['echo_suppressor_overestimate']))
                    if bool(v['echo_suppressor_enabled']) else None))


class AddressedLatch:
    """A visitor speaking to Pepper: speech that starts while someone looks at Pepper.

    The look only has to come before or at the start: once a stretch of
    speech counts as addressed, it stays so until the speech ends.
    """

    def __init__(self, window_s=1.5, required=True):
        """Gaze within *window_s* seconds counts; *required* false: any speech counts."""
        self.window_s = float(window_s)
        self.required = bool(required)
        self.last_gaze = None
        self.addressed = False

    def gaze(self, now):
        """Note that someone looked at Pepper at time *now* (seconds)."""
        self.last_gaze = now

    def update(self, speaking, now):
        """Return whether the speech going on at *now* is addressed to Pepper."""
        if not speaking:
            self.addressed = False
        elif not self.addressed:
            self.addressed = (not self.required or (
                self.last_gaze is not None and now - self.last_gaze <= self.window_s))
        return self.addressed


class MicrophoneClock:
    """The microphone sample count at a given time: where a chunk of Pepper's speech goes.

    Two clocks, the first when it can be used:

    * The messages' header stamps. naoqi_driver stamps each microphone
      message as it receives it, text_to_speech each chunk of Pepper's
      speech as it sends it, both on this computer's clock. Stamp and
      sample count are related by the median over the last 2 s of
      microphone messages, so neither the network's jitter nor how late
      speech_event gets to a message moves a chunk.
    * Otherwise the time each message is handled: a chunk goes between the
      last microphone message and the next, off by however late speech_event
      handles them.
    """

    HISTORY = 24              # microphone messages (85 ms each), about 2 s

    def __init__(self, rate):
        """Create a clock for *rate* samples a second."""
        self.rate = rate
        self.count = 0
        self.size = 0
        self.time = None
        self.offsets = deque(maxlen=self.HISTORY)     # stamp - count / rate

    def reset(self):
        """Forget the stamps (after a gap in the microphone stream)."""
        self.offsets.clear()

    def heard(self, count, size, now, stamp=None):
        """Record a message: *size* samples to *count*, handled at *now*, stamped *stamp*."""
        self.count, self.size, self.time = count, size, now
        if stamp:
            self.offsets.append(stamp - count / self.rate)
        else:
            self.offsets.clear()

    def at(self, now, stamp=None):
        """Return the sample count for a message handled at *now* and stamped *stamp* (s)."""
        if stamp and self.offsets:
            return int(round((stamp - float(np.median(self.offsets))) * self.rate))
        if self.time is None:
            return self.count
        ahead = (now - self.time) * self.rate
        return self.count + int(round(min(max(ahead, 0.0), float(self.size))))


def stamp_seconds(header):
    """Return a header's stamp in seconds, or None if it is not set."""
    t = header.stamp.sec + header.stamp.nanosec * 1e-9
    return t if t > 0 else None


def microphones(msg):
    """Return an AudioBuffer's channels: (float32 (n, channels), rate, channel_map), or None."""
    rate = int(msg.frequency)
    channel_map = list(msg.channel_map)
    data = np.asarray(msg.data, dtype=np.int16)
    if rate <= 0 or not channel_map or data.size < len(channel_map):
        return None
    frames = data[:data.size - data.size % len(channel_map)].reshape(-1, len(channel_map))
    return frames.astype(np.float32) / 32768.0, rate, channel_map


def first_channel(msg):
    """Return an AudioBuffer's first channel as (float32 samples, +-1, rate), or None if empty."""
    rate = int(msg.frequency)
    channels = max(1, len(msg.channel_map))
    data = np.asarray(msg.data, dtype=np.int16)
    if rate <= 0 or data.size < channels:
        return None
    samples = data[:data.size - data.size % channels].reshape(-1, channels)[:, 0]
    return samples.astype(np.float32) / 32768.0, rate


class VoiceTracker:
    """VoiceActivity as speech_recognition runs it, without ROS.

    Adds to VoiceActivity what the node needs around it: the microphones
    picked (echo_microphones: all four, with delay-and-sum weights from the
    message's channel_map, or the front-left one) and decimated to 16 kHz
    with a filter that carries across messages (the cancellers need one
    continuous signal), the front end's hum notches
    mirrored on what the canceller leaves, each chunk of Pepper's
    speech placed on the microphone's sample count (MicrophoneClock), and
    the mutual-gaze latch. Times are seconds on one clock: time.monotonic()
    in the node, the bag's receive times in tools/evaluate_voice_activity.py.

    reference() and gaze() may be called from another thread than
    microphone(): they only queue, and microphone() takes the queue first.
    """

    def __init__(self, vad, activity, gaze_window_s=1.5, gaze_required=True, hum=None,
                 record=False):
        """Create the detector.

        Args:
            vad: a Silero VAD instance of its own (recurrent state).
            activity: VoiceActivity's keyword arguments (activity_settings()).
            gaze_window_s: a look this recent counts (AddressedLatch).
            gaze_required: false: any speech counts as addressed.
            hum: the front end's HumRemover settings, or None without hum
                removal: what the canceller leaves gets the same notches
                before the detector hears it.
            record: keep every frame's FrameFeatures (activity.frames).
        """
        self.mirror = None
        if hum is not None:
            self.mirror = HumRemover(highpass_hz=hum['highpass_hz'],
                                     bandwidth_hz=hum['bandwidth_hz'],
                                     fixed_frequencies=[])
        self.vad = vad
        self.record = record
        self.settings = dict(activity)
        self.use_all = self.settings.pop('microphones', 'front_left') == 'all'
        self.channel_map = None     # of the microphones the detector was built for
        self.layout_note = None     # why it uses one microphone, when asked for all
        self.activity = self._build(1)
        self.latch = AddressedLatch(gaze_window_s, gaze_required)
        self.clock = MicrophoneClock(self.activity.rate)
        self.decimator = Decimator(1)
        self.chunks = deque()       # (samples, rate, now, stamp), for microphone()
        self.looks = deque()        # times of mutual gaze, for microphone()
        self.state = None
        self.addressed = False

    def _build(self, channels, weights=None, front=0):
        """Return a VoiceActivity for *channels* microphones."""
        return VoiceActivity(
            self.vad, residual_filter=None if self.mirror is None else self.mirror.process,
            record=self.record, channels=channels, beam_weights=weights, front_channel=front,
            **self.settings)

    def _layout(self, samples, channel_map):
        """Pick the microphones for this message; rebuild the detector when they change.

        echo_microphones 'all': every microphone gets a canceller and the
        residuals are delay-and-summed toward the front. Otherwise, or when
        the channels are not Pepper's head microphones, the front-left one
        alone (the first channel without a channel map).
        """
        if samples.ndim == 1:
            return samples
        channel_map = list(channel_map) if channel_map is not None else []
        front = (channel_map.index(CHANNEL_FRONT_LEFT)
                 if CHANNEL_FRONT_LEFT in channel_map else 0)
        if self.use_all and samples.shape[1] > 1 and len(channel_map) == samples.shape[1]:
            if channel_map != self.channel_map:
                try:
                    weights = beamformer_weights('delay_and_sum', channel_map)
                except ValueError as exc:
                    weights = None
                    self.layout_note = str(exc)
                    self.channel_map = list(channel_map)    # not tried again
                if weights is not None:
                    self._rebuild(self._build(len(channel_map), weights, front), channel_map)
            if self.activity.channels > 1:
                return samples
        elif self.use_all and self.layout_note is None:
            self.layout_note = 'one channel or no channel map'
        if self.activity.channels != 1:
            self._rebuild(self._build(1), channel_map)
        return samples[:, front]

    def _rebuild(self, activity, channel_map):
        """Use *activity* from now on (a new microphone layout: the stream starts again)."""
        started = self.activity.count > 0
        self.activity = activity
        self.channel_map = list(channel_map)
        self.decimator = Decimator(activity.channels)
        if started:
            self.clock.reset()

    def microphone(self, samples, rate, hum_lines, now, stamp=None, channel_map=None):
        """Process one microphone message; return (VoiceState, addressed).

        Args:
            samples: float32, +-1: all microphones, (n, channels) as
                microphones() gives them, or one, (n,).
            rate: their sample rate: 48 kHz (Pepper) or 16 kHz.
            hum_lines: the front end's notch frequencies now (Hz).
            now: when it was handled (s).
            stamp: its header stamp (s), or None (MicrophoneClock).
            channel_map: the AudioBuffer channel of each column.
        """
        samples = self._layout(np.asarray(samples, np.float32), channel_map)
        while self.looks:
            self.latch.gaze(self.looks.popleft())
        while self.chunks:
            chunk, chunk_rate, handled, chunk_stamp = self.chunks.popleft()
            self.activity.add_reference(chunk, self.clock.at(handled, chunk_stamp), chunk_rate)
        if self.mirror is not None and list(hum_lines) != self.mirror.frequencies():
            self.mirror.set_frequencies(hum_lines)
        mono = samples.ndim == 1
        block = samples[:, None] if mono else samples
        if rate == 3 * self.activity.rate:
            block = self.decimator.process(block).astype(np.float32)
        elif rate != self.activity.rate:
            g = math.gcd(int(rate), self.activity.rate)
            block = resample_poly(block, self.activity.rate // g, int(rate) // g,
                                  axis=0).astype(np.float32)
        samples = block[:, 0] if mono else block
        self.state = self.activity.process(samples)
        self.clock.heard(self.activity.count, samples.shape[0], now, stamp)
        self.addressed = self.latch.update(self.state.speaking, now)
        return self.state, self.addressed

    def reference(self, samples, rate, now, stamp=None):
        """Queue a chunk of Pepper's speech (float, *rate* Hz), handled at *now*, stamped *stamp*.

        The next microphone message places it, before it is heard. Placed
        then or now, a chunk goes to the same sample: the clock moves only
        when a microphone message is heard.
        """
        self.chunks.append((samples, rate, now, stamp))

    def gaze(self, now):
        """Queue that someone looked at Pepper at *now*."""
        self.looks.append(now)

    def reset(self):
        """Start again after a gap in the microphone stream."""
        self.chunks.clear()
        self.decimator = Decimator(self.activity.channels)
        self.activity.reset()
        self.clock.reset()


class VoiceActivityMonitor:
    """speech_recognition's voice activity: subscriptions, a VoiceTracker, publishers."""

    def __init__(self, node, vad, settings, hum=None):
        """Create the publishers and the detector.

        Args:
            node: the speech_recognition lifecycle node.
            vad: a Silero VAD instance of its own (recurrent state).
            settings: dict with reference_topic, gaze_topic, gaze_window_s,
                gaze_required, verbose, and VoiceActivity's keyword arguments
                under 'activity'.
            hum: the front end's HumRemover settings, or None (VoiceTracker).
        """
        self.node = node
        self.reference_topic = settings['reference_topic']
        self.gaze_topic = settings['gaze_topic']
        self.verbose = bool(settings.get('verbose', False))
        self.tracker = VoiceTracker(vad, settings['activity'], settings['gaze_window_s'],
                                    settings['gaze_required'], hum)
        self.voice_pub = node.create_lifecycle_publisher(
            Bool, '/speech_event/voice_activity', 10)
        self.addressed_pub = node.create_lifecycle_publisher(
            Bool, '/speech_event/addressed', 10)
        self.subscriptions = []
        self.reference_warned = False
        self.not_found_warned = False

    def activate(self):
        """Subscribe to Pepper's speech and to face detection.

        In a callback group of their own: in the microphone's group they
        waited behind any backlog of microphone messages (the executor takes
        those first), and Pepper's voice, heard before its chunk was placed,
        counted as a visitor's. The callbacks only queue; the tracker takes
        the queue at the next microphone message.
        """
        from dec_interfaces.msg import FaceDetection
        from naoqi_bridge_msgs.msg import AudioBuffer
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        group = MutuallyExclusiveCallbackGroup()
        self.subscriptions = [
            self.node.create_subscription(
                AudioBuffer, self.reference_topic, self.reference_callback, 50,
                callback_group=group),
            self.node.create_subscription(
                FaceDetection, self.gaze_topic, self.gaze_callback, 10,
                callback_group=group),
        ]

    def deactivate(self):
        """Unsubscribe."""
        for sub in self.subscriptions:
            self.node.destroy_subscription(sub)
        self.subscriptions = []

    def cleanup(self):
        """Destroy the publishers."""
        self.node.destroy_lifecycle_publisher(self.voice_pub)
        self.node.destroy_lifecycle_publisher(self.addressed_pub)

    def reset(self):
        """Start again after a gap in the microphone stream."""
        self.tracker.reset()

    def process(self, samples, rate, hum_lines, arrived, stamp=None, channel_map=None):
        """Process one microphone message; publish.

        Args:
            samples: float32, +-1, (n, channels) (microphones()) or (n,).
            rate: their sample rate (Hz).
            hum_lines: the front end's notch frequencies now (Hz).
            arrived: time.monotonic() when the message arrived.
            stamp: the message's header stamp (s), or None.
            channel_map: the AudioBuffer channel of each column.
        """
        before, was_addressed = self.tracker.state, self.tracker.addressed
        layout = (self.tracker.channel_map, self.tracker.layout_note)
        state, addressed = self.tracker.microphone(samples, rate, hum_lines, arrived, stamp,
                                                   channel_map)
        if (self.tracker.channel_map, self.tracker.layout_note) != layout:
            self.log_layout()
        self.voice_pub.publish(Bool(data=bool(state.speaking)))
        self.addressed_pub.publish(Bool(data=bool(addressed)))
        self.log_changes(before, was_addressed, state, addressed)

    def log_layout(self):
        """Log which microphones the canceller uses."""
        log = self.node.get_logger()
        activity = self.tracker.activity
        if activity.channels > 1:
            log.info(f"Voice activity: {activity.channels} microphones "
                     f"(channel_map {self.tracker.channel_map}), one echo canceller each, "
                     "delay-and-sum"
                     + (", residual echo suppressor" if activity.suppressor else ""))
        else:
            log.info("Voice activity: the front-left microphone"
                     + (f" ({self.tracker.layout_note})" if self.tracker.use_all
                        and self.tracker.layout_note else "")
                     + (", residual echo suppressor" if activity.suppressor else ""))

    def log_changes(self, before, was_addressed, state, addressed):
        """Log what changed: the delay once found, and (verbose) speech and Pepper's sentences."""
        log = self.node.get_logger()
        if before is not None and state.delay_s != before.delay_s and (
                self.verbose or abs(state.delay_s - before.delay_s) > 0.002):
            log.info(f"Pepper's voice reaches the microphones {state.delay_s:.4f} s after "
                     "text_to_speech sends it")
        if before is None:
            return
        if (before.pepper_heard and not state.pepper_heard and not self.not_found_warned
                and not self.tracker.activity.delay_measured):
            self.not_found_warned = True
            log.warning("Pepper spoke, but its voice was not found in the microphones: "
                        "voice activity cannot hear anyone over it. Is Pepper's volume up, "
                        "and is text_to_speech's audio played on Pepper?")
        if not self.verbose:
            return
        if before.pepper_heard and not state.pepper_heard:
            log.info(f"Pepper stopped speaking: {state.reduction_db:.1f} dB of its voice "
                     "removed (typical, last seconds)")
        if state.speaking != before.speaking:
            log.info("Voice activity: " + (
                "someone is speaking" + (" while Pepper speaks" if state.pepper_heard else "")
                if state.speaking else "speech ended"))
        if addressed and not was_addressed:
            log.info("Voice activity: a visitor is speaking to Pepper (mutual gaze)")

    def reference_callback(self, msg):
        """Queue a chunk of Pepper's speech for the tracker (VoiceTracker.reference)."""
        now = time.monotonic()
        chunk = first_channel(msg)
        if chunk is None:
            return
        samples, rate = chunk
        if rate != REFERENCE_RATE and not self.reference_warned:
            self.reference_warned = True
            self.node.get_logger().warning(
                f"{self.reference_topic} at {rate} Hz; resampling it (expected "
                f"{REFERENCE_RATE} Hz)")
        self.tracker.reference(samples, rate, now, stamp_seconds(msg.header))

    def gaze_callback(self, msg):
        """Note mutual gaze: someone in view is looking at Pepper."""
        if any(msg.mutual_gaze):
            self.tracker.gaze(time.monotonic())
