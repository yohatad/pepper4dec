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
import time

import numpy as np
from std_msgs.msg import Bool

from .speech_event_echo import REFERENCE_RATE, VoiceActivity
from .speech_event_front_end import HumRemover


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
    'speech_threshold': 0.7,
    'neg_threshold': 0.35,
}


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
        hangover_s=float(v['voice_hangover_s']))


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

    Adds to VoiceActivity what the node needs around it: the front end's hum
    notches mirrored on what the canceller leaves, each chunk of Pepper's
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
        self.activity = VoiceActivity(
            vad, residual_filter=None if self.mirror is None else self.mirror.process,
            record=record, **activity)
        self.latch = AddressedLatch(gaze_window_s, gaze_required)
        self.clock = MicrophoneClock(self.activity.rate)
        self.chunks = deque()       # (samples, rate, now, stamp), for microphone()
        self.looks = deque()        # times of mutual gaze, for microphone()
        self.state = None
        self.addressed = False

    def microphone(self, beam, hum_lines, now, stamp=None):
        """Process one microphone message; return (VoiceState, addressed).

        Args:
            beam: the front end's beam before hum removal, float32 at 16 kHz.
            hum_lines: the front end's notch frequencies now (Hz).
            now: when it was handled (s).
            stamp: its header stamp (s), or None (MicrophoneClock).
        """
        while self.looks:
            self.latch.gaze(self.looks.popleft())
        while self.chunks:
            samples, rate, handled, chunk_stamp = self.chunks.popleft()
            self.activity.add_reference(samples, self.clock.at(handled, chunk_stamp), rate)
        if self.mirror is not None and list(hum_lines) != self.mirror.frequencies():
            self.mirror.set_frequencies(hum_lines)
        self.state = self.activity.process(beam)
        self.clock.heard(self.activity.count, len(beam), now, stamp)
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

    def process(self, beam, hum_lines, arrived, stamp=None):
        """Process one microphone message's beam (16 kHz, before hum removal); publish.

        Args:
            beam: float32 samples, +-1.
            hum_lines: the front end's notch frequencies now (Hz).
            arrived: time.monotonic() when the message arrived.
            stamp: the message's header stamp (s), or None.
        """
        before, was_addressed = self.tracker.state, self.tracker.addressed
        state, addressed = self.tracker.microphone(beam, hum_lines, arrived, stamp)
        self.voice_pub.publish(Bool(data=bool(state.speaking)))
        self.addressed_pub.publish(Bool(data=bool(addressed)))
        self.log_changes(before, was_addressed, state, addressed)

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
