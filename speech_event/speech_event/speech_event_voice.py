"""Publish whether someone other than Pepper is speaking, and whether to Pepper.

VoiceActivity decides, from what speech_event_echo's cancellers leave of the
microphones, whether someone other than Pepper is speaking.
VoiceActivityMonitor connects it to ROS for the speech_recognition node. It
runs on every microphone message, whether or not speech recognition is
listening or muted (text_to_speech mutes it while Pepper talks).

Also here, for the node's speech recognition: OnnxWrapper runs Silero VAD,
and SpeechSegmenter cuts speech segments for Whisper from its probabilities.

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

from collections import deque, namedtuple
import math
import threading
import time

import numpy as np
from scipy.signal import resample_poly
from std_msgs.msg import Bool

from .speech_event_echo import (decibels, Delay, EchoCanceller, EchoCancellers, estimate_delay,
                                mean_square, RATE, REFERENCE_RATE, ReferenceTimeline,
                                ResidualEchoSuppressor)
from .speech_event_front_end import (beamformer_weights, CHANNEL_FRONT_LEFT, Decimator,
                                     first_channel, HumRemover, StreamingEnhancer)

VoiceState = namedtuple(
    'VoiceState', 'speaking pepper_heard probability reduction_db delay_s')
VoiceState.__doc__ = """VoiceActivity's latest decision.

speaking:     someone other than Pepper is speaking.
pepper_heard: Pepper's voice (or its echo) reaches the microphones now.
probability:  the voice activity detector's output on the last frame, on
              the echo-cancelled signal.
reduction_db: how much of Pepper's voice the canceller removes, typically
              (median over the last seconds of Pepper speaking); 0 until known.
delay_s:      time from a chunk's arrival to its sound in the microphones.
"""

# One decision per frame. Each value is 10*log10 of a mean square, or 0..1.
FrameFeatures = namedtuple(
    'FrameFeatures',
    'start pepper_heard allowed probability mic_db residual_db echo_db '
    'reduction_db excess_db echo_correlation speech speaking')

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


class OnnxWrapper:
    """ONNX Runtime wrapper around the Silero VAD model.

    Holds the inference session and the model's recurrent state, and exposes
    per-chunk speech-probability inference at a fixed 16 kHz sample rate.

    Attributes:
        session (onnxruntime.InferenceSession): Loaded Silero VAD session.
        sample_rate (int): Sample rate the model expects (16000 Hz).
    """

    def __init__(self, path, force_onnx_cpu=False, logger=None):
        """Load the Silero VAD ONNX model and reset its recurrent state.

        Args:
            path (str): Path to the Silero VAD .onnx model file.
            force_onnx_cpu (bool): Run on CPU even when CUDA is available.
            logger (rclpy.impl.rcutils_logger.RcutilsLogger): Optional logger
                used to report the selected execution provider.
        """
        import onnxruntime   # here, so the module imports without it (tests, tools)

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 4
        opts.intra_op_num_threads = 4
        # ONNX Runtime's worker threads spin by default while waiting for work,
        # keeping their cores busy between Silero's sub-millisecond runs (as
        # dec_common's onnx_session.h does for the C++ nodes).
        opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
        opts.add_session_config_entry('session.inter_op.allow_spinning', '0')

        available_providers = onnxruntime.get_available_providers()

        if force_onnx_cpu:
            # Explicitly force CPU
            self.session = onnxruntime.InferenceSession(
                path, providers=['CPUExecutionProvider'], sess_options=opts)
            self.device = 'CPU (forced)'
        else:
            # Try to use GPU providers in priority order
            if 'CUDAExecutionProvider' in available_providers:
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            elif 'TensorrtExecutionProvider' in available_providers:
                providers = ['TensorrtExecutionProvider', 'CPUExecutionProvider']
            else:
                providers = ['CPUExecutionProvider']

            self.session = onnxruntime.InferenceSession(
                path, providers=providers, sess_options=opts)

            # Determine which provider was actually used
            provider = self.session.get_providers()[0]
            if 'CUDA' in provider:
                self.device = 'GPU (CUDA)'
            elif 'TensorRT' in provider or 'Tensorrt' in provider:
                self.device = 'GPU (TensorRT)'
            elif 'CPU' in provider:
                self.device = 'CPU'
            else:
                self.device = provider

        if logger:
            logger.info(f"Silero VAD using: {self.device}")
            logger.info(f"Available ONNX providers: {available_providers}")
            logger.info(f"Active ONNX provider: {self.session.get_providers()[0]}")

        # Always work with 16kHz (since we resample from 48kHz)
        self.sample_rate = 16000
        self._lock = threading.Lock()
        self.reset_states()

    def reset_states(self, batch_size=1):
        """Zero the model's recurrent state between speech segments.

        Args:
            batch_size (int): Number of independent audio streams to size the
                state for.
        """
        with self._lock:
            # context_size = 64 for 16kHz
            self._state = np.zeros((2, batch_size, 128), dtype=np.float32)
            self._context = np.zeros((batch_size, 64), dtype=np.float32)
            self._last_batch_size = batch_size

    def __call__(self, x: np.ndarray) -> float:
        """
        Process a single 512-sample chunk at 16kHz.

        Args:
            x: np.ndarray of shape (512,) at 16kHz

        Returns:
            float: Speech probability [0, 1]
        """
        with self._lock:
            # float32 is not optional: the ONNX graph's 'input' is float32, and
            # AudioBuffer arithmetic upstream can leave this float64.
            x = np.asarray(x, dtype=np.float32)

            # Ensure 2D: (batch_size, samples)
            if x.ndim == 1:
                x = x[np.newaxis, :]

            batch_size = x.shape[0]

            # Reset states if batch size changed
            if batch_size != self._last_batch_size:
                # reset_states() also acquires this lock, and threading.Lock is not
                # reentrant, so reset state inline here instead of calling it.
                self._state = np.zeros((2, batch_size, 128), dtype=np.float32)
                self._context = np.zeros((batch_size, 64), dtype=np.float32)
                self._last_batch_size = batch_size

            # Prepend context (64 samples for 16kHz)
            x_with_context = np.concatenate([self._context, x], axis=1)

            # Run ONNX inference
            ort_inputs = {
                'input': x_with_context,
                'state': self._state,
                'sr': np.array(self.sample_rate, dtype='int64')
            }
            ort_outs = self.session.run(None, ort_inputs)
            out, state = ort_outs

            # Update state and context for next call. ONNX already returns
            # numpy, so this is the array itself rather than a wrapper.
            self._state = state
            self._context = x_with_context[:, -64:]  # Keep last 64 samples
            self._last_batch_size = batch_size

            # Return speech probability as scalar
            return float(out.squeeze())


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


class SpeechRule:
    """Whether one frame is someone other than Pepper speaking (see VoiceActivity)."""

    def __init__(self, speech_threshold=0.7, neg_threshold=0.35, echo_speech_threshold=0.8,
                 echo_margin_db=0.0, max_echo_correlation=0.5, min_reduction_db=12.0):
        """Store the thresholds."""
        self.speech_threshold = float(speech_threshold)
        self.neg_threshold = float(neg_threshold)
        self.echo_speech_threshold = float(echo_speech_threshold)
        self.echo_margin_db = float(echo_margin_db)
        self.max_echo_correlation = float(max_echo_correlation)
        self.min_reduction_db = float(min_reduction_db)

    def __call__(self, frame, speaking):
        """Return whether *frame* (FrameFeatures; its speech and speaking unused) is speech.

        *speaking* is the state before the frame: with Pepper silent, speech
        goes on at the lower neg_threshold.
        """
        if frame.pepper_heard:
            return bool(frame.allowed and frame.reduction_db >= self.min_reduction_db
                        and frame.probability >= self.echo_speech_threshold
                        and frame.excess_db >= self.echo_margin_db
                        and frame.echo_correlation <= self.max_echo_correlation)
        return frame.probability >= (self.neg_threshold if speaking else self.speech_threshold)


class RefreshedVad:
    """A voice activity detector whose recurrent state never gets old.

    Silero VAD carries a recurrent state from frame to frame. Run for
    minutes on what the canceller leaves of Pepper's voice, that state goes
    deaf: on the robot (2026-12-23) a visitor clearly audible in the
    residual never reached 0.25, while a fresh instance on the same frames
    reached 0.95. Two instances run on every frame, each reset every
    *period* frames, half a period apart; the answer comes from the one
    reset longer ago, so it always has between half a period and a period
    of context.

    Args:
        make: callable returning a new detector: callable(512 float32
            samples) -> probability, with reset_states().
        period: frames between resets of each instance (at least 2).
    """

    def __init__(self, make, period):
        """Create the two instances."""
        self.vads = [make(), make()]
        self.period = max(2, int(period))
        self.count = 0

    def __call__(self, frame):
        """Return the speech probability of one frame."""
        half = self.period // 2
        ages = [(self.count + j * half) % self.period for j in range(2)]
        probabilities = []
        for vad, age in zip(self.vads, ages):
            if age == 0:
                vad.reset_states()
            probabilities.append(float(vad(frame)))
        self.count += 1
        return probabilities[int(np.argmax(ages))]

    def reset_states(self):
        """Forget both states (they then start again half a period apart)."""
        for vad in self.vads:
            vad.reset_states()
        self.count = 0


class SpeakingState:
    """Speech frames to `speaking`: on after min_frames of them, off after hangover_frames without.

    One frame missing does not break the run that turns it on.
    """

    def __init__(self, min_frames, hangover_frames):
        """Create it, not speaking."""
        self.min_frames = max(1, int(min_frames))
        self.hangover_frames = max(1, int(hangover_frames))
        self.reset()

    def reset(self):
        """Not speaking, no run."""
        self.speaking = False
        self.run = 0
        self.gap = 0
        self.quiet = 0

    @property
    def starting(self):
        """Speech frames have begun a run that may turn `speaking` on."""
        return self.run > 0 and not self.speaking

    def update(self, speech):
        """Advance by one frame; return `speaking`."""
        if speech:
            self.run += 1
            self.gap = 0
            self.quiet = 0
            if not self.speaking and self.run >= self.min_frames:
                self.speaking = True
            return self.speaking
        self.quiet += 1
        if self.speaking:
            if self.quiet >= self.hangover_frames:
                self.speaking = False
                self.run = 0
            return self.speaking
        self.gap += 1
        if self.gap > 1:
            self.run = 0
            self.gap = 0
        return self.speaking


class VoiceActivity:
    """Whether someone other than Pepper is speaking, from 16 kHz microphone audio.

    Feed it the microphone signal with process() and each chunk of Pepper's
    speech with add_reference() as it arrives. Each 512-sample frame (32 ms)
    gets a decision:

    * Pepper silent: the voice activity detector on the microphone signal,
      with the two thresholds speech_event uses (speech_threshold to start,
      neg_threshold to go on).
    * Pepper heard: on what the canceller leaves, three conditions: the
      detector says speech (echo_speech_threshold); it is at least
      echo_margin_db louder than what usually remains of Pepper's voice; and
      it does not look like the canceller's own estimate of Pepper's voice
      (correlation at most 0.5). No decision until this utterance's delay
      has been measured (about 1.6 s into it) and the canceller has shown,
      on this utterance, that it removes at least min_reduction_db of
      Pepper's voice: a canceller still learning, or one that lost track,
      would otherwise pass what is left of Pepper's voice for a visitor's.
      In simulation (Pepper's Kokoro voice through a made-up echo path, over
      the CSSR4Africa recordings of people speaking to Pepper), the detector
      alone fired on 46 % of a visitor's frames and 4 % of Pepper-only frames;
      the loudness condition removed most of the rest when the speaker
      distorts. Tune both on recordings from the robot
      (tools/evaluate_voice_activity.py).

    `speaking` starts after min_speech_s of such frames (one frame missing
    allowed) and ends after hangover_s without any.

    Args:
        vad: callable(512 float32 samples) -> speech probability, with its
            own recurrent state (a second Silero VAD instance).
        residual_filter: callable applied, in order, to each frame of what
            the canceller leaves before the detector hears it (the front
            end's hum notches), or None.
        channels: microphones in each process() block. With more than one,
            each gets its own canceller and the residuals are combined with
            *beam_weights* (StreamingEnhancer, 16 ms late).
        beam_weights: (F, channels) beamformer weights, for channels > 1.
        front_channel: the column the delay is measured on.
        suppressor: ResidualEchoSuppressor keyword arguments, or None: the
            detector then hears the canceller's output as it is.
        initial_delay_s: delay assumed until it has been measured.
        delay_range_s: (min, max) delay searched for the first measurement.
        filter_ms: length of the echo path the canceller models.
        echo_tail_s: Pepper's voice still echoes this long after it ends.
        settle_s: no decisions this long after the delay changes.
        record: keep every frame's FrameFeatures in `frames` (for tools).
    """

    FRAME = 512
    BLOCK = 256
    DELAY_WINDOW_S = 0.75     # reference used to measure the delay
    RECHECK_S = 2.0           # measured again this often during an utterance
    NARROW_S = 0.15           # later measurements search +-this around the delay
    MIN_CONFIDENCE = 10.0     # GCC-PHAT peak over median to accept a delay
    SHIFT_TOLERANCE = 0.02    # samples: a smaller change of delay is left as it is
    RECHECK_TOLERANCE = 0.5   # samples: later checks of an utterance move it only by more
    LEAD_S = 0.032            # the filter starts this long before the echo
    HISTORY_S = 4.0
    MAX_ECHO_CORRELATION = 0.5

    def __init__(self, vad, initial_delay_s=0.7, delay_range_s=(0.1, 1.5), filter_ms=256.0,
                 speech_threshold=0.7, neg_threshold=0.35, echo_speech_threshold=0.8,
                 echo_margin_db=0.0, min_reduction_db=12.0, min_speech_s=0.25,
                 hangover_s=0.4, echo_tail_s=0.3, settle_s=0.5, rate=RATE, record=False,
                 residual_filter=None, channels=1, beam_weights=None, front_channel=0,
                 suppressor=None):
        """Set up the canceller and an empty timeline."""
        self.vad = vad
        self.residual_filter = residual_filter
        self.rate = int(rate)
        self.exact_delay = float(initial_delay_s * rate)    # samples, with a fraction
        self.delay = int(round(self.exact_delay))            # the reference moves by whole ones
        self.delay_range = (int(round(delay_range_s[0] * rate)),
                            int(round(delay_range_s[1] * rate)))
        self.delay_measured = False
        self.lead = int(round(self.LEAD_S * rate))
        partitions = max(1, int(round(filter_ms / 1000.0 * rate / self.BLOCK)))
        self.channels = int(channels)
        self.front_channel = int(front_channel)
        if self.channels > 1:
            if beam_weights is None or np.shape(beam_weights)[1] != self.channels:
                raise ValueError('VoiceActivity: %d channels need (F, %d) beam weights'
                                 % (self.channels, self.channels))
            self.canceller = EchoCancellers(self.channels, self.BLOCK, partitions)
        else:
            self.canceller = EchoCanceller(self.BLOCK, partitions)
        self.beam_weights = beam_weights if self.channels > 1 else None
        self.suppressor_settings = dict(suppressor) if suppressor is not None else None
        self.suppressor = (ResidualEchoSuppressor(**self.suppressor_settings)
                           if self.suppressor_settings is not None else None)
        # What the detector hears is this many samples behind the microphones
        self.latency = ((StreamingEnhancer.LATENCY if self.beam_weights is not None else 0)
                        + (ResidualEchoSuppressor.LATENCY if self.suppressor else 0))
        self._build_stages()
        self.timeline = ReferenceTimeline(rate)
        self.rule = SpeechRule(speech_threshold, neg_threshold, echo_speech_threshold,
                               echo_margin_db, self.MAX_ECHO_CORRELATION, min_reduction_db)
        self.min_reduction_db = float(min_reduction_db)
        self.speaking_state = SpeakingState(int(round(min_speech_s * rate / self.FRAME)),
                                            int(round(hangover_s * rate / self.FRAME)))
        self.tail = int(round(echo_tail_s * rate))
        self.settle = int(round(settle_s * rate))
        self.record = record
        self.frames = []
        self.count = 0                       # microphone samples received
        self.history = np.zeros(0, np.float32)
        self.history_start = 0               # sample count of history[0]
        self.reductions = deque(maxlen=int(3.0 * rate / self.FRAME))
        self.latest = None                   # the latest utterance heard
        self.noise = None                    # microphone floor, mean square
        self._reset_stream()

    @property
    def speaking(self):
        """Return whether someone other than Pepper is speaking, as of the last frame."""
        return self.speaking_state.speaking

    def _build_stages(self):
        """Fresh beams and delay lines (no audio buffered)."""
        self.beams = None
        if self.beam_weights is not None:
            # microphones, residuals, echo estimates; the reference waits as long
            self.beams = [StreamingEnhancer(self.beam_weights) for _ in range(3)]
            self.reference_delay = Delay(StreamingEnhancer.LATENCY)
        if self.suppressor is not None:
            self.suppressor.clear()
            self.suppressor_delays = [Delay(ResidualEchoSuppressor.LATENCY) for _ in range(3)]

    def _reset_stream(self):
        """Forget the partial block and frame, and the speaking state."""
        self.pending = (np.zeros((0, self.channels), np.float32) if self.channels > 1
                        else np.zeros(0, np.float32))
        self.block_start = self.count
        self.frame_parts = ([], [], [], [])  # microphone, residual, echo, what the VAD hears
        self.frame_start = self.count
        self.settled_from = self.count + self.settle
        self.speaking_state.reset()
        self.state = VoiceState(False, False, 0.0, 0.0, self.exact_delay / self.rate)

    def reset(self):
        """Start again after the microphone stream stopped (the sample count no longer matches)."""
        self.timeline.clear()
        self.latest = None
        self.history = np.zeros(0, np.float32)
        self.history_start = self.count
        if hasattr(self.vad, 'reset_states'):
            self.vad.reset_states()
        self._build_stages()
        self._reset_stream()

    def add_reference(self, samples, arrival=None, sample_rate=REFERENCE_RATE):
        """Add a chunk of Pepper's speech (float, +-1) that arrived at microphone sample *arrival*.

        *arrival* defaults to the samples received so far; the caller can
        interpolate between microphone messages for a closer value.
        """
        if arrival is None:
            arrival = self.count
        self.timeline.add(samples, arrival, sample_rate)

    def process(self, microphone):
        """Process 16 kHz microphone samples, (n,) or (n, channels); return the VoiceState."""
        microphone = np.asarray(microphone, np.float32)
        if self.channels > 1:
            if microphone.ndim != 2 or microphone.shape[1] != self.channels:
                raise ValueError('VoiceActivity: expected (n, %d) microphone samples, got %s'
                                 % (self.channels, microphone.shape))
            front = microphone[:, self.front_channel]
        else:
            microphone = microphone.reshape(-1)
            front = microphone
        self.count += microphone.shape[0]
        self.history = np.concatenate([self.history, front])
        excess = self.history.size - int(self.HISTORY_S * self.rate)
        if excess > 0:
            self.history = self.history[excess:]
            self.history_start += excess
        self.pending = np.concatenate([self.pending, microphone])
        while self.pending.shape[0] >= self.BLOCK:
            block, self.pending = self.pending[:self.BLOCK], self.pending[self.BLOCK:]
            self._process_block(block)
        self._check_delays()
        self.timeline.prune(self.block_start - self.rate, self.delay,
                            self.tail + self.canceller.partitions * self.BLOCK)
        return self.state

    # ── Delay ───────────────────────────────────────────────────────────────

    def _microphone(self, start, n):
        """Return microphone samples start .. start+n-1, or None if not all kept."""
        a = start - self.history_start
        if a < 0 or a + n > self.history.size:
            return None
        return self.history[a:a + n]

    def _check_delays(self):
        """Measure the delay on each utterance once enough of it has been heard.

        The first measurement searches delay_range_s; later ones search
        +-NARROW_S around the current delay, and the whole range again when
        that finds nothing while the canceller is not doing its job.
        """
        window = int(self.DELAY_WINDOW_S * self.rate)
        narrow = int(self.NARROW_S * self.rate)
        for u in self.timeline.utterances:
            while u.next_check + window <= u.length:
                wide = not self.delay_measured
                lo, hi = (self.delay_range if wide
                          else (max(0, self.delay - narrow), self.delay + narrow))
                if self.count < u.arrival + u.next_check + hi + window:
                    break                      # not heard yet
                k0 = u.next_check
                u.next_check += int(self.RECHECK_S * self.rate)
                reference = u.segment(k0, window)
                if mean_square(reference) < 1e-7:
                    continue
                found = self._measure(u, k0, reference, lo, hi)
                lost = self._typical_reduction() < self.min_reduction_db
                if found is None and not wide and lost:
                    found = self._measure(u, k0, reference, *self.delay_range)
                if found is not None:
                    first = not u.confirmed
                    u.confirmed = True
                    self.delay_measured = True
                    self._set_delay(found, first)

    def _measure(self, u, k0, reference, lo, hi):
        """Return the delay of *u* from its sample k0 on, searched in lo .. hi (or None)."""
        microphone = self._microphone(u.arrival + k0 + lo, (hi - lo) + reference.size)
        if microphone is None:
            return None
        lag, confidence = estimate_delay(reference, microphone, hi - lo, self.rate)
        return lo + lag if confidence >= self.MIN_CONFIDENCE else None

    def _set_delay(self, delay, first=True):
        """Use *delay* (samples, with a fraction) from now on, keeping the echo path learnt.

        The reference moves by whole samples (realign), the filters by the
        rest (shift): each of Pepper's utterances starts with its own small
        offset, and the filters would otherwise take seconds to learn the
        path again. They learn only from utterances whose delay is measured
        (_process_block), so on the first measurement of one (*first*) they
        still hold the path at the previous utterance's delay.

        A later check of the same utterance is used only when the canceller
        is not doing its job: by then the filters have learnt this
        utterance at its delay, small errors included, and moving the
        reference would undo that.
        """
        change = delay - self.exact_delay
        if abs(change) < (self.SHIFT_TOLERANCE if first else self.RECHECK_TOLERANCE):
            return
        if not first and (len(self.reductions) >= 8
                          and self._typical_reduction() >= self.min_reduction_db):
            return
        whole = int(round(delay))
        before = self.exact_delay - self.delay          # the fraction the filters are at
        if whole != self.delay:
            self.delay = whole
            n = (self.canceller.partitions + 1) * self.BLOCK
            self.canceller.realign(
                self.timeline.block(self.block_start - n, n, self.delay - self.lead))
        self.canceller.shift((delay - whole) - before)
        self.exact_delay = float(delay)
        if not first:
            self.reductions.clear()
        if abs(change) > self.lead:
            # Further than the filter reaches: what it learnt was not this echo
            self.reductions.clear()
            self.settled_from = self.block_start + self.settle

    def _typical_reduction(self):
        """Return the median echo reduction of the last frames of Pepper speaking (dB)."""
        return float(np.median(self.reductions)) if self.reductions else 0.0

    # ── Echo cancelling and the decision ────────────────────────────────────

    def _process_block(self, block):
        """Cancel the echo in one block; decide once a frame is complete."""
        reference = self.timeline.block(self.block_start, self.BLOCK, self.delay - self.lead)
        # Learning while someone else speaks, or from an utterance whose delay
        # is not confirmed yet (and may be a little off), would spoil the
        # echo path learnt so far; learning before any delay is known would
        # learn one that moves as soon as it is measured.
        reach = self.canceller.partitions * self.BLOCK
        current = self.timeline.heard(self.block_start, self.block_start + self.BLOCK,
                                      self.delay - self.lead, reach)
        aligned = self.delay_measured and all(u.confirmed for u in current)
        state = self.speaking_state
        self.canceller.adapting = aligned and not (state.speaking or state.starting)
        residual, echo = self.canceller.process(reference, block)
        if self.beams is not None:
            block, residual, echo = (b.process(x) for b, x in zip(self.beams,
                                                                  (block, residual, echo)))
            reference = self.reference_delay.process(reference)
        heard = residual
        if self.suppressor is not None:
            learn = (self.canceller.adapting and len(self.reductions) >= 8
                     and self._typical_reduction() >= self.min_reduction_db)
            heard = self.suppressor.process(residual, echo, reference, learn)
            block, residual, echo = (d.process(x) for d, x in zip(self.suppressor_delays,
                                                                  (block, residual, echo)))
        self.block_start += self.BLOCK
        parts = self.frame_parts
        for part, x in zip(parts, (block, residual, echo, heard)):
            part.append(x)
        if len(parts[0]) * self.BLOCK >= self.FRAME:
            mic, res, est, vad_in = (np.concatenate(p) for p in parts)
            self.frame_parts = ([], [], [], [])
            # The beam and the suppressor make what is decided on `latency` late
            self._decide(self.frame_start - self.latency, mic, res, est, vad_in)
            self.frame_start = self.block_start

    def _decide(self, start, mic, residual, echo, heard=None):
        """Classify one frame and update `speaking`.

        *heard* is what the detector hears (the suppressor's output), by
        default the residual; the loudness and correlation checks use the
        canceller's residual and echo estimate.
        """
        heard = residual if heard is None else heard
        heard_by_vad = heard if self.residual_filter is None else self.residual_filter(heard)
        probability = float(self.vad(np.asarray(heard_by_vad, np.float32)))
        utterances = self.timeline.heard(start, start + self.FRAME, self.delay, self.tail)
        heard = bool(utterances)
        if heard and utterances[-1] is not self.latest:
            # A new utterance: how much of it is removed is measured afresh,
            # so a canceller not yet right for it never passes for a good one
            self.latest = utterances[-1]
            self.reductions.clear()
        p_mic, p_res, p_echo = mean_square(mic), mean_square(residual), mean_square(echo)
        typical = self._typical_reduction()
        noise = self.noise if self.noise is not None else 1e-9
        excess = correlation = 0.0
        allowed = aligned = True
        if heard:
            # Its delay measured: the canceller is aligned with this utterance
            aligned = all(u.confirmed for u in utterances)
            expected = p_echo * 10.0 ** (-typical / 10.0) + noise
            excess = decibels(p_res) - decibels(expected)
            norm = np.sqrt(p_res * p_echo) * len(residual)
            correlation = abs(float(np.dot(residual, echo))) / norm if norm > 0 else 0.0
            # (and the rule: typical at least min_reduction_db)
            allowed = aligned and start >= self.settled_from and len(self.reductions) >= 8
        frame = FrameFeatures(start, heard, allowed, probability, decibels(p_mic),
                              decibels(p_res), decibels(p_echo), typical, excess, correlation,
                              None, None)
        was_speaking = self.speaking
        speech = self.rule(frame, was_speaking)
        if heard:
            # What usually remains of Pepper's voice: frames with its echo
            # clearly above the floor, and nobody else speaking.
            if aligned and not speech and not was_speaking and p_echo > 4.0 * noise:
                self.reductions.append(decibels(p_mic) - decibels(p_res))
        elif probability < self.rule.neg_threshold:
            self.noise = p_mic if self.noise is None else 0.95 * self.noise + 0.05 * p_mic
        speaking = self.speaking_state.update(speech)
        self.state = VoiceState(speaking, heard, probability, self._typical_reduction(),
                                self.exact_delay / self.rate)
        if self.record:
            self.frames.append(frame._replace(speech=speech, speaking=speaking))


class SpeechSegmenter:
    """Speech segments for transcription, cut from 16 kHz audio by a speech probability.

    chunks() splits the audio into the 512-sample chunks the detector takes;
    the caller gets each chunk's probability and passes both to step(). A
    segment starts on a chunk at or above speech_threshold, beginning with
    up to lookback_samples of the audio just before that chunk. It ends after
    min_silence_chunks chunks below neg_threshold in a row ('silence') or
    after max_chunks chunks ('max_duration'); end() then gives its audio.

    Attributes:
        active: a segment is being collected.
        buffer: the segment's audio so far, a list of float32 arrays (the
            lookback first).
        silence_chunks: chunks below neg_threshold since the last speech.
    """

    CHUNK = 512

    def __init__(self, speech_threshold, neg_threshold, min_silence_chunks, max_chunks,
                 lookback_samples):
        """Create it, with no audio and no segment."""
        self.speech_threshold = speech_threshold
        self.neg_threshold = neg_threshold
        self.min_silence_chunks = min_silence_chunks
        self.max_chunks = max_chunks
        self.lookback = deque(maxlen=lookback_samples)
        self.pending = np.zeros(0, dtype=np.float32)
        self.active = False
        self.reset()

    def reset(self):
        """Forget the segment's audio and counts (not `active`)."""
        self.buffer = []
        self.silence_chunks = 0
        self.chunk_count = 0

    def drop(self):
        """Abandon the segment being collected, if any."""
        self.active = False
        self.reset()

    def clear_audio(self):
        """Forget the lookback and the samples waiting for a whole chunk."""
        self.lookback.clear()
        self.pending = np.zeros(0, dtype=np.float32)

    def chunks(self, audio, intense):
        """Yield the 512-sample chunks of 16 kHz *audio* for the detector, keeping the lookback.

        The lookback holds the audio from just before the chunk being
        classified, in order: a chunk goes into it only after the caller has
        classified it (when the generator resumes), so a segment starts with
        up to lookback_samples of audio from before the chunk that started
        speech, then that chunk. (Filling the lookback with the whole message
        first put audio from after that chunk into it and repeated it in the
        segment.)

        Args:
            audio: float samples at 16 kHz.
            intense: the message passed the intensity gate (or speech is
                being collected); if not, the audio skips the detector and
                only goes into the lookback.
        """
        if not intense:
            # Lookback only, in order: a partial chunk waiting for the detector came first.
            self.lookback.extend(self.pending)
            self.lookback.extend(audio)
            self.pending = np.zeros(0, dtype=np.float32)
            return
        self.pending = np.concatenate([self.pending, audio])
        while len(self.pending) >= self.CHUNK:
            chunk = self.pending[:self.CHUNK]
            self.pending = self.pending[self.CHUNK:]
            yield chunk
            self.lookback.extend(chunk)

    def step(self, chunk, probability):
        """Add one chunk with its speech probability (two thresholds, hysteresis).

        Returns:
            'start' when it starts a segment, 'silence' or 'max_duration' when
            the segment should end (then call end()), else None.
        """
        is_speech = probability >= self.speech_threshold
        if not self.active:
            if not is_speech:
                return None
            self.active = True
            self.silence_chunks = 0
            self.chunk_count = 1
            self.buffer = [np.array(list(self.lookback), dtype=np.float32), chunk.copy()]
            return 'start'
        self.buffer.append(chunk.copy())
        self.chunk_count += 1
        if is_speech:
            self.silence_chunks = 0
        elif probability < self.neg_threshold:
            self.silence_chunks += 1
            if self.silence_chunks >= self.min_silence_chunks:
                return 'silence'
        return 'max_duration' if self.chunk_count >= self.max_chunks else None

    def end(self):
        """End the segment: return its audio (float32; None if there is none) and forget it."""
        audio = np.concatenate(self.buffer).astype(np.float32) if self.buffer else None
        self.drop()
        return audio
