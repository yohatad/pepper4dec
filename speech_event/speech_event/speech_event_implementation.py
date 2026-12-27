"""speech_event_implementation.py

Implements SpeechRecognitionNode, a lifecycle node that turns Pepper's four
microphones into one enhanced 16 kHz channel (the front end in
speech_event_front_end.py: beamforming toward the head's look direction and
fan/mains hum removal), runs Silero VAD over it, cuts speech segments
(SpeechSegmenter in speech_event_voice.py), and transcribes them with
Whisper, or with ElevenLabs Scribe in the cloud (asr_engine "elevenlabs",
speech_event_elevenlabs.py). Results are either published to a topic or
returned through an ASR action server, depending on the `action_server`
parameter.

Lifecycle:
    configure  -> read and validate parameters, load the Silero VAD and Whisper
                  models (or set up the ElevenLabs client), construct the
                  front end, initialize VAD/speech buffers and action-server
                  state, create the set_enabled
                  service, the optional action server, and the managed
                  publishers
    activate   -> activate the managed publishers and subscribe to the
                  microphone topic
    deactivate -> destroy the audio subscription and deactivate the managed
                  publishers
    cleanup    -> destroy the publishers, service, and action server, and
                  release the Whisper and Silero instances
    shutdown   -> log that the node is shutting down

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: November 8, 2025
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import math
import time
import wave
from datetime import datetime
import numpy as np
import os
import rclpy
import threading
from concurrent.futures import ThreadPoolExecutor
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from dec_interfaces.action import SpeechRecognition

from ament_index_python.packages import get_package_share_directory
from rclpy.lifecycle import LifecycleNode, TransitionCallbackReturn
from std_msgs.msg import Float32, String
from std_srvs.srv import SetBool
from naoqi_bridge_msgs.msg import AudioBuffer
from faster_whisper import WhisperModel
from scipy.signal import resample_poly
from .speech_event_front_end import (BEAMFORMERS, channel, CHANNEL_FRONT_LEFT, FrontEnd,
                                     microphones)
from .speech_event_elevenlabs import API_KEY_ENV, ElevenLabsScribe
from .speech_event_voice import (
    ACTIVITY_PARAMETERS, activity_settings, OnnxWrapper, SpeechSegmenter, stamp_seconds,
    voice_vad, VoiceActivityMonitor)

# Speech-to-text backends: whisper = faster-whisper on this machine,
# elevenlabs = ElevenLabs Scribe (cloud; key in ELEVENLABS_API_KEY).
ASR_ENGINES = ("whisper", "elevenlabs")


def save_utterance(directory, audio, text, rate=16000, when=None):
    """Write one utterance as it was transcribed: a WAV and its transcript.

    <directory>/utterance_<YYYYmmdd-HHMMSS-mmm>.wav, 16-bit PCM mono at
    `rate` (the float samples rounded once), and a .txt next to it with the
    transcript. Returns the WAV path.
    """
    when = when or datetime.now()
    stem = os.path.join(directory, when.strftime("utterance_%Y%m%d-%H%M%S-") +
                        f"{when.microsecond // 1000:03d}")
    pcm = np.clip(np.round(np.asarray(audio, dtype=np.float64) * 32768.0),
                  -32768, 32767).astype("<i2")
    with wave.open(stem + ".wav", "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(rate))
        wav.writeframes(pcm.tobytes())
    with open(stem + ".txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return stem + ".wav"


class SpeechRecognitionNode(LifecycleNode):
    """Lifecycle node that performs voice-activity detection and speech-to-text transcription."""

    def _vlog(self, msg: str) -> None:
        """Log at INFO only with verbose_mode on (per-event detail)."""
        if getattr(self, 'verbose_mode', False):
            self.get_logger().info(msg)

    def __init__(self):
        """Declare parameters only; model loading is deferred to on_configure().

        Declaring them here (rather than reading a pre-loaded config dict)
        means they survive repeated configure/cleanup cycles and can be
        overridden with `ros2 param set`.
        """
        super().__init__("speech_recognition")

        # Declare parameters in __init__ so they are settable from launch/CLI before configure
        self.declare_parameter("sample_rate", 16000)
        self.declare_parameter("input_sample_rate", 48000)
        self.declare_parameter("device", "cuda")
        self.declare_parameter("compute_type", "float16")
        self.declare_parameter("language", "en")
        self.declare_parameter("whisper_model_id", "deepdml/faster-whisper-large-v3-turbo-ct2")
        self.declare_parameter("asr_engine", "whisper")
        self.declare_parameter("elevenlabs_stt_model", "scribe_v2")
        self.declare_parameter("speech_threshold", 0.7)
        self.declare_parameter("neg_threshold", 0.35)
        self.declare_parameter("min_silence_duration_ms", 800)
        self.declare_parameter("max_speech_duration_s", 10.0)
        self.declare_parameter("min_speech_duration", 0.3)
        self.declare_parameter("pre_speech_buffer_ms", 200)
        self.declare_parameter("intensity_threshold", 0.001)
        self.declare_parameter("transcription_timeout_s", 5.0)
        self.declare_parameter("audio_gap_timeout_s", 1.0)
        self.declare_parameter("microphone_topic", "/audio")
        self.declare_parameter("action_server", True)
        self.declare_parameter("verbose_mode", False)
        # Save every utterance passed to Whisper (16 kHz WAV + transcript)
        # in this directory; "" = off.
        self.declare_parameter("save_utterances_dir", "")
        self.declare_parameter("vad_always_active", True)
        # Front end (speech_event_front_end.py). false = the front-left
        # microphone resampled per message, exactly as before it existed.
        self.declare_parameter("front_end_enabled", True)
        self.declare_parameter("beamformer", "delay_and_sum")
        self.declare_parameter("look_azimuth_deg", 0.0)
        self.declare_parameter("min_white_noise_gain_db", -10.0)
        self.declare_parameter("postfilter_enabled", False)
        self.declare_parameter("postfilter_gain_floor_db", -12.0)
        self.declare_parameter("hum_removal_enabled", True)
        self.declare_parameter("hum_highpass_hz", 70.0)
        self.declare_parameter("hum_max_frequency_hz", 7500.0)
        self.declare_parameter("hum_min_prominence_db", 10.0)
        self.declare_parameter("hum_notch_bandwidth_hz", 4.0)
        self.declare_parameter("hum_max_lines", 20)
        # Comma-separated Hz; empty = detect. A string, because an empty list
        # in a Humble parameter file has no type and fails to load.
        self.declare_parameter("hum_frequencies_hz", "")
        # Voice activity (speech_event_voice.py): someone other than Pepper is
        # speaking, with Pepper's own voice cancelled; and to Pepper.
        self.declare_parameter("voice_activity_enabled", True)
        self.declare_parameter("reference_audio_topic", "/text_to_speech/reference_audio")
        self.declare_parameter("gaze_topic", "/face_detection/data")
        self.declare_parameter("gaze_window_s", 1.5)
        self.declare_parameter("gaze_required", True)
        self.declare_parameter("voice_min_speech_s", 0.25)
        self.declare_parameter("voice_hangover_s", 0.4)
        self.declare_parameter("voice_vad_reset_s", 2.0)
        self.declare_parameter("echo_microphones", "all")
        self.declare_parameter("echo_suppressor_enabled", True)
        self.declare_parameter("echo_suppressor_floor_db", -30.0)
        self.declare_parameter("echo_suppressor_overestimate", 4.0)
        self.declare_parameter("echo_initial_delay_s", 0.7)
        self.declare_parameter("echo_delay_min_s", 0.1)
        self.declare_parameter("echo_delay_max_s", 1.5)
        self.declare_parameter("echo_filter_ms", 256.0)
        self.declare_parameter("echo_tail_s", 0.3)
        self.declare_parameter("echo_speech_threshold", 0.8)
        self.declare_parameter("echo_margin_db", -3.0)
        self.declare_parameter("echo_min_reduction_db", 12.0)

        # Set by stop_for_shutdown() on Ctrl+C; a running goal then aborts.
        self._shutting_down = False

    # ── Lifecycle callbacks ─────────────────────────────────────────────────────

    def on_configure(self, _state) -> TransitionCallbackReturn:
        """Load the VAD/Whisper models and front end; create publishers/services/action server."""
        # ── Read parameters ──────────────────────────────────────────────────
        self.sample_rate = int(self.get_parameter("sample_rate").value)
        self.input_sample_rate = int(self.get_parameter("input_sample_rate").value)
        self.device = self.get_parameter("device").value
        self.compute_type = self.get_parameter("compute_type").value
        self.language = self.get_parameter("language").value
        self.whisper_model_id = self.get_parameter("whisper_model_id").value
        self.asr_engine = str(self.get_parameter("asr_engine").value).strip()
        self.elevenlabs_stt_model = str(self.get_parameter("elevenlabs_stt_model").value).strip()
        self.speech_threshold = float(self.get_parameter("speech_threshold").value)
        self.neg_threshold = float(self.get_parameter("neg_threshold").value)
        self.min_silence_duration_ms = int(self.get_parameter("min_silence_duration_ms").value)
        self.max_speech_duration_s = float(self.get_parameter("max_speech_duration_s").value)
        self.min_speech_duration = float(self.get_parameter("min_speech_duration").value)
        self.pre_speech_buffer_ms = int(self.get_parameter("pre_speech_buffer_ms").value)
        self.intensity_threshold = float(self.get_parameter("intensity_threshold").value)
        self.transcription_timeout_s = float(self.get_parameter("transcription_timeout_s").value)
        self.audio_gap_timeout_s = float(self.get_parameter("audio_gap_timeout_s").value)
        self.microphone_topic = self.get_parameter("microphone_topic").value
        self.action_server_enabled = bool(self.get_parameter("action_server").value)
        self.verbose_mode = bool(self.get_parameter("verbose_mode").value)
        self.save_utterances_dir = os.path.expanduser(
            str(self.get_parameter("save_utterances_dir").value).strip())
        if self.save_utterances_dir:
            try:
                os.makedirs(self.save_utterances_dir, exist_ok=True)
                self.get_logger().info(
                    f"Saving every utterance passed to Whisper in {self.save_utterances_dir}")
            except OSError as e:
                self.get_logger().error(
                    f"Cannot create save_utterances_dir {self.save_utterances_dir}: {e}; "
                    "utterances are not saved")
                self.save_utterances_dir = ""
        self.vad_always_active = bool(self.get_parameter("vad_always_active").value)
        self.voice_activity_enabled = bool(self.get_parameter("voice_activity_enabled").value)
        p = self.get_parameter
        self.front_end_enabled = bool(p("front_end_enabled").value)
        self.beamformer = p("beamformer").value
        look_azimuth_deg = float(p("look_azimuth_deg").value)
        min_wng_db = float(p("min_white_noise_gain_db").value)
        postfilter_floor_db = (float(p("postfilter_gain_floor_db").value)
                               if bool(p("postfilter_enabled").value) else None)
        hum_enabled = bool(p("hum_removal_enabled").value)
        hum_fixed_raw = str(p("hum_frequencies_hz").value).strip()

        # ── Validate ─────────────────────────────────────────────────────────
        errors = []
        hum_fixed = None
        if hum_fixed_raw:
            try:
                hum_fixed = [float(f) for f in hum_fixed_raw.split(",") if f.strip()]
            except ValueError:
                errors.append(f"hum_frequencies_hz={hum_fixed_raw!r} must be comma-separated Hz")
        if self.audio_gap_timeout_s < 0:
            errors.append(f"audio_gap_timeout_s={self.audio_gap_timeout_s} must be >= 0 "
                          "(0 = off)")
        if self.front_end_enabled:
            if self.beamformer not in BEAMFORMERS:
                errors.append(f"beamformer={self.beamformer!r} must be one of {BEAMFORMERS}")
            if self.sample_rate != 16000:
                errors.append(f"sample_rate={self.sample_rate}: the front end outputs 16000 Hz; "
                              "set front_end_enabled false for another rate")
        if self.sample_rate <= 0:
            errors.append(f"sample_rate={self.sample_rate} must be > 0")
        if self.input_sample_rate <= 0:
            errors.append(f"input_sample_rate={self.input_sample_rate} must be > 0")
        if not (0.0 <= self.speech_threshold <= 1.0):
            errors.append("speech_threshold out of [0,1]")
        if not (0.0 <= self.neg_threshold <= 1.0):
            errors.append("neg_threshold out of [0,1]")
        if self.min_silence_duration_ms < 0:
            errors.append("min_silence_duration_ms must be >= 0")
        if self.max_speech_duration_s <= 0:
            errors.append("max_speech_duration_s must be > 0")
        if self.min_speech_duration < 0:
            errors.append("min_speech_duration must be >= 0")
        if self.pre_speech_buffer_ms < 0:
            errors.append("pre_speech_buffer_ms must be >= 0")
        if self.intensity_threshold < 0:
            errors.append("intensity_threshold must be >= 0")
        if self.transcription_timeout_s <= 0:
            errors.append("transcription_timeout_s must be > 0")
        if self.asr_engine not in ASR_ENGINES:
            errors.append(f"asr_engine={self.asr_engine!r} must be one of {ASR_ENGINES}")
        elif self.asr_engine == "elevenlabs" and self.sample_rate != 16000:
            errors.append(f"sample_rate={self.sample_rate}: ElevenLabs gets 16 kHz PCM; "
                          "use 16000 with asr_engine elevenlabs")
        if errors:
            for e in errors:
                self.get_logger().error(f'Parameter error: {e}')
            return TransitionCallbackReturn.FAILURE
        self.get_logger().info("All parameters validated successfully")

        # ── Load Silero VAD ───────────────────────────────────────────────────
        try:
            package_path = get_package_share_directory('speech_event')
            silero_path = os.path.join(package_path, 'models', 'silero_vad.onnx')
            self.silero_model = OnnxWrapper(silero_path, logger=self.get_logger())
            self.get_logger().info(f"Silero VAD loaded for {self.sample_rate}Hz")
        except Exception as e:
            self.get_logger().error(f"Failed to load Silero VAD: {e}")
            return TransitionCallbackReturn.FAILURE

        # ── Speech-to-text: ElevenLabs (cloud) or Whisper (local) ────────────
        self.whisper = None
        self.scribe = None
        if self.asr_engine == "elevenlabs":
            try:
                self.scribe = ElevenLabsScribe(
                    os.environ.get(API_KEY_ENV, ""), model_id=self.elevenlabs_stt_model,
                    language=self.language, timeout_s=self.transcription_timeout_s)
            except ValueError as e:
                self.get_logger().error(f"asr_engine elevenlabs: {e}")
                return TransitionCallbackReturn.FAILURE
            self.get_logger().info(
                f"Speech-to-text: ElevenLabs {self.elevenlabs_stt_model}, language "
                f"{self.scribe.language or 'auto-detected'} (Whisper not loaded)")
        else:
            try:
                self.get_logger().info(f"Loading Whisper model on device: {self.device}...")
                self.whisper = WhisperModel(
                    self.whisper_model_id,
                    device=self.device,
                    compute_type=self.compute_type,
                    num_workers=1,
                    cpu_threads=4,
                )
                if self.device == "cuda":
                    # WhisperModel() above raises if CUDA was requested and is
                    # not usable, so reaching here means CTranslate2 is on the
                    # GPU.
                    self.get_logger().info("Whisper running on CUDA")
                self.get_logger().info("Whisper model loaded.")
                self.warmup_whisper()
            except Exception as e:
                self.get_logger().error(f"Failed to load Whisper: {e}")
                return TransitionCallbackReturn.FAILURE

        # ── Front end ─────────────────────────────────────────────────────────
        self.front_end = None
        self.hum_lines = []
        if self.front_end_enabled:
            hum = None
            if hum_enabled:
                hum = dict(
                    highpass_hz=float(p("hum_highpass_hz").value),
                    max_frequency_hz=float(p("hum_max_frequency_hz").value),
                    min_prominence_db=float(p("hum_min_prominence_db").value),
                    bandwidth_hz=float(p("hum_notch_bandwidth_hz").value),
                    max_lines=int(p("hum_max_lines").value),
                    fixed_frequencies=hum_fixed)
            self.front_end = FrontEnd(self.beamformer, look_azimuth_deg, min_wng_db,
                                      postfilter_floor_db, hum, logger=self.get_logger())
            self.get_logger().info(
                f"Front end: beamformer {self.beamformer} at {look_azimuth_deg:.0f} deg, "
                f"post-filter {'off' if postfilter_floor_db is None else 'on'}, hum removal "
                + ("off" if not hum_enabled else
                   f"at {hum_fixed} Hz" if hum_fixed else "on (detected lines)"))
        else:
            self.get_logger().info("Front end: off (front-left microphone, resampled per message)")

        # ── Voice activity: Pepper's voice cancelled, any time ────────────────
        self.voice_monitor = None
        if self.voice_activity_enabled:
            try:
                self.voice_monitor = VoiceActivityMonitor(
                    self, voice_vad(lambda: OnnxWrapper(silero_path),
                                    float(self.get_parameter("voice_vad_reset_s").value)),
                    self.voice_activity_settings(),
                    hum=(self.front_end.hum if self.front_end is not None else None))
            except Exception as e:
                self.get_logger().error(f"Failed to set up voice activity: {e}")
                return TransitionCallbackReturn.FAILURE
            self.get_logger().info(
                "Voice activity: /speech_event/voice_activity and /speech_event/addressed, "
                f"Pepper's voice from {self.voice_monitor.reference_topic} cancelled")

        # ── VAD / speech buffers ──────────────────────────────────────────────
        chunk = SpeechSegmenter.CHUNK
        self.segmenter = SpeechSegmenter(
            self.speech_threshold, self.neg_threshold,
            min_silence_chunks=int(
                (self.min_silence_duration_ms / 1000.0) * self.sample_rate / chunk),
            max_chunks=int(self.max_speech_duration_s * self.sample_rate / chunk),
            lookback_samples=int((self.pre_speech_buffer_ms / 1000.0) * self.sample_rate))
        # Audio-gap watchdog: monotonic time the last audio callback ended,
        # and whether the current gap was already handled.
        self.last_audio_time = None
        self.gap_handled = True
        self.gap_timer = None

        # ── Transcription thread pool ─────────────────────────────────────────
        self.transcription_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="whisper")
        self.transcription_lock = threading.Lock()
        self.is_transcribing = False
        self.transcribed_text = ""

        # ── Action server state ───────────────────────────────────────────────
        self.action_server_lock = threading.Lock()
        self.action_started = False
        self.action_goal_complete = threading.Event()
        self.speech_detected_event = threading.Event()
        # Set when the speaker's segment has ended and gone to transcription:
        # transcription_timeout_s counts from then, not from speech onset.
        self.transcription_submitted_event = threading.Event()
        self._current_goal_handle = None
        # Set when a goal starts; the audio thread then drops any segment that
        # began before the goal (e.g. the tail of the robot's own speech).
        self._drop_stale_segment = False
        self.asr_action_server = None
        self._action_cb_group = MutuallyExclusiveCallbackGroup()
        self._audio_cb_group = MutuallyExclusiveCallbackGroup()

        if self.action_server_enabled:
            self.initialize_action_server()

        # ── Service (always available after configure) ────────────────────────
        self.listening_enabled = True
        self.set_enabled_service = self.create_service(
            SetBool, '/speech_event/set_enabled', self._set_enabled_callback)

        # ── Managed publishers ────────────────────────────────────────────────
        self.vad_prob_pub = self.create_lifecycle_publisher(
            Float32, "/speech_event/vad_speech_prob", 10)
        self.asr_pub = self.create_lifecycle_publisher(String, "/speech_event/text", 10)

        self.get_logger().info(
            f"SpeechRecognitionNode configured — "
            f"VAD: speech_thresh={self.speech_threshold}, neg_thresh={self.neg_threshold}, "
            f"min_silence={self.min_silence_duration_ms}ms | "
            f"action_server={'enabled' if self.action_server_enabled else 'disabled'}"
        )
        return TransitionCallbackReturn.SUCCESS

    def voice_activity_settings(self) -> dict:
        """Return the settings of the VoiceActivityMonitor, from the parameters."""
        p = self.get_parameter
        return dict(
            reference_topic=str(p("reference_audio_topic").value),
            gaze_topic=str(p("gaze_topic").value),
            gaze_window_s=float(p("gaze_window_s").value),
            gaze_required=bool(p("gaze_required").value),
            verbose=self.verbose_mode,
            activity=activity_settings(
                {name: p(name).value for name in ACTIVITY_PARAMETERS}))

    def on_activate(self, _state) -> TransitionCallbackReturn:
        """Activate the managed publishers and subscribe to the microphone topic."""
        super().on_activate(_state)

        # 50 messages = 4.3 s of audio: with 10, a stall of under a second
        # dropped messages, i.e. words, and broke the front end's filter state.
        self.audio_sub = self.create_subscription(
            AudioBuffer, self.microphone_topic, self.audio_callback, 50,
            callback_group=self._audio_cb_group,
        )
        # Same callback group as the audio: the watchdog never runs during an
        # audio callback, so the two never touch the VAD state at once.
        self.last_audio_time = None
        self.gap_handled = True
        if self.audio_gap_timeout_s > 0:
            self.gap_timer = self.create_timer(
                0.1, self.check_audio_gap, callback_group=self._audio_cb_group)
        if self.voice_monitor is not None:
            self.voice_monitor.activate()
        self.get_logger().info(
            f"SpeechRecognitionNode activated — listening on {self.microphone_topic}"
        )
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, _state) -> TransitionCallbackReturn:
        """Unsubscribe from the microphone topic and deactivate the managed publishers."""
        self.destroy_subscription(self.audio_sub)
        if self.voice_monitor is not None:
            self.voice_monitor.deactivate()
        if self.gap_timer is not None:
            self.destroy_timer(self.gap_timer)
            self.gap_timer = None
        super().on_deactivate(_state)
        self.get_logger().info("SpeechRecognitionNode deactivated")
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, _state) -> TransitionCallbackReturn:
        """Destroy the publishers, service, and action server, and release the loaded models."""
        self.destroy_lifecycle_publisher(self.vad_prob_pub)
        self.destroy_lifecycle_publisher(self.asr_pub)
        if self.voice_monitor is not None:
            self.voice_monitor.cleanup()
            self.voice_monitor = None
        self.destroy_service(self.set_enabled_service)
        if self.asr_action_server is not None:
            self.asr_action_server.destroy()
        self.whisper = None
        self.scribe = None
        del self.silero_model
        self.front_end = None
        self.get_logger().info("SpeechRecognitionNode cleaned up")
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, _state) -> TransitionCallbackReturn:
        """Log that the node is shutting down."""
        self.get_logger().info("SpeechRecognitionNode shutting down")
        return TransitionCallbackReturn.SUCCESS

    def _set_enabled_callback(self, request, response):
        """Enable or disable audio processing (e.g. mute mic during TTS)."""
        if self.listening_enabled == request.data:
            state = "enabled" if request.data else "disabled"
            response.success = True
            response.message = f"Listening already {state}"
            return response

        self.listening_enabled = request.data

        if not request.data and self.segmenter.active:
            # Disabling mid-speech: abandon the partial buffer to avoid stale state.
            self.segmenter.drop()
            self.get_logger().info("Speech buffer cleared due to listening disable")

        state = "enabled" if request.data else "disabled"
        self.get_logger().info(f"Speech listening {state}")
        response.success = True
        response.message = f"Listening {state}"
        return response

    def warmup_whisper(self):
        """Run a dummy transcription to warm up CUDA kernels."""
        self.get_logger().info("Warming up Whisper...")
        dummy_audio = np.zeros(self.sample_rate, dtype=np.float32)  # 1 second of silence
        try:
            segments, _ = self.whisper.transcribe(
                dummy_audio,
                language=self.language,
                task="transcribe",
                beam_size=1,
                vad_filter=False
            )
            # Consume the generator
            _ = list(segments)
            self.get_logger().info("Whisper warmup complete.")
        except Exception as e:
            self.get_logger().warning(f"Whisper warmup failed (non-critical): {e}")

    # =========================================================================
    # Action Server
    # =========================================================================
    def initialize_action_server(self):
        """Initialize ROS2 Action Server for speech recognition."""
        self.asr_action_server = ActionServer(
            self,
            SpeechRecognition,
            '/speech_recognition',
            self.execute_asr_action_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self._action_cb_group,
        )

    def cancel_callback(self, goal_handle):
        """Accept cancellation requests immediately."""
        self.get_logger().info(f"Cancel request received for goal {goal_handle.goal_id}.")
        return CancelResponse.ACCEPT

    def execute_asr_action_callback(self, goal_handle):
        """Handle ASR action goal.

        goal.wait defines how long (seconds) to wait for speech to BEGIN.
        Once speech is detected, recording continues until the speaker stops
        (VAD silence) or max_speech_duration_s from the config is reached.
        """
        # --- Reject concurrent goals ---
        with self.action_server_lock:
            if self.action_started:
                self.get_logger().warning("Rejecting goal: a goal is already being processed.")
                goal_handle.abort()
                return SpeechRecognition.Result()

            self.action_started = True
            self._current_goal_handle = goal_handle
            # Clear the events before raising the drop flag, under the lock,
            # so a speech START the audio thread records after dropping the
            # stale segment cannot be wiped by a later clear().
            self.speech_detected_event.clear()
            self.transcription_submitted_event.clear()
            self.action_goal_complete.clear()
            self._drop_stale_segment = True

        self.get_logger().info(
            f"ASR Action Goal received. Waiting up to "
            f"{goal_handle.request.wait:.1f}s for speech to start."
        )
        self.publish_feedback("waiting")

        def cleanup():
            """Restore the pre-goal listening state when the goal ends."""
            with self.action_server_lock:
                self.action_started = False
                self._current_goal_handle = None
            self.speech_detected_event.clear()
            self.transcription_submitted_event.clear()
            self.action_goal_complete.clear()

        # ---- Phase 1: wait for speech onset ----
        onset_deadline = time.monotonic() + goal_handle.request.wait
        speech_started = False

        while time.monotonic() < onset_deadline:
            if self._stopping():
                # Ctrl+C: return now so this executor thread does not hold
                # up process exit for the rest of the wait window.
                cleanup()
                self._abort_for_shutdown(goal_handle)
                return SpeechRecognition.Result()

            if goal_handle.is_cancel_requested:
                self.get_logger().info("Goal cancelled while waiting for speech.")
                cleanup()
                goal_handle.canceled()
                return SpeechRecognition.Result()

            if self.speech_detected_event.wait(timeout=0.1):
                speech_started = True
                break

        if not speech_started:
            self.get_logger().warning(
                f"No speech detected within {goal_handle.request.wait:.1f}s. Aborting.")
            cleanup()
            goal_handle.abort()
            return SpeechRecognition.Result()

        self._vlog("Speech detected. Waiting for speaker to finish...")

        # ---- Phase 2: wait for the speaker to finish, then the transcript ----
        # The speaker gets the longest segment possible (max_speech_duration_s,
        # the closing silence, an audio gap, plus a second); the transcript
        # then gets transcription_timeout_s from when the segment ended, so
        # a long sentence or a cloud engine's round trip does not count
        # against it.
        transcription_timeout = self.transcription_timeout_s
        transcription_deadline = time.monotonic() + (
            self.max_speech_duration_s + self.min_silence_duration_ms / 1000.0
            + self.audio_gap_timeout_s + 1.0)
        submitted = False
        completed = False

        while time.monotonic() < transcription_deadline:
            if not submitted and self.transcription_submitted_event.is_set():
                submitted = True
                transcription_deadline = time.monotonic() + transcription_timeout

            if self._stopping():
                cleanup()
                self._abort_for_shutdown(goal_handle)
                return SpeechRecognition.Result()

            if goal_handle.is_cancel_requested:
                self.get_logger().info("Goal cancelled during transcription.")
                cleanup()
                goal_handle.canceled()
                return SpeechRecognition.Result()

            if self.action_goal_complete.wait(timeout=0.1):
                completed = True
                break

        # --- Collect result and clean up ---
        result = SpeechRecognition.Result()
        result.transcription = self.transcribed_text
        cleanup()

        if completed:
            self.get_logger().info(
                f"ASR Action Goal completed. Transcript: '{result.transcription}'")
            goal_handle.succeed()
        else:
            if submitted:
                self.get_logger().warning(
                    f"Timed out waiting for transcription after {transcription_timeout:.1f}s.")
            else:
                self.get_logger().warning("Timed out waiting for the speaker to finish.")
            goal_handle.abort()

        return result

    def stop_for_shutdown(self, timeout_s: float = 1.0):
        """End a running /speech_recognition goal before the node goes.

        The goal's executor thread polls `_stopping()` every 0.1 s, aborts the
        goal while the context is still valid and returns; wait up to
        `timeout_s` for that.
        """
        self._shutting_down = True
        lock = getattr(self, "action_server_lock", None)
        if lock is None:   # never configured: no action server, no goal
            return
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with lock:
                if self._current_goal_handle is None:
                    return
            time.sleep(0.02)

    def _stopping(self) -> bool:
        """True once the process is shutting down."""
        return self._shutting_down or not rclpy.ok(context=self.context)

    def _abort_for_shutdown(self, goal_handle):
        """Abort a goal ended by shutdown, if the context still allows it."""
        if not rclpy.ok(context=self.context):
            return
        try:
            goal_handle.abort()
        except Exception:  # noqa: BLE001 - the action server may be gone already
            pass

    def publish_feedback(self, status: str):
        """Publish action feedback. status: 'waiting', 'speech', 'transcribing'."""
        with self.action_server_lock:
            gh = self._current_goal_handle
        if gh is None:
            return
        feedback = SpeechRecognition.Feedback()
        feedback.status = status
        gh.publish_feedback(feedback)

    # =========================================================================
    # Audio Parsing
    # =========================================================================
    def resample_to_16k(self, audio_48k: np.ndarray, freq_in: int) -> np.ndarray:
        """Resample audio to 16kHz for VAD/Whisper."""
        if freq_in == self.sample_rate:
            return audio_48k

        try:
            gcd = math.gcd(freq_in, self.sample_rate)
            up = self.sample_rate // gcd
            down = freq_in // gcd
            return resample_poly(audio_48k, up, down).astype(np.float32)
        except Exception as e:
            self.get_logger().error(f"Resample failed ({freq_in}->{self.sample_rate}): {e}")
            return audio_48k

    # =========================================================================
    # Intensity Gate
    # =========================================================================
    def is_intense_enough(self, signal: np.ndarray) -> bool:
        """Check if signal exceeds RMS intensity threshold."""
        rms = float(np.sqrt(np.mean(signal ** 2)))
        return rms >= self.intensity_threshold

    # =========================================================================
    # Audio Callback
    # =========================================================================
    def should_process_audio(self) -> bool:
        """Return True if audio should be processed right now.

        In action server mode with vad_always_active=True, audio is processed
        (and VAD probabilities published) even when no ASR action goal is
        active.  Transcription is still only attempted when a goal IS active
        (see finalize_speech_segment).  Standalone mode always processes.
        """
        if not self.listening_enabled:
            return False
        if self.action_server_enabled:
            if self.vad_always_active:
                return True
            with self.action_server_lock:
                return self.action_started
        return True

    def audio_callback(self, msg: AudioBuffer):
        """Process one message, then note when it ended for the audio-gap watchdog."""
        try:
            self.process_audio(msg)
        finally:
            # Taken at the end, so a slow callback is not mistaken for a gap.
            self.last_audio_time = time.monotonic()
            self.gap_handled = False

    def process_audio(self, msg: AudioBuffer):
        """
        Process incoming audio:
        1. Front end: four microphones -> one enhanced 16 kHz channel. It runs
           on every message, also while listening is gated off, because its
           filters and hum detection need continuous audio.
        2. The front-left channel at 48kHz (for the intensity gate, and
           resampled to 16 kHz when the front end is off or bypassed)
        3. Update pre-speech ring buffer (always)
        4. Intensity gate (bypassed during active speech collection)
        5. VAD + speech collection
        Voice activity (someone other than Pepper speaking) runs on every
        message too, before the gate: it must hear visitors while Pepper
        talks, when speech recognition is muted.
        """
        arrived = time.monotonic()
        mic = microphones(msg)
        if mic is None:
            return
        enhanced = None
        if self.front_end is not None:
            enhanced = self.front_end.process(*mic)
            self.log_hum_lines()

        if self.voice_monitor is not None:
            self.process_voice_activity(msg, mic, enhanced, arrived)

        if not self.should_process_audio():
            return

        samples, rate, channel_map = mic
        front_left = channel(samples, channel_map, CHANNEL_FRONT_LEFT)

        # Enhanced audio, or the front-left microphone resampled to 16kHz
        resampled_audio = (enhanced if enhanced is not None
                           else self.resample_to_16k(front_left, rate))

        # Intensity gate: only applied when NOT actively collecting speech, to
        # avoid dropping mid-speech frames. Measured on the raw front-left
        # microphone, as before the front end: hum removal lowers the pause
        # level to about the 0.001 threshold, so gating the enhanced audio
        # would start skipping pauses.
        intense = self.segmenter.active or self.is_intense_enough(front_left)
        self.feed_vad(resampled_audio, intense)

    def process_voice_activity(self, msg: AudioBuffer, mic, enhanced, arrived: float):
        """Feed the voice activity monitor this message's microphones (from microphones()).

        With the front end's hum notches, when it ran on the message.
        """
        lines = self.front_end.hum_frequencies() if enhanced is not None else []
        self.voice_monitor.process(mic[0], mic[1], lines, arrived, stamp_seconds(msg.header),
                                   mic[2])

    def feed_vad(self, audio: np.ndarray, intense: bool):
        """Run 16 kHz audio through the VAD in 512-sample chunks (SpeechSegmenter.chunks)."""
        for chunk in self.segmenter.chunks(audio, intense):
            self.process_vad_chunk(chunk)

    def check_audio_gap(self):
        """Close a sentence the audio stream stopped in the middle of.

        A segment ends on silence, so when the stream itself stops (driver
        restart, a dropped link to the robot, the end of a bag) the open
        segment would never be transcribed, and its words would be prepended
        to the next sentence once audio returned. After audio_gap_timeout_s
        without a message, transcribe what was collected, and drop the
        lookback audio and VAD state, which no longer join up with what comes
        next.
        """
        if self.gap_handled or self.last_audio_time is None:
            return
        gap_s = time.monotonic() - self.last_audio_time
        if gap_s < self.audio_gap_timeout_s:
            return
        self.gap_handled = True
        if self.segmenter.active:
            self.get_logger().warning(
                f"No audio for {gap_s:.1f}s in the middle of speech; transcribing "
                "what was heard")
            self.finalize_speech_segment(0.0, reason="audio_gap")
        else:
            self._vlog(f"No audio for {gap_s:.1f}s")
            self.reset_vad_state()
        if getattr(self, "voice_monitor", None) is not None:
            self.voice_monitor.reset()
        self.segmenter.clear_audio()

    def log_hum_lines(self):
        """With verbose_mode, log the notched hum lines whenever they change."""
        if not self.verbose_mode:
            return
        lines = self.front_end.hum_frequencies()
        if lines != self.hum_lines:
            self.hum_lines = lines
            self.get_logger().info("Front end: notching %d hum lines: %s Hz" % (
                len(lines), " ".join("%.0f" % f for f in lines)))

    # =========================================================================
    # VAD State Machine (unified)
    # =========================================================================
    def process_vad_chunk(self, vad_chunk: np.ndarray):
        """
        Process a single 512-sample VAD chunk through the state machine.
        Works for both action server mode and standalone topic mode.
        """
        with self.action_server_lock:
            drop_stale = self._drop_stale_segment
            self._drop_stale_segment = False
        if drop_stale:
            # A new goal started. Audio collected before it (typically the
            # robot finishing its own sentence, or its echo) must not be
            # transcribed as the visitor's speech, so discard the segment and
            # the VAD's recurrent state and start detection afresh.
            if self.segmenter.active:
                self._vlog("VAD: dropping segment that started before the goal")
                self.segmenter.drop()
            self.reset_vad_state()

        speech_prob = self.run_silero_vad(vad_chunk)

        prob_msg = Float32()
        prob_msg.data = float(speech_prob)
        self.vad_prob_pub.publish(prob_msg)

        event = self.segmenter.step(vad_chunk, speech_prob)
        if event == "start":
            self._vlog(f"VAD: speech START (prob={speech_prob:.3f}, "
                       f"pre-buffer={len(self.segmenter.buffer[0])} samples)")
            self.speech_detected_event.set()
            self.publish_feedback("speech")
        elif event is not None:
            self.finalize_speech_segment(speech_prob, reason=event)

    def finalize_speech_segment(self, speech_prob: float, reason: str):
        """
        Finalize a speech segment and submit transcription to the thread pool.
        Non-blocking: the audio callback returns immediately after this call.
        Result delivery differs by mode:
          - Action server mode: transcribe_worker sets action_goal_complete.
          - Standalone mode:    transcribe_worker publishes to /speech_event/text.
        """
        silence_duration_s = (self.segmenter.silence_chunks * SpeechSegmenter.CHUNK
                              / self.sample_rate)
        speech_audio = self.segmenter.end()

        if reason == "silence":
            self._vlog(f"VAD: speech END (prob={speech_prob:.3f}, "
                       f"silence={silence_duration_s:.2f}s)")
        elif reason == "audio_gap":
            self._vlog("VAD: speech END (audio stopped)")
        else:
            self.get_logger().info(
                f"VAD: speech END (max duration {self.max_speech_duration_s}s reached)")

        self.reset_vad_state()

        if speech_audio is None:
            self.get_logger().warning("Empty speech buffer at finalization")
            return

        duration_s = len(speech_audio) / self.sample_rate

        if duration_s < self.min_speech_duration:
            self._vlog(f"Ignoring short segment ({duration_s:.2f}s)")
            return

        # Capture action mode flag before resetting state
        with self.action_server_lock:
            in_action_mode = self.action_started

        # Action server mode with vad_always_active and no active goal: VAD ran
        # for barge-in monitoring only.  Skip transcription — there is nobody
        # waiting for it.  Standalone mode (action_server false) has no goals
        # and always transcribes, to /speech_event/text.
        if self.action_server_enabled and self.vad_always_active and not in_action_mode:
            return

        with self.transcription_lock:
            if self.is_transcribing:
                self.get_logger().warning("Previous transcription still running, skipping...")
                return
            self.is_transcribing = True

        try:
            self.publish_feedback("transcribing")
            self.transcription_executor.submit(
                self.transcribe_worker, speech_audio, duration_s, in_action_mode
            )
            if in_action_mode:
                self.transcription_submitted_event.set()
        except Exception as e:
            self.get_logger().error(f"Failed to submit transcription task: {e}")
            with self.transcription_lock:
                self.is_transcribing = False

    # =========================================================================
    # Transcription (runs in thread pool, never blocks audio callback)
    # =========================================================================
    def transcribe_worker(self, audio: np.ndarray, duration_s: float, in_action_mode: bool):
        """
        Thread-pool worker: transcribes audio then either signals the waiting
        action callback or publishes the result to the ASR topic.
        """
        try:
            text = self.do_transcribe(audio, duration_s)

            if in_action_mode:
                self.transcribed_text = text
                self.action_goal_complete.set()
            else:
                if text:
                    out = String()
                    out.data = text
                    self.asr_pub.publish(out)

        except Exception as e:
            self.get_logger().error(f"Transcription error: {e}")
            if in_action_mode:
                # Unblock the action callback even on failure so it does not
                # hang until timeout, with an empty transcript rather than the
                # previous goal's.
                self.transcribed_text = ""
                self.action_goal_complete.set()
        finally:
            with self.transcription_lock:
                self.is_transcribing = False

    def do_transcribe(self, audio: np.ndarray, duration_s: float) -> str:
        """Transcribe a speech segment (Whisper or ElevenLabs) and return the text."""
        start_time = time.time()
        if getattr(self, "scribe", None) is not None:
            self._vlog(f"Sending {duration_s:.2f}s segment to ElevenLabs...")
            text, language = self.scribe.transcribe(audio)
            self._vlog(f"ASR done (ElevenLabs, language {language or '?'}). "
                       f"elapsed={time.time() - start_time:.3f}s")
        else:
            self._vlog(f"Running Whisper on {duration_s:.2f}s segment...")
            segments, info = self.whisper.transcribe(
                audio,
                language=self.language,
                task="transcribe",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                vad_filter=False,
                condition_on_previous_text=False,
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.0,
                no_speech_threshold=0.6
            )

            text = " ".join([seg.text.strip() for seg in segments]).strip()
            elapsed = time.time() - start_time
            rtf = elapsed / info.duration if info.duration > 0 else 0.0
            self._vlog(f"ASR done. elapsed={elapsed:.3f}s, RTF={rtf:.3f}")
        self.get_logger().info(f"Transcript: '{text}'")

        if self.save_utterances_dir:
            try:
                path = save_utterance(self.save_utterances_dir, audio, text, self.sample_rate)
                self._vlog(f"Saved utterance: {path}")
            except OSError as e:
                self.get_logger().warning(f"Could not save the utterance: {e}")

        return text

    # =========================================================================
    # VAD helpers
    # =========================================================================
    def run_silero_vad(self, audio_chunk: np.ndarray) -> float:
        """Run Silero VAD on 512-sample chunk."""
        try:
            if len(audio_chunk) != 512:
                self.get_logger().warning(f"VAD frame size mismatch: {len(audio_chunk)}")
                return 0.0

            speech_prob = self.silero_model(audio_chunk)
            return speech_prob

        except Exception as e:
            self.get_logger().error(f"Silero VAD error: {e}")
            return 0.0

    def reset_vad_state(self):
        """Reset VAD state."""
        self.silero_model.reset_states()

    def destroy_node(self):
        """Clean shutdown."""
        transcription_executor = getattr(self, "transcription_executor", None)
        if transcription_executor is not None:   # None before configure
            self.get_logger().info("Shutting down transcription executor...")
            transcription_executor.shutdown(wait=True)
        super().destroy_node()
