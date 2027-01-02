#!/home/yoha/tts_virtual_env/bin/python3

"""text_to_speech_application.py

Entry point for the TextToSpeechNode lifecycle node, converting streamed text
into spoken audio with low latency.

Sentences arrive on /text_to_speech/input (typically an LLM response stream)
and are spoken as they come in, so Pepper starts talking before the full
response has finished generating. A background playback thread drains the
queue sequentially, keeping strict order while new sentences arrive.

Synthesis/playback goes through one of several interchangeable backends,
selected via the 'engine' parameter: 'naoqi_ros' (Pepper's on-board
ALTextToSpeech via naoqi_bridge), 'kokoro_local' / 'kokoro_pepper' (Kokoro-82M
played on the laptop or on Pepper's speakers), and 'elevenlabs_local' /
'elevenlabs_pepper' (ElevenLabs streaming TTS). A /text_to_speech action
server lets other nodes request ad-hoc playback and wait for completion.

Subscribers:
    /text_to_speech/input (std_msgs/String)
        Sentences to speak, enqueued and played in order as they arrive.

Publishers:
    /text_to_speech/speaking (std_msgs/Bool)
        True while Pepper is actively speaking, false otherwise.
    /joint_angles (naoqi_bridge_msgs/JointAnglesWithSpeed)
        The arms' home pose once speech ends (co-speech gestures).
    /text_to_speech/reference_audio (naoqi_bridge_msgs/AudioBuffer)
        Every chunk streamed to Pepper's speakers (send_audio_buffer), as
        sent, one channel at 48 kHz, once the robot has taken it.
        speech_event cancels Pepper's own voice from its microphones with it,
        so it can hear a visitor while Pepper talks. kokoro_pepper and
        elevenlabs_pepper with playback_method "stream" only.

Services:
    /text_to_speech/set_gestures_enabled (std_srvs/SetBool)
        Server: switch co-speech gestures on or off.
    /speech_event/set_enabled (std_srvs/SetBool)
        Client muting speech recognition while Pepper speaks, for every
        engine, and unmuting it once Pepper has finished (see speaker_lag_s
        and echo_tail_s), so it never transcribes Pepper's own voice.
    /naoqi_driver/load_audio_file (naoqi_bridge_msgs/srv/LoadAudioFile)
        Client used to upload synthesised WAV audio to the robot (Pepper backends).
    /naoqi_driver/unload_audio_file (naoqi_bridge_msgs/srv/UnloadAudioFile)
        Client used to free an audio file on the robot after playback.
    /naoqi_driver/send_audio_buffer (naoqi_bridge_msgs/srv/SendAudioBuffer)
        Client used to stream raw PCM audio buffers to the robot (stream playback method).

Actions:
    <naoqi_speech_action> (naoqi_bridge_msgs/action/SpeechWithFeedback)
        Client speaking with Pepper's own voice (naoqi_ros engine only); its
        result arrives when Pepper has finished speaking.
    /naoqi_driver/run_animation (naoqi_bridge_msgs/action/RunBehavior)
        Client playing co-speech gestures from Pepper's animation library.
    /gesture_execution, /animate_behavior (status topics)
        Watched: while either has an active goal, co-speech gestures stop
        and wait (deliberate gestures take priority). /gesture_execution
        is also a client: the nod and head_shake for "yes" and "no", and a
        bow when a sentence mentions one (our own goals: not waited for).
    /naoqi_driver/play_audio (naoqi_bridge_msgs/action/PlayAudio)
        Client used to play an uploaded audio file on Pepper's speakers.
    /text_to_speech (dec_interfaces/action/TTS)
        Server that accepts text, queues it for speech, and succeeds once
        Pepper has finished speaking it and speech recognition is unmuted:
        a behaviour tree can start listening as soon as it returns.

Parameters (declared as ROS2 parameters below; overridable via
text_to_speech_configuration.yaml at launch or `ros2 param set` at runtime):
    engine (str, default: "naoqi_ros")
    naoqi_speech_action (str, default: "/naoqi_driver/speech_with_feedback")
    chars_per_second (float, default: 12.0)
    speech_padding_s (float, default: 0.5)
    voice (str, default: "af_bella")
    sample_rate (int, default: 24000)
    output_device (int, default: -1)
    playback_method (str, default: "stream")
    stream_volume (float, default: 2.0)
    kokoro_gain_db / elevenlabs_gain_db (float, defaults: 0.0 / -8.0): each
        synthesising engine's level change, so that the voices sound equally
        loud (ElevenLabs comes some 8 dB louder than Kokoro); loud peaks are
        soft-limited instead of clipped.
    naoqi_volume (float, default: 100): Pepper's own voice, in percent of
        ALTextToSpeech's volume, to match the other two
        (`ros2 run text_to_speech calibrate_voice_levels` measures all three
        on the robot).
    loudness (float, default: -1): Pepper's loudness, in percent of the
        configured volume (the vol tag for Pepper's voice, a gain on streamed and
        local audio); -1 = the culture knowledge base's expression_loudness
        (100 without it). Can be set while running: the voice ramps to it.
    loudness_ramp_s (float, default: 0.5): how long that ramp takes
    tablet_subtitles (bool, default: true): each sentence as a subtitle on
        Pepper's tablet page (tablet_display), as it is heard
    tablet_display_topic (str, default: "/naoqi_driver/tablet/display")
    culture_knowledge_base (str, default: ""): "" = behavior_controller's
        data/cultureKnowledgeBase.yaml
    elevenlabs_api_key (str, default: "")
    elevenlabs_voice_id (str, default: "hpp4J3VqNfWAUOO0d1Us")
    elevenlabs_model (str, default: "eleven_turbo_v2_5")
    elevenlabs_stability (float, default: 0.83)
    elevenlabs_similarity_boost (float, default: 0.75)
    elevenlabs_style (float, default: 0.3)
    elevenlabs_speed (float, default: 1.05)
    elevenlabs_stability_child, elevenlabs_style_child, elevenlabs_speed_child
        (float, defaults: 0.6, 0.35, 1.0): the settings for a goal whose
        age_group is "child" (a little livelier)
    elevenlabs_stability_older, elevenlabs_style_older, elevenlabs_speed_older
        (float, defaults: 0.9, 0.1, 0.85): for "older" (calmer, slower)
    kokoro_speed (float, default: 1.0): Kokoro's speaking rate
    kokoro_speed_child, kokoro_speed_older (float, defaults: 0.95, 0.85): the
        rate for a goal whose age_group is "child" or "older"
    co_speech_gestures_enabled (bool, default: true)
    gesture_config (str, default: "data/co_speech_gestures.yaml")
    gesture_plans (str, default: "data/gesture_plans.yaml")
    gesture_inventory (str, default: "data/gesture_inventory.yaml")
        Meaningful gestures planned offline per sentence (plan_co_speech_gestures)
        and the intents they name; hybrid mode uses a sentence's plan before the
        keyword groups. "" = keywords only.
    gesture_yield_to_actions (str, default: "/gesture_execution,/animate_behavior")
    gesture_run_animation_action (str, default: "/naoqi_driver/run_animation")
    gesture_joint_angles_topic (str, default: "/joint_angles")
    gesture_cmd_vel_topic (str, default: "/cmd_vel")
    gesture_home_speed (float, default: 0.15)
    gesture_head_action (str, default: "/gesture_execution")
    gesture_nod_angle_deg (int, default: 23)
    gesture_nod_duration_ms (int, default: 2600)
    gesture_shake_angle_deg (int, default: 20)
    gesture_shake_duration_ms (int, default: 2200)
        The nod ("yes") and head shake ("no") asked of gesture_execution.
    gesture_bow_angle_deg (int, default: 10)
    gesture_bow_duration_ms (int, default: 2000)
        The bow asked of gesture_execution when a sentence mentions one.
    gesture_mode (str, default: "keywords")
        "keywords": animations of Pepper's library picked by the sentence's
        words (gesture_config). "generated": the arms follow a motion made for
        each sentence's audio by the gesture_generator service (a pretrained
        co-speech gesture model); Kokoro voices only, other voices and a
        sentence whose motion is late get keyword gestures. "hybrid": the
        generated motion, paused for the sentence's keyword gesture at the
        time its word is heard. Read per sentence.
    gesture_keyword_lead_s (float, default: 1.2)
        Hybrid: a library animation starts this long before its word (the
        Me and You ones reach the hand at the chest, the arm towards the
        listener, 1.1-1.7 s after they start).
    gesture_resume_s (float, default: 1.5)
        Hybrid: after a keyword gesture the arms catch up with the generated
        motion at gesture_home_speed for this long, then follow it at
        gesture_generated_speed.
    gesture_generator_service (str, default: "/gesture_generator/generate")
    gesture_generated_speed (float, default: 0.6)
        Fraction of the joints' top speed the arms follow a generated motion with.
    gesture_generator_timeout_s (float, default: 1.5)
        How long a sentence waits for its generated motion.
    gesture_start_delay_s (float, default: 0.4)
        Audio streamed to Pepper (send_audio_buffer) is heard ~0.6 s after it
        is sent; gestures start this much after the audio is sent. Less than
        the full lag, as a gesture leads its word a little. 0 = no delay.
    speaker_lag_s (float, default: 0.6)
        The same lag at the end: after the last streamed audio has been
        sent and its play time has passed, Pepper is still playing for this
        long. Speech recognition stays muted (and the action waits) until
        then. Stream playback only.
    echo_tail_s (float, default: 0.3)
        Speech recognition stays muted this much longer once the sound has
        ended, for the room's echo. Every engine.
    reference_audio_topic (str, default: "/text_to_speech/reference_audio")
        Where the streamed audio is published for speech_event; "" = not
        published.

Lifecycle:
    configure  -> read parameters, initialize the selected TTS backend, and
                  create the publishers, service clients, and action server
    activate   -> activate the publishers, subscribe to /text_to_speech/input,
                  and start the background playback thread
    deactivate -> stop the playback thread, drain the queue, and destroy the
                  input subscription
    cleanup    -> destroy the publishers, service clients, and action server,
                  and release the audio player
    shutdown   -> log that the node is shutting down

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: April 2025
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

from array import array
import os
import queue
import signal
import threading
import time

import numpy as np
import rclpy
import rclpy.logging
from rclpy.action import ActionServer, ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.lifecycle import LifecycleNode, TransitionCallbackReturn
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.signals import SignalHandlerOptions

from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool

from dec_interfaces.action import TTS
from naoqi_bridge_msgs.action import PlayAudio, SpeechWithFeedback
from naoqi_bridge_msgs.msg import AudioBuffer
from naoqi_bridge_msgs.srv import LoadAudioFile, UnloadAudioFile, SendAudioBuffer

from ament_index_python.packages import get_package_share_directory

from .text_to_speech_gesture import RosGestureIo, load_gesture_config, load_gesture_plans
from .text_to_speech_implementation import (
    AudioPlayer,
    audio_to_wav_bytes,
    collect_and_resample,
    culture_loudness,
    estimate_duration,
    iter_robot_chunks,
    LoudnessRamp,
    naoqi_volume_tag,
    gain_from_db,
    soft_limit,
    prepare_stream_audio,
    resample_chunks,
    ROBOT_RATE,
    SentenceTimeline,
    split_into_sentences,
    StreamPacer,
    strip_naoqi_tags,
    subtitle_message,
    synthesize_kokoro,
    stream_elevenlabs,
    stream_elevenlabs_timed,
    volume_scale,
    age_setting,
    skips_language,
)

SOFTWARE_VERSION = "v1.0"

# (setting, child, older): the voice settings that follow a goal's age_group.
AGE_VOICE_DEFAULTS = (
    ("kokoro_speed", 0.95, 0.85),
    ("elevenlabs_stability", 0.6, 0.9),
    ("elevenlabs_style", 0.35, 0.1),
    ("elevenlabs_speed", 1.0, 0.85),
)


# ---------------------------------------------------------------------------
# ROS2 Node
# ---------------------------------------------------------------------------

class TextToSpeechNode(LifecycleNode):
    """Lifecycle node that converts text to speech and plays it on Pepper's speakers."""

    def _vlog(self, msg: str) -> None:
        """Log at INFO only with verbose_mode on (per-event detail)."""
        if getattr(self, 'verbose_mode', False):
            self.get_logger().info(msg)

    def __init__(self):
        """Declare parameters only; backend setup is deferred to on_configure().

        Declaring them here (rather than reading a pre-loaded config dict)
        means they survive repeated configure/cleanup cycles and can be
        overridden with `ros2 param set`.
        """
        super().__init__("text_to_speech")
        self.node_name = self.get_name()
        self._playback_thread = None
        self._no_goal = threading.Event()   # set while no TTS goal is waiting
        self._no_goal.set()
        # Pepper's loudness (the loudness parameter), ramped when it changes
        self.loudness = LoudnessRamp()
        # Also called for each declaration below (with its launch value):
        # only a set after them, while running, changes the loudness.
        self._parameters_declared = False
        self.add_on_set_parameters_callback(self.on_set_parameters)

        # Parameters — declared once here so they survive repeated
        # configure/cleanup cycles; on_configure re-reads current values on
        # every configure, so `ros2 param set` + reconfigure picks up changes.
        self.declare_parameter("engine", "naoqi_ros")
        self.declare_parameter("verbose_mode", False)
        self.declare_parameter("naoqi_speech_action", "/naoqi_driver/speech_with_feedback")
        self.declare_parameter("chars_per_second", 12.0)
        self.declare_parameter("speech_padding_s", 0.5)
        self.declare_parameter("voice", "af_bella")
        self.declare_parameter("sample_rate", 24000)
        self.declare_parameter("output_device", -1)
        self.declare_parameter("playback_method", "stream")
        self.declare_parameter("stream_volume", 2.0)
        # The three voices at one level (calibrate_voice_levels measures
        # them through Pepper's microphones): a gain per synthesising engine,
        # and Pepper's own voice in percent of ALTextToSpeech's volume.
        self.declare_parameter("kokoro_gain_db", 0.0)
        self.declare_parameter("elevenlabs_gain_db", -8.0)
        self.declare_parameter("naoqi_volume", 100.0)
        # Set as 60 or 60.0 with `ros2 param set`: either type is taken.
        self.declare_parameter(
            "loudness", -1.0, ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("loudness_ramp_s", 0.5)
        self.declare_parameter("culture_knowledge_base", "")
        self.declare_parameter("tablet_subtitles", True)
        self.declare_parameter("tablet_display_topic", "/naoqi_driver/tablet/display")
        self.declare_parameter("elevenlabs_api_key", "")
        self.declare_parameter("elevenlabs_voice_id", "hpp4J3VqNfWAUOO0d1Us")
        self.declare_parameter("elevenlabs_model", "eleven_turbo_v2_5")
        self.declare_parameter("elevenlabs_stability", 0.83)
        self.declare_parameter("elevenlabs_similarity_boost", 0.75)
        self.declare_parameter("elevenlabs_style", 0.3)
        self.declare_parameter("elevenlabs_speed", 1.05)
        self.declare_parameter("kokoro_speed", 1.0)
        # Voice settings per age group (a goal's age_group); "" / "adult" use
        # the ones above.
        for name, child, older in AGE_VOICE_DEFAULTS:
            self.declare_parameter(f"{name}_child", child)
            self.declare_parameter(f"{name}_older", older)
        # Co-speech gestures (text_to_speech_gesture.py)
        self.declare_parameter("co_speech_gestures_enabled", True)
        self.declare_parameter("gesture_config", "data/co_speech_gestures.yaml")
        self.declare_parameter("gesture_plans", "data/gesture_plans.yaml")
        self.declare_parameter("gesture_inventory", "data/gesture_inventory.yaml")
        self.declare_parameter("gesture_yield_to_actions", "/gesture_execution,/animate_behavior")
        self.declare_parameter("gesture_run_animation_action", "/naoqi_driver/run_animation")
        self.declare_parameter("gesture_joint_angles_topic", "/joint_angles")
        self.declare_parameter("gesture_cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("gesture_home_speed", 0.15)
        self.declare_parameter("gesture_head_action", "/gesture_execution")
        self.declare_parameter("gesture_nod_angle_deg", 23)
        self.declare_parameter("gesture_nod_duration_ms", 2600)
        self.declare_parameter("gesture_shake_angle_deg", 20)
        self.declare_parameter("gesture_shake_duration_ms", 2200)
        self.declare_parameter("gesture_bow_angle_deg", 10)
        self.declare_parameter("gesture_bow_duration_ms", 2000)
        self.declare_parameter("gesture_start_delay_s", 0.4)
        self.declare_parameter("gesture_mode", "keywords")
        self.declare_parameter("gesture_generator_service", "/gesture_generator/generate")
        self.declare_parameter("gesture_generated_speed", 0.6)
        self.declare_parameter("gesture_generator_timeout_s", 1.5)
        self.declare_parameter("gesture_keyword_lead_s", 1.2)
        self.declare_parameter("gesture_resume_s", 1.5)
        # When Pepper has really finished speaking (mic unmute, action result)
        self.declare_parameter("speaker_lag_s", 0.6)
        self.declare_parameter("echo_tail_s", 0.3)
        self.declare_parameter("reference_audio_topic", "/text_to_speech/reference_audio")
        self._parameters_declared = True

    # ── Loudness ────────────────────────────────────────────────────────────────

    def loudness_for(self, value) -> float:
        """The loudness parameter's value in percent: below 0, the culture KB's."""
        value = float(value)
        if value >= 0.0:
            return min(100.0, value)
        path = self.get_parameter("culture_knowledge_base").value
        if not path:
            try:
                path = os.path.join(get_package_share_directory("behavior_controller"),
                                    "data", "cultureKnowledgeBase.yaml")
            except Exception:
                path = ""
        loudness = culture_loudness(path) if path else None
        if loudness is None:
            self.get_logger().warning(
                f"{self.node_name}: no expression_loudness in the culture knowledge base "
                f"('{path}'): full configured volume")
            return 100.0
        return loudness

    def on_set_parameters(self, params) -> SetParametersResult:
        """`ros2 param set` of loudness while running: ramp to it."""
        if not self._parameters_declared:
            return SetParametersResult(successful=True)   # on_configure reads them
        for param in params:
            if param.name != "loudness":
                continue
            if not isinstance(param.value, (int, float)) or isinstance(param.value, bool):
                return SetParametersResult(
                    successful=False, reason="loudness is a number: 0-100, or -1")
            target = self.loudness_for(param.value)
            self.loudness.set(target)
            self.get_logger().info(f"{self.node_name}: loudness → {target:.0f}%")
        return SetParametersResult(successful=True)

    def gain(self) -> float:
        """The sentence's volume factor (its goal's) times the loudness now."""
        return self._volume_scale * self.loudness.scale()

    def engine_gain(self) -> float:
        """This engine's level match (kokoro_gain_db, elevenlabs_gain_db) as a factor."""
        if self.engine.startswith("kokoro"):
            return gain_from_db(self.kokoro_gain_db)
        if self.engine.startswith("elevenlabs"):
            return gain_from_db(self.elevenlabs_gain_db)
        return 1.0

    # ── Lifecycle callbacks ─────────────────────────────────────────────────────

    def on_configure(self, _state) -> TransitionCallbackReturn:
        """Initialize the TTS backend and create publishers, service clients, and action server."""
        self.engine = self.get_parameter("engine").value
        self.verbose_mode = bool(self.get_parameter("verbose_mode").value)
        self.naoqi_speech_action = self.get_parameter("naoqi_speech_action").value
        self.chars_per_second = float(self.get_parameter("chars_per_second").value)
        self.speech_padding_s = float(self.get_parameter("speech_padding_s").value)
        self.voice = self.get_parameter("voice").value
        self.sample_rate = int(self.get_parameter("sample_rate").value)
        self.output_device = int(self.get_parameter("output_device").value)
        self.playback_method = self.get_parameter("playback_method").value
        self.stream_volume = float(self.get_parameter("stream_volume").value)
        self.kokoro_gain_db = float(self.get_parameter("kokoro_gain_db").value)
        self.elevenlabs_gain_db = float(self.get_parameter("elevenlabs_gain_db").value)
        self.naoqi_volume = max(0.0, min(100.0, float(self.get_parameter("naoqi_volume").value)))
        self.loudness.ramp_s = max(0.0, float(self.get_parameter("loudness_ramp_s").value))
        self.loudness.jump(self.loudness_for(self.get_parameter("loudness").value))
        self.get_logger().info(
            f"{self.node_name}: loudness {self.loudness.target:.0f}% of the configured volume")
        self.gesture_start_delay_s = max(
            0.0, float(self.get_parameter("gesture_start_delay_s").value))
        self.speaker_lag_s = max(0.0, float(self.get_parameter("speaker_lag_s").value))
        self.echo_tail_s = max(0.0, float(self.get_parameter("echo_tail_s").value))
        self.elevenlabs_api_key = self.get_parameter("elevenlabs_api_key").value
        self.elevenlabs_voice_id = self.get_parameter("elevenlabs_voice_id").value
        self.elevenlabs_model = self.get_parameter("elevenlabs_model").value
        self.elevenlabs_stability = float(self.get_parameter("elevenlabs_stability").value)
        self.elevenlabs_similarity_boost = float(
            self.get_parameter("elevenlabs_similarity_boost").value)
        self.elevenlabs_style = float(self.get_parameter("elevenlabs_style").value)
        self.elevenlabs_speed = float(self.get_parameter("elevenlabs_speed").value)
        self.kokoro_speed = float(self.get_parameter("kokoro_speed").value)
        self._by_age = {
            name: {age: float(self.get_parameter(f"{name}_{age}").value)
                   for age in ("child", "older")}
            for name, _, _ in AGE_VOICE_DEFAULTS}

        # Allow overriding the ElevenLabs key via environment variable, so it
        # never has to be committed to the params YAML.
        env_key = os.environ.get("ELEVENLABS_API_KEY", "")
        if env_key:
            self.elevenlabs_api_key = env_key

        self.get_logger().info(
            f"{self.node_name}: configuring — engine={self.engine}"
        )

        # Internal state
        self.sentence_queue: queue.Queue = queue.Queue()
        self.is_speaking = False
        self.stop_requested = False
        self.state_lock = threading.Lock()
        self.shutdown = False
        self.audio_player = None
        self.play_goal_handle = None
        self.play_done_event = threading.Event()

        # Per-backend initialisation
        if self.engine in ("kokoro_local", "kokoro_pepper"):
            self.warmup_kokoro()

        if self.engine in ("kokoro_local", "elevenlabs_local"):
            self.audio_player = AudioPlayer(
                sample_rate=self.sample_rate,
                output_device=self.output_device,
            )

        # Managed publishers
        self.speaking_pub = self.create_lifecycle_publisher(Bool, "/text_to_speech/speaking", 10)
        self.subtitle_pub = None
        if bool(self.get_parameter("tablet_subtitles").value):
            self.subtitle_pub = self.create_lifecycle_publisher(
                String, self.get_parameter("tablet_display_topic").value, 10)

        if self.engine == "naoqi_ros":
            self._speech_client = ActionClient(
                self, SpeechWithFeedback, self.naoqi_speech_action)
            self.get_logger().info(
                f"{self.node_name}: naoqi_ros backend — speaking through "
                f"'{self.naoqi_speech_action}'"
            )

        # Service clients
        self.mic_client = self.create_client(SetBool, "/speech_event/set_enabled")

        # Co-speech gestures
        self.gestures = None
        self._current_sentence = None
        # Volume factor of the sentence being played (its goal's volume_scale).
        self._volume_scale = 1.0
        # Age group of the sentence being played (its goal's age_group).
        self._age_group = ""
        self._gesture_cb_group = MutuallyExclusiveCallbackGroup()
        if not self.configure_gestures():
            return TransitionCallbackReturn.FAILURE
        self.set_gestures_service = self.create_service(
            SetBool, "/text_to_speech/set_gestures_enabled", self._set_gestures_callback,
            callback_group=self._gesture_cb_group)

        self.reference_pub = None
        reference_topic = str(self.get_parameter("reference_audio_topic").value).strip()
        if self.engine in ("kokoro_pepper", "elevenlabs_pepper") and reference_topic:
            # Every chunk, in order: a lost one would misplace the rest of the
            # sentence for speech_event's echo canceller.
            self.reference_pub = self.create_lifecycle_publisher(
                AudioBuffer, reference_topic, 50)
        if self.engine in ("kokoro_pepper", "elevenlabs_pepper"):
            self.load_client = self.create_client(LoadAudioFile, "/naoqi_driver/load_audio_file")
            self.unload_client = self.create_client(
                UnloadAudioFile, "/naoqi_driver/unload_audio_file")
            self._play_client = ActionClient(self, PlayAudio, "/naoqi_driver/play_audio")
            self._send_buffer_client = self.create_client(
                SendAudioBuffer, "/naoqi_driver/send_audio_buffer")

        # Action server — callback groups for concurrent operation
        self._stream_cb_group = MutuallyExclusiveCallbackGroup()
        self._action_cb_group = MutuallyExclusiveCallbackGroup()

        self._tts_action = ActionServer(
            self, TTS, "/text_to_speech", self.execute_tts_action,
            callback_group=self._action_cb_group,
        )

        self.get_logger().info(f"{self.node_name}: configured")
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, _state) -> TransitionCallbackReturn:
        """Activate publishers, subscribe to the input topic, and start the playback thread."""
        super().on_activate(_state)

        self._sub_tts_input = self.create_subscription(
            String, "/text_to_speech/input", self.stream_sentence_callback, 10,
            callback_group=self._stream_cb_group,
        )

        self.shutdown = False
        self._playback_thread = threading.Thread(
            target=self.playback_loop, name="tts_playback", daemon=True
        )
        self._playback_thread.start()

        self.get_logger().info(f"{self.node_name}: activated — ready to speak")
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, _state) -> TransitionCallbackReturn:
        """Stop the playback thread, drain the queue, and destroy subscriptions."""
        self.cleanup()   # stops thread, drains queue

        self.destroy_subscription(self._sub_tts_input)

        super().on_deactivate(_state)
        self.get_logger().info(f"{self.node_name}: deactivated")
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, _state) -> TransitionCallbackReturn:
        """Destroy publishers, service clients, the action server, and release the audio player."""
        self.destroy_lifecycle_publisher(self.speaking_pub)
        if self.reference_pub is not None:
            self.destroy_lifecycle_publisher(self.reference_pub)
            self.reference_pub = None
        if self.subtitle_pub is not None:
            self.destroy_lifecycle_publisher(self.subtitle_pub)
            self.subtitle_pub = None
        if self.engine == "naoqi_ros" and hasattr(self, "_speech_client"):
            self._speech_client.destroy()

        self._tts_action.destroy()
        self.destroy_client(self.mic_client)
        self.destroy_service(self.set_gestures_service)
        if self.gestures is not None:
            self.gestures.destroy()
            self.gestures = None

        if self.engine in ("kokoro_pepper", "elevenlabs_pepper"):
            self.destroy_client(self.load_client)
            self.destroy_client(self.unload_client)
            self.destroy_client(self._send_buffer_client)
            self._play_client.destroy()

        if self.audio_player is not None:
            self.audio_player = None

        self.get_logger().info(f"{self.node_name}: cleaned up")
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, _state) -> TransitionCallbackReturn:
        """Log the shutdown transition before the node is destroyed."""
        self.get_logger().info(f"{self.node_name}: shutting down")
        return TransitionCallbackReturn.SUCCESS

    # ── Co-speech gestures ──────────────────────────────────────────────────────

    def configure_gestures(self) -> bool:
        """Load the gesture vocabulary and connect the gesturer; False on a bad config."""
        p = self.get_parameter
        enabled = bool(p("co_speech_gestures_enabled").value)
        path = p("gesture_config").value
        if not os.path.isabs(path):
            path = os.path.join(get_package_share_directory("text_to_speech"), path)
        try:
            config = load_gesture_config(path)
        except (OSError, ValueError, KeyError, TypeError) as e:
            self.get_logger().error(f"{self.node_name}: gesture_config {path}: {e}")
            return False
        plans_path = p("gesture_plans").value
        if plans_path:
            share = get_package_share_directory("text_to_speech")
            inventory = p("gesture_inventory").value

            def resolve(x: str) -> str:
                return x if os.path.isabs(x) else os.path.join(share, x)

            try:
                config["plans"] = load_gesture_plans(resolve(plans_path), resolve(inventory),
                                                     config["prefix"])
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
                # Not fatal: without plans hybrid mode uses the keyword groups
                self.get_logger().warning(
                    f"{self.node_name}: gesture_plans {plans_path}: {e}; keyword gestures only")
            else:
                self.get_logger().info(
                    f"{self.node_name}: {len(config['plans'])} planned sentences")
        actions = [a.strip() for a in str(p("gesture_yield_to_actions").value).split(",")
                   if a.strip()]
        self.gestures = RosGestureIo(
            self, config,
            run_animation_action=p("gesture_run_animation_action").value,
            joint_angles_topic=p("gesture_joint_angles_topic").value,
            cmd_vel_topic=p("gesture_cmd_vel_topic").value,
            yield_to_actions=actions,
            home_speed=float(p("gesture_home_speed").value),
            head_gesture_action=p("gesture_head_action").value,
            head_gestures={
                kind: (p(f"gesture_{name}_angle_deg").value,
                       p(f"gesture_{name}_duration_ms").value)
                for kind, name in (("nod", "nod"), ("head_shake", "shake"), ("bow", "bow"))},
            callback_group=self._gesture_cb_group,
            logger=self._vlog,
            mode=lambda: str(self.get_parameter("gesture_mode").value),
            generator_service=p("gesture_generator_service").value,
            generated_speed=float(p("gesture_generated_speed").value),
            generator_timeout_s=float(p("gesture_generator_timeout_s").value),
            keyword_lead_s=float(p("gesture_keyword_lead_s").value),
            resume_s=float(p("gesture_resume_s").value))
        self.gestures.gesturer.set_enabled(enabled)
        self.get_logger().info(
            f"{self.node_name}: co-speech gestures {'on' if enabled else 'off'} "
            f"({len(config['body_talk'])} body-talk, {len(config['keyword_groups'])} keyword "
            f"groups); yielding to {', '.join(actions) or 'nothing'}")
        return True

    def _set_gestures_callback(self, request, response):
        """Switch co-speech gestures on or off (/text_to_speech/set_gestures_enabled)."""
        self.gestures.gesturer.set_enabled(request.data)
        response.success = True
        response.message = f"co-speech gestures {'on' if request.data else 'off'}"
        self.get_logger().info(f"{self.node_name}: {response.message}")
        return response

    def playback_started(self):
        """Audio of the current sentence starts now: start gesturing to it."""
        sentence, self._current_sentence = self._current_sentence, None
        if sentence is not None:
            self.show_subtitle(sentence)
        if sentence is not None and self.gestures is not None:
            self.gestures.sentence_started(sentence, self.heard_after_s())

    def heard_after_s(self) -> float:
        """How long after playback starts the audio is heard: streamed to Pepper, later."""
        if self.engine.endswith("_pepper") and self.playback_method == "stream":
            return self.gesture_start_delay_s
        return 0.0

    def prepare_gestures(self, audio, words=None):
        """The sentence's audio is known before it plays: its generated gesture, if asked for.

        words: Kokoro's word timestamps, to place the hybrid mode's keyword gesture.
        """
        if self.gestures is not None:
            self.gestures.prepare(audio, self.sample_rate, words)

    def show_subtitle(self, sentence: str):
        """The sentence heard now as the tablet's subtitle ("" clears it)."""
        pub = getattr(self, "subtitle_pub", None)
        if pub is None or getattr(self, "shutdown", False):
            return
        try:
            pub.publish(String(data=subtitle_message(sentence)))
        except Exception:
            pass

    # ── Kokoro warm-up ──────────────────────────────────────────────────────────

    def warmup_kokoro(self):
        """Synthesise a short dummy phrase to pre-load the Kokoro model."""
        self.get_logger().info(f"{self.node_name}: warming up Kokoro model…")
        try:
            synthesize_kokoro("Hello.", self.voice, self.sample_rate)
            self.get_logger().info(f"{self.node_name}: Kokoro warm-up complete.")
        except Exception as e:
            self.get_logger().warn(
                f"{self.node_name}: Kokoro warm-up failed (non-critical): {e}"
            )

    # ── Stream sentence callback ─────────────────────────────────────────────────

    def stream_sentence_callback(self, msg: String):
        """Enqueue one sentence for playback.

        Sentences arrive from whatever publishes /text_to_speech/input --
        typically an LLM response stream fed sentence by sentence. No node
        in this repository publishes it today: behavior_controller drives
        playback through the /text_to_speech action instead.

        Args:
            msg (std_msgs/String): Sentence to speak.
        """
        sentence = msg.data.strip()
        if sentence:
            self.sentence_queue.put(sentence)

    # ── TTS action server ───────────────────────────────────────────────────────

    def execute_tts_action(self, goal_handle):
        """Speak the text in the TTS action goal and return when done."""
        self._no_goal.clear()
        try:
            return self.speak_goal(goal_handle)
        finally:
            self._no_goal.set()

    def speak_goal(self, goal_handle):
        """Queue the goal's text and wait until it is spoken, or the node stops."""
        text = (goal_handle.request.text or "").strip()
        result = TTS.Result()

        if not text:
            result.success = False
            result.message = "Empty text"
            goal_handle.abort()
            return result

        if skips_language(self.engine, goal_handle.request.language):
            self.get_logger().info(
                f"{self.node_name}: {self.engine} has no Kinyarwanda: not saying '{text}'")
            result.success = True
            result.message = f"Skipped: {self.engine} has no Kinyarwanda"
            goal_handle.succeed()
            return result

        feedback_msg = TTS.Feedback()
        feedback_msg.status = "queuing"
        goal_handle.publish_feedback(feedback_msg)

        done_event = threading.Event()

        def sentinel():
            """Signal the action callback once this sentence has been spoken."""
            done_event.set()

        # The whole text in one piece, for every engine: replies are short
        # (one sentence, about 10 words), and splitting only added a pause
        # per sentence (a new ElevenLabs request, or a guessed naoqi_ros
        # duration). Measured: ElevenLabs' first audio takes ~1 s whatever
        # the length; Kokoro makes 32 s of speech in 0.3 s on the GPU, 7 s on
        # CPU only (long texts can be prepared early by the behaviour tree).
        # A goal's sentence travels with its volume factor and age group; the
        # stream topic's sentences are plain strings, at the configured volume
        # and voice.
        self.sentence_queue.put((
            text, volume_scale(goal_handle.request.volume_scale),
            goal_handle.request.age_group))
        self.sentence_queue.put(sentinel)

        feedback_msg.status = "speaking"
        goal_handle.publish_feedback(feedback_msg)

        # A fixed 60 s ended the goal while a long text (an exhibit
        # description runs over a minute) was still being spoken, and the
        # behaviour tree moved on. Allow twice the estimated speaking time.
        expected_s = estimate_duration(text, self.chars_per_second, self.speech_padding_s)
        limit = time.monotonic() + max(60.0, 2.0 * expected_s + 10.0)
        while not done_event.wait(timeout=0.05):
            if self.shutdown:
                result.success = False
                result.message = "Stopped: text_to_speech is shutting down"
                goal_handle.abort()
                return result
            if time.monotonic() > limit:
                self.get_logger().warning(
                    f"{self.node_name}: speech took over twice its expected {expected_s:.0f} s")
                break

        result.success = True
        result.message = "OK"
        goal_handle.succeed()
        return result

    def voice_setting(self, name: str) -> float:
        """The voice setting *name* (e.g. kokoro_speed) for the sentence's age group."""
        return age_setting(self._age_group, getattr(self, name), self._by_age[name])

    # ── Background playback loop ─────────────────────────────────────────────────

    def playback_loop(self):
        """
        Drain the sentence queue sequentially.

        Queue items are either:
          str       — sentence to speak at the configured volume
          tuple     — (sentence, volume factor, age group), from a /text_to_speech goal
          callable  — sentinel signalling that a /text_to_speech action goal is done
        """
        while not self.shutdown:
            try:
                item = self.sentence_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is None:  # shutdown sentinel
                break

            if callable(item):
                try:
                    item()
                except Exception:
                    pass
                self.finish_speech_if_idle()
                continue

            sentence, self._volume_scale, self._age_group = (
                item if isinstance(item, tuple) else (item, 1.0, ""))
            try:
                self.speak_sentence(sentence)
            finally:
                self._volume_scale, self._age_group = 1.0, ""
            self.finish_speech_if_idle()

    def speech_pending(self) -> bool:
        """True if a sentence (not just an action's done-marker) is still queued."""
        with self.sentence_queue.mutex:
            return any(isinstance(item, (str, tuple)) for item in self.sentence_queue.queue)

    def finish_speech_if_idle(self):
        """Mark speech over once no sentence is left to play.

        An action goal queues a done-marker after its last sentence, so the
        queue is not empty when that sentence ends; checking for sentences
        instead keeps /text_to_speech/speaking from staying true after every
        goal, and lets the arms go home.
        """
        if self.speech_pending():
            return
        with self.state_lock:
            was_speaking = self.is_speaking
            self.is_speaking = False
        if was_speaking:
            self.publish_speaking(False)
            self.show_subtitle("")
            if self.gestures is not None:
                self.gestures.gesturer.speech_ended()

    def speak_sentence(self, sentence: str):
        """Dispatch a single sentence to the active backend."""
        if self.engine != "naoqi_ros":
            # NAOqi's inline tags (\\pau=150\\ ...) mean nothing to other voices.
            sentence = strip_naoqi_tags(sentence)
            if not sentence:
                return
        with self.state_lock:
            self.stop_requested = False
            self.is_speaking = True
        # Gestures start when the audio does (playback_started), not now:
        # synthesis, or copying the file to the robot, can take seconds.
        self._current_sentence = sentence

        self.publish_speaking(True)

        try:
            if self.engine == "naoqi_ros":
                self.speak_naoqi(sentence)
            elif self.engine == "kokoro_local":
                self.speak_kokoro_local(sentence)
            elif self.engine == "kokoro_pepper":
                self.speak_kokoro_pepper(sentence)
            elif self.engine == "elevenlabs_local":
                self.speak_elevenlabs_local(sentence)
            elif self.engine == "elevenlabs_pepper":
                self.speak_elevenlabs_pepper(sentence)
            else:
                self.get_logger().error(
                    f"{self.node_name}: unknown engine '{self.engine}'"
                )
        except Exception as e:
            self.get_logger().error(
                f"{self.node_name}: playback error — '{sentence[:40]}': {e}"
            )
        finally:
            self._current_sentence = None
            if self.gestures is not None:
                self.gestures.next_motion = None   # never for the next sentence

    # ── naoqi_ros backend ────────────────────────────────────────────────────────

    def speak_naoqi(self, sentence: str):
        """
        Speak with Pepper's own voice through naoqi_driver's speech action.

        The action's result arrives when NAOqi reports the speech finished,
        so the end of speech is known, not estimated. Speech recognition is
        muted meanwhile: Pepper's echo cancellation does not keep its own
        voice out (every sentence was transcribed in a test on Pepper).
        NAOqi's own body language is off; co-speech gestures move the arms.
        """
        if not self._speech_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().error(
                f"{self.node_name}: [naoqi_ros] {self.naoqi_speech_action} not available")
            return
        goal = SpeechWithFeedback.Goal()
        goal.say = naoqi_volume_tag(self.gain() * self.naoqi_volume / 100.0) + sentence
        goal.body_language_mode = "disabled"

        accepted = threading.Event()
        finished = threading.Event()
        handle = []

        def on_goal(future):
            goal_handle = future.result()
            if not goal_handle.accepted:
                self.get_logger().warn(f"{self.node_name}: [naoqi_ros] speech goal rejected")
                finished.set()
                return
            handle.append(goal_handle)
            accepted.set()
            goal_handle.get_result_async().add_done_callback(lambda _: finished.set())

        self._vlog(f"{self.node_name}: [naoqi_ros] speaking: '{sentence}'")
        self.set_mic_enabled(False)
        try:
            self._speech_client.send_goal_async(goal).add_done_callback(on_goal)
            # A safety limit only, if the result never comes.
            limit = time.monotonic() + 2.0 * estimate_duration(
                sentence, self.chars_per_second, self.speech_padding_s) + 10.0
            started = False
            while not finished.wait(timeout=0.05):
                if not started and accepted.is_set():
                    started = True
                    self.playback_started()
                with self.state_lock:
                    stop = self.stop_requested
                if stop or time.monotonic() > limit:
                    if not stop:
                        self.get_logger().warn(
                            f"{self.node_name}: [naoqi_ros] no result from "
                            f"{self.naoqi_speech_action}; stopping the speech")
                    if handle:
                        handle[0].cancel_goal_async()
                    break
            self.wait_for_echo()
        finally:
            self.set_mic_enabled(True)

    # ── kokoro_local backend ─────────────────────────────────────────────────────

    def speak_kokoro_local(self, sentence: str):
        """Synthesise with Kokoro and play on the local machine's speakers."""
        self._vlog(
            f"{self.node_name}: [kokoro_local] synthesising: '{sentence}'"
        )
        words = []
        try:
            audio = synthesize_kokoro(
                sentence, self.voice, self.sample_rate,
                speed=self.voice_setting("kokoro_speed"), words=words,
            )
        except RuntimeError as e:
            self.get_logger().error(str(e))
            return
        self.prepare_gestures(audio, words)

        self.set_mic_enabled(False)
        try:
            duration_s = len(audio) / self.sample_rate
            self._vlog(
                f"{self.node_name}: [kokoro_local] playing {duration_s:.2f}s"
            )
            self.playback_started()
            completed = self.audio_player.play(
                soft_limit(audio * self.engine_gain() * self.gain()))
            if not completed:
                self.get_logger().info(
                    f"{self.node_name}: [kokoro_local] playback interrupted"
                )
            self.wait_for_echo()
        finally:
            self.set_mic_enabled(True)

    # ── kokoro_pepper backend ────────────────────────────────────────────────────

    def speak_kokoro_pepper(self, sentence: str):
        """
        Synthesise with Kokoro and play through Pepper's speakers via naoqi_driver.

        Supports two playback methods (configured via playback_method):
          "file"   - load_audio_file + play_audio action (default, supports long audio)
          "stream" - send_audio_buffer service (low-latency, max ~170ms per call)
        """
        playback_method = self.playback_method

        self._vlog(
            f"{self.node_name}: [kokoro_pepper] synthesising: '{sentence}' "
            f"(method={playback_method})"
        )

        # 1. Synthesise
        words = []
        try:
            audio = synthesize_kokoro(
                sentence, self.voice, self.sample_rate,
                speed=self.voice_setting("kokoro_speed"), words=words,
            )
        except RuntimeError as e:
            self.get_logger().error(str(e))
            return
        self.prepare_gestures(audio, words)

        # 2. Encode to WAV bytes in memory
        wav_bytes = audio_to_wav_bytes(audio, self.sample_rate)

        # 3. Play based on configured method
        if playback_method == "stream":
            self.play_via_stream(wav_bytes)
        else:
            self.play_via_file(wav_bytes)

    # ── elevenlabs_local backend ─────────────────────────────────────────────────

    def speak_elevenlabs_local(self, sentence: str):
        """
        Stream from ElevenLabs and play on the local machine's speakers.
        Audio starts as soon as the first API chunk arrives (~200 ms TTFA).
        """
        self._vlog(
            f"{self.node_name}: [elevenlabs_local] streaming: '{sentence}'"
        )
        self.set_mic_enabled(False)
        try:
            gen, api_rate = stream_elevenlabs(
                sentence,
                voice_id=self.elevenlabs_voice_id,
                api_key=self.elevenlabs_api_key,
                model_id=self.elevenlabs_model,
                sample_rate=self.sample_rate,
                stability=self.voice_setting("elevenlabs_stability"),
                similarity_boost=self.elevenlabs_similarity_boost,
                style=self.voice_setting("elevenlabs_style"),
                speed=self.voice_setting("elevenlabs_speed"),
            )
            self.playback_started()
            completed = self.audio_player.play_chunks(
                soft_limit(chunk * self.engine_gain() * self.gain())
                for chunk in resample_chunks(gen, api_rate, self.sample_rate)
            )
            if not completed:
                self.get_logger().info(
                    f"{self.node_name}: [elevenlabs_local] playback interrupted"
                )
            self.wait_for_echo()
        except RuntimeError as e:
            self.get_logger().error(str(e))
        finally:
            self.set_mic_enabled(True)

    # ── elevenlabs_pepper backend ────────────────────────────────────────────────

    def speak_elevenlabs_pepper(self, sentence: str):
        """
        Stream from ElevenLabs and play through Pepper's speakers.

        stream mode: Chunks are accumulated at api_rate until a full 16 384-frame
                     robot chunk is ready, then resampled to 48 kHz and sent —
                     avoiding click artifacts from resampling tiny API chunks.
        file mode:   Collects full audio then uses SCP + ALAudioPlayer (fallback).
        """
        playback_method = self.playback_method
        self._vlog(
            f"{self.node_name}: [elevenlabs_pepper] streaming: '{sentence}' "
            f"(method={playback_method})"
        )

        if playback_method == "stream":
            # The whole text in one request; each sentence's gesture starts
            # when the robot reaches it (character timestamps).
            try:
                gen, api_rate = stream_elevenlabs_timed(
                    sentence,
                    voice_id=self.elevenlabs_voice_id,
                    api_key=self.elevenlabs_api_key,
                    model_id=self.elevenlabs_model,
                    sample_rate=self.sample_rate,
                    stability=self.voice_setting("elevenlabs_stability"),
                    similarity_boost=self.elevenlabs_similarity_boost,
                    style=self.voice_setting("elevenlabs_style"),
                    speed=self.voice_setting("elevenlabs_speed"),
                )
            except RuntimeError as e:
                self.get_logger().error(str(e))
                return
            self._current_sentence = None   # gestures are started per sentence instead
            timeline = SentenceTimeline(sentence, split_into_sentences(sentence))
            self.stream_elevenlabs_to_robot(gen, api_rate, timeline)
            return

        try:
            gen, api_rate = stream_elevenlabs(
                sentence,
                voice_id=self.elevenlabs_voice_id,
                api_key=self.elevenlabs_api_key,
                model_id=self.elevenlabs_model,
                sample_rate=self.sample_rate,
                stability=self.voice_setting("elevenlabs_stability"),
                similarity_boost=self.elevenlabs_similarity_boost,
                style=self.voice_setting("elevenlabs_style"),
                speed=self.voice_setting("elevenlabs_speed"),
            )
        except RuntimeError as e:
            self.get_logger().error(str(e))
            return

        # file mode: collect full audio → WAV bytes → play via action
        audio = collect_and_resample(gen, api_rate, self.sample_rate)
        if len(audio) == 0:
            return
        self.play_via_file(audio_to_wav_bytes(audio, self.sample_rate))

    def stream_elevenlabs_to_robot(self, gen, api_rate: int, timeline=None):
        """
        Accumulate streaming float32 chunks into aligned robot buffers,
        resample to 48 kHz stereo, and send via send_audio_buffer.

        Without a timeline, *gen* yields audio chunks and gestures start with
        the first chunk on the speaker. With a SentenceTimeline, *gen* yields
        (audio, character start times) and each sentence's gesture starts
        when playback reaches it: the robot plays from the first send on, in
        real time. Either way gestures start gesture_start_delay_s later, as
        Pepper's speaker lags what it is sent. Returns, and unmutes speech
        recognition, once the last audio has been heard (speaker_lag_s) and
        its echo has died away (echo_tail_s).
        """
        def volume():
            """Read for each chunk: a loudness change ramps within the sentence."""
            return float(self.stream_volume) * self.engine_gain() * self.gain()

        delay = self.gesture_start_delay_s
        self.set_mic_enabled(False)
        first_started = False

        def wait_and_start_sentences(t0, duration):
            """Sleep *duration*, starting sentence gestures as playback reaches them."""
            nonlocal first_started
            end = time.monotonic() + duration
            while True:
                now = time.monotonic()
                heard = now - t0 - delay   # playback position the listener hears
                if timeline is not None:
                    for sentence in timeline.due(heard):
                        self.sentence_audio_started(sentence)
                elif not first_started and heard >= 0.0:
                    first_started = True
                    self.playback_started()
                if now >= end:
                    return
                with self.state_lock:
                    if self.stop_requested:
                        return
                time.sleep(min(0.05, end - now))

        try:
            audio = gen if timeline is None else timeline.feed(gen)
            t0 = None
            sent_s = 0.0
            pacer = StreamPacer(clock=time.monotonic)
            # The request to ElevenLabs is made inside this loop: the first
            # chunk arrives after the API's latency (1.5-1.7 s measured on
            # Pepper, and it varies), so gestures start once that chunk has
            # reached the speaker, not when the request goes out.
            for audio_list, _ in iter_robot_chunks(audio, api_rate, volume):
                with self.state_lock:
                    if self.stop_requested:
                        return
                if not self.send_audio_buffer(audio_list):
                    return
                if t0 is None:
                    t0 = time.monotonic()
                seconds = len(audio_list) / 4 / ROBOT_RATE   # stereo int16 bytes
                sent_s += seconds
                pacer.sent(seconds)
                wait_and_start_sentences(t0, pacer.wait())
            if t0 is not None:
                # The robot plays everything sent by t0 + sent_s, heard
                # speaker_lag_s later: wait for that (starting any gesture
                # still due), then for the echo, before unmuting and returning.
                pending = (timeline.remaining() if timeline is not None
                           else not first_started)
                tail = max(self.speaker_lag_s, delay if pending else 0.0)
                wait_and_start_sentences(t0, t0 + sent_s + tail - time.monotonic())
                self.wait_for_echo()
        finally:
            self.set_mic_enabled(True)

    def sentence_audio_started(self, sentence: str):
        """The robot has started speaking *sentence* of a longer text: gesture to it."""
        self._vlog(f"{self.node_name}: sentence starts: '{sentence[:60]}'")
        self.show_subtitle(sentence)
        if self.gestures is not None:
            self.gestures.gesturer.sentence_started(sentence)

    def play_via_file(self, wav_bytes: bytes):
        """
        Play audio via load_audio_file + play_audio action.

        Sends raw WAV bytes to naoqi_driver, which SCPs them to the robot and
        calls ALAudioPlayer.loadFile internally.
        """
        file_id = self.load_audio_file_from_bytes(wav_bytes)
        if file_id < 0:
            return

        self.play_done_event.clear()
        self.play_goal_handle = None

        goal = PlayAudio.Goal()
        goal.file_id = file_id
        goal.volume = min(1.0, 0.85 * self.engine_gain() * self.gain())
        goal.pan = 0.0
        goal.loop = False

        # ALAudioPlayer reports the real end of playback: only the echo to wait for.
        self.set_mic_enabled(False)
        try:
            self.playback_started()
            send_future = self._play_client.send_goal_async(goal)
            send_future.add_done_callback(self.on_play_goal_response)
            self.play_done_event.wait(timeout=60.0)
            self.wait_for_echo()
        finally:
            self.set_mic_enabled(True)

        self.unload_audio_file(file_id)

    def play_via_stream(self, wav_bytes: bytes):
        """Play audio via send_audio_buffer service (low-latency streaming)."""
        def volume():
            """Read for each chunk: a loudness change ramps within the sentence."""
            return float(self.stream_volume) * self.engine_gain() * self.gain()

        self.set_mic_enabled(False)
        pacer = StreamPacer(clock=time.monotonic)
        try:
            self.playback_started()
            for audio_list, _ in prepare_stream_audio(wav_bytes, volume):
                with self.state_lock:
                    if self.stop_requested:
                        break
                if not self.send_audio_buffer(audio_list):
                    self.get_logger().error(f"{self.node_name}: send_audio_buffer failed")
                    break
                pacer.sent(len(audio_list) / 4 / ROBOT_RATE)   # stereo int16 bytes
                time.sleep(pacer.wait())
            else:
                # Wait for the last piece to play; Pepper is speaker_lag_s behind.
                time.sleep(pacer.remaining() + self.speaker_lag_s)
                self.wait_for_echo()
        finally:
            self.set_mic_enabled(True)

    def send_audio_buffer(self, audio_data: list) -> bool:
        """Send raw audio buffer to naoqi_driver's send_audio_buffer service."""
        if not self._send_buffer_client.service_is_ready():
            self.get_logger().warn(
                f"{self.node_name}: send_audio_buffer service not ready"
            )
            return False

        req = SendAudioBuffer.Request()
        req.audio_data = audio_data
        sent = self.get_clock().now()
        future = self._send_buffer_client.call_async(req)

        # Wait without spinning — the MultiThreadedExecutor resolves the future.
        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        if not done.wait(timeout=2.0):
            self.get_logger().error(f"{self.node_name}: send_audio_buffer timed out")
            return False

        res = future.result()
        if not res.success:
            self.get_logger().warn(
                f"{self.node_name}: send_audio_buffer failed: {res.message}"
            )
            return False

        self.publish_reference(audio_data, sent)
        return True

    def publish_reference(self, audio_data: list, sent=None):
        """Publish a chunk Pepper has taken, for speech_event's echo canceller.

        *audio_data* is the request's bytes: interleaved stereo int16 at
        ROBOT_RATE, both channels the same. One channel is published,
        stamped *sent*: when it went to naoqi_driver (now if None).
        speech_event places it by that stamp against the microphones'
        own (naoqi_driver stamps each as it receives it).
        """
        pub = getattr(self, "reference_pub", None)
        if pub is None or self.shutdown:
            return
        try:
            samples = np.frombuffer(bytes(audio_data), dtype=np.int16)[0::2]
            msg = AudioBuffer()
            msg.header.stamp = (sent or self.get_clock().now()).to_msg()
            msg.frequency = ROBOT_RATE
            msg.channel_map = [AudioBuffer.CHANNEL_FRONT_LEFT]
            msg.data = array("h", samples.tobytes())
            pub.publish(msg)
        except Exception as e:
            self.get_logger().warn(f"{self.node_name}: reference audio not published: {e}")

    def on_play_goal_response(self, future):
        """Called when the play_audio server accepts or rejects the goal."""
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn(f"{self.node_name}: play_audio goal rejected")
            self.play_done_event.set()
            return

        self.play_goal_handle = goal_handle
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self.on_play_result)

    def on_play_result(self, future):
        """Called when play_audio finishes (completed, cancelled, or aborted)."""
        try:
            result = future.result().result
            self._vlog(
                f"{self.node_name}: play_audio done — "
                f"status={result.status}, played={result.played_secs:.1f}s"
            )
        except Exception as e:
            self.get_logger().warn(f"{self.node_name}: play_audio result error: {e}")
        finally:
            self.play_goal_handle = None
            self.play_done_event.set()

    # ── Audio-player service helpers ─────────────────────────────────────────────

    def load_audio_file_from_bytes(self, wav_bytes: bytes) -> int:
        """
        Send raw WAV bytes to naoqi_driver's load_audio_file service.

        naoqi_driver writes the bytes to the robot via ALFileManager and calls
        ALAudioPlayer.loadFile() internally.  Returns the file_id, or -1 on failure.
        """
        return self.call_load_service(remote_path="", audio_data=list(wav_bytes))

    def load_audio_file_from_path(self, remote_path: str) -> int:
        """Call load_audio_file with a path already on the robot. Returns file_id or -1."""
        return self.call_load_service(remote_path=remote_path, audio_data=[])

    def call_load_service(self, remote_path: str, audio_data: list) -> int:
        """Shared implementation for load_audio_file service calls."""
        if not self.load_client.service_is_ready():
            self.get_logger().warn(
                f"{self.node_name}: load_audio_file service not ready"
            )
            return -1

        req = LoadAudioFile.Request()
        req.remote_path = remote_path
        req.audio_data = audio_data
        future = self.load_client.call_async(req)

        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        if not done.wait(timeout=30.0):  # SCP can take a few seconds
            self.get_logger().error(f"{self.node_name}: load_audio_file timed out")
            return -1

        res = future.result()
        if not res.success:
            self.get_logger().error(
                f"{self.node_name}: load_audio_file failed: {res.message}"
            )
            return -1

        return res.file_id

    def unload_audio_file(self, file_id: int) -> None:
        """Call unload_audio_file service (fire-and-forget)."""
        if not self.unload_client.service_is_ready():
            return
        req = UnloadAudioFile.Request()
        req.file_id = file_id
        self.unload_client.call_async(req)

    # ── Mic mute helpers ─────────────────────────────────────────────────────────

    def wait_for_echo(self):
        """Wait echo_tail_s after the sound has ended, before speech recognition hears again."""
        if self.echo_tail_s > 0.0:
            time.sleep(self.echo_tail_s)

    def set_mic_enabled(self, enabled: bool):
        """Call /speech_event/set_enabled (best-effort, non-blocking)."""
        if not self.mic_client.service_is_ready():
            return
        req = SetBool.Request()
        req.data = enabled
        self.mic_client.call_async(req)

    # ── Speaking state publisher ──────────────────────────────────────────────────

    def publish_speaking(self, speaking: bool):
        """Publish the speaking-state flag on /text_to_speech/speaking.

        Args:
            speaking (bool): True while Pepper is actively speaking.
        """
        if self.shutdown:
            return
        try:
            msg = Bool()
            msg.data = speaking
            self.speaking_pub.publish(msg)
        except Exception:
            pass

    # ── Cleanup ───────────────────────────────────────────────────────────────────

    def cleanup(self):
        """Stop the speech, end a waiting goal and join the playback thread (2 s at most)."""
        if self._playback_thread is None:   # never activated, or already stopped
            return
        try:
            self.get_logger().info(f"{self.node_name}: shutting down…")
        except Exception:
            rclpy.logging.get_logger("text_to_speech").info("shutting down…")
        self.shutdown = True

        # Unblock the playback thread (None is the exit sentinel)
        self.sentence_queue.put(None)

        # Asked again until it has stopped: a sentence still being synthesised
        # clears an earlier request when its playback starts.
        deadline = time.monotonic() + 2.0
        cancelled = None
        while self._playback_thread.is_alive() and time.monotonic() < deadline:
            with self.state_lock:
                self.stop_requested = True
            if self.audio_player is not None:
                self.audio_player.stop()
            # A file playing on the robot
            play_goal_handle = self.play_goal_handle
            if play_goal_handle is not None and play_goal_handle is not cancelled:
                cancelled = play_goal_handle
                play_goal_handle.cancel_goal_async()
            self.play_done_event.set()
            self._playback_thread.join(timeout=0.05)
        self._playback_thread = None
        self._no_goal.wait(timeout=1.0)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    """Entry point for the text_to_speech ROS2 node.

    Initializes rclpy, instantiates the TextToSpeechNode, and spins until
    shutdown. The node starts in the UNCONFIGURED lifecycle state; the
    transition callbacks (driven by a lifecycle manager, not by this entry
    point) read the declared parameters and acquire/release the synthesis
    backend as the node is brought up and torn down.
    """
    # Ctrl+C raises KeyboardInterrupt here instead of going through rclpy's
    # signal handler, which shuts the context down first: every log line and
    # cleanup step after that failed with "Failed to publish log message to
    # rosout: publisher's context is invalid".
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    executor = None

    try:
        node = TextToSpeechNode()
        # Multi-threaded: a /text_to_speech goal waits for its speech to end,
        # and on one thread that wait blocked everything else -- the futures
        # of the *_pepper playback services and the co-speech gesture timer.
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)
        # Wake every 0.2 s: Python only sees Ctrl+C between waits.
        while rclpy.ok():
            executor.spin_once(timeout_sec=0.2)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Closing takes a moment; a second Ctrl+C must not break it off.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if executor is not None:
            # Stop speaking while callbacks still run: the speech being played
            # and the goal waiting for it both use the node. Pepper used to
            # talk on for the rest of the sentence, then fail on a node that
            # was gone.
            stopping = threading.Thread(target=node.cleanup)
            stopping.start()
            while stopping.is_alive():
                executor.spin_once(timeout_sec=0.05)
            # Let the callbacks just handed to the threads finish, the ended
            # goal's result among them: shutdown() only waits for started ones.
            time.sleep(0.2)
            # Stop the executor's threads before the node goes: destroying it
            # under a running callback crashed the process.
            executor.shutdown()
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
        signal.signal(signal.SIGINT, signal.SIG_DFL)


if __name__ == "__main__":
    main()
