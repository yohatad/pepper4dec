"""remote_dialogue_implementation.py

RemoteDialogueNode: Pepper's side of the /ws/pepper voice server.

The server does speech recognition, the language model and speech
synthesis; the audio processing is done here, as speech_event does it:

    /audio ──► front end (4 mics → filtered 16 kHz) ──► gate ──► Silero VAD
           ──► utterance + 1 s of zeros, in 20 ms PCM frames ──► server
    server ──► reply PCM ──► 48 kHz stereo, paced pieces ──► send_audio_buffer
    server ──► state / transcript / language ──► ROS topics

The microphone gate is open only while a RemoteDialogueTurn goal is listening
(or set_listening has enabled it), and never while the robot's own reply is
playing or within `mic_guard_s` after it ends. `playback_done` is sent when
the last sample handed to the robot has played, computed from the samples
sent; see remote_dialogue_logic.PlaybackScheduler.

The ROS interface is documented in remote_dialogue_application.py.

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: November 26, 2026
Version: v1.0

Copyright (C) 2026 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import os
import threading
import time

from ament_index_python.packages import get_package_share_directory
import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.lifecycle import LifecycleNode, TransitionCallbackReturn
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from dec_interfaces.action import RemoteDialogueTurn
from dec_interfaces.msg import DialogueTranscript
from dec_interfaces.srv import ResetDialogue, SetDialogueLanguage
from naoqi_bridge_msgs.msg import AudioBuffer
from naoqi_bridge_msgs.srv import SendAudioBuffer
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool

from .remote_dialogue_audio import (channel_rms, FilteredMicrophoneConverter, FRAME_BYTES,
                                    MicrophoneConverter, mono_to_robot_stereo, to_pcm16)
from .remote_dialogue_front_end import BEAMFORMERS, FrontEnd
from .remote_dialogue_logic import MicrophoneGate, PlaybackScheduler, TurnTracker
from .remote_dialogue_session import DialogueSession, SUPPORTED_OUTPUT_RATES
from .remote_dialogue_vad import SileroVad, SpeechSegmenter

TOKEN_ENV = 'REMOTE_DIALOGUE_TOKEN'
URL_ENV = 'REMOTE_DIALOGUE_URL'


class RemoteDialogueNode(LifecycleNode):
    """Lifecycle node bridging Pepper's microphone and speaker to the voice server."""

    def __init__(self, node_name='remote_dialogue', **kwargs):
        """Declare parameters; everything else happens in on_configure."""
        super().__init__(node_name, **kwargs)
        self.declare_parameter('server_url', '')
        self.declare_parameter('language', 'eng')
        self.declare_parameter('output_sample_rate', 48000)
        self.declare_parameter('greet_on_connect', False)
        self.declare_parameter('microphone_topic', '/audio')
        self.declare_parameter('microphone_channel', int(AudioBuffer.CHANNEL_FRONT_LEFT))
        self.declare_parameter('send_audio_buffer_service', '/naoqi_driver/send_audio_buffer')
        self.declare_parameter('playback_piece_s', 0.2)
        self.declare_parameter('playback_lead_s', 0.15)
        self.declare_parameter('playback_tail_s', 0.15)
        self.declare_parameter('mic_guard_s', 0.3)
        # Front end, the same as speech_event's (remote_dialogue_front_end.py)
        self.declare_parameter('front_end_enabled', True)
        self.declare_parameter('beamformer', 'superdirective')
        self.declare_parameter('look_azimuth_deg', 0.0)
        self.declare_parameter('min_white_noise_gain_db', -10.0)
        self.declare_parameter('postfilter_enabled', False)
        self.declare_parameter('postfilter_gain_floor_db', -12.0)
        self.declare_parameter('hum_removal_enabled', True)
        self.declare_parameter('hum_highpass_hz', 70.0)
        self.declare_parameter('hum_max_frequency_hz', 7500.0)
        self.declare_parameter('hum_min_prominence_db', 10.0)
        self.declare_parameter('hum_notch_bandwidth_hz', 4.0)
        self.declare_parameter('hum_max_lines', 20)
        # Comma-separated Hz; empty = detect. A string, because an empty list
        # in a Humble parameter file has no type and fails to load.
        self.declare_parameter('hum_frequencies_hz', '')
        # VAD on the robot, the same as speech_event's (remote_dialogue_vad.py)
        self.declare_parameter('vad_model_path', '')
        self.declare_parameter('speech_threshold', 0.7)
        self.declare_parameter('neg_threshold', 0.35)
        self.declare_parameter('min_silence_duration_ms', 800)
        self.declare_parameter('min_speech_duration', 0.3)
        self.declare_parameter('max_speech_duration_s', 10.0)
        self.declare_parameter('pre_speech_buffer_ms', 200)
        self.declare_parameter('intensity_threshold', 0.001)
        self.declare_parameter('audio_gap_timeout_s', 1.0)
        # Silence sent after each utterance, so the server's end-of-speech
        # detection closes it.
        self.declare_parameter('end_silence_s', 1.0)
        self.declare_parameter('turn_timeout_s', 90.0)
        self.declare_parameter('language_timeout_s', 5.0)
        self.declare_parameter('reconnect_interval_s', 3.0)
        self.declare_parameter('verbose_mode', False)

        self.session = None
        self.audio_sub = None
        self._lock = threading.RLock()
        self._turn = None
        self._turn_changed = threading.Condition(self._lock)
        self._language_confirmed = threading.Event()
        self._playback_thread = None
        self._playback_stop = threading.Event()
        self._speaker_missing_warned = False
        self.segmenter = None
        self.gap_timer = None
        self._last_audio = None
        self._utterance = []   # the open utterance's audio chunks
        self._shutting_down = False   # Ctrl+C: a running turn aborts

    # ── helpers ──────────────────────────────────────────────────────────────

    def _vlog(self, msg):
        if self.verbose:
            self.get_logger().info(f'[VERBOSE] {msg}')

    def _read_parameters(self):
        p = self.get_parameter
        self.server_url = os.environ.get(URL_ENV) or p('server_url').value
        self.token = os.environ.get(TOKEN_ENV, '')
        # requested_language: asked for on every (re)connection ("auto"
        # included). language: what the server says it is in now.
        self.requested_language = p('language').value
        self.language = self.requested_language
        self.output_rate = int(p('output_sample_rate').value)
        self.greet_on_connect = bool(p('greet_on_connect').value)
        self.microphone_topic = p('microphone_topic').value
        self.microphone_channel = int(p('microphone_channel').value)
        self.speaker_service = p('send_audio_buffer_service').value
        self.piece_s = float(p('playback_piece_s').value)
        self.lead_s = float(p('playback_lead_s').value)
        self.tail_s = float(p('playback_tail_s').value)
        self.mic_guard_s = float(p('mic_guard_s').value)
        self.turn_timeout_s = float(p('turn_timeout_s').value)
        self.language_timeout_s = float(p('language_timeout_s').value)
        self.reconnect_interval_s = float(p('reconnect_interval_s').value)
        self.verbose = bool(p('verbose_mode').value)
        self.front_end_enabled = bool(p('front_end_enabled').value)
        self.beamformer = p('beamformer').value
        self.look_azimuth_deg = float(p('look_azimuth_deg').value)
        self.min_wng_db = float(p('min_white_noise_gain_db').value)
        self.postfilter_floor_db = (float(p('postfilter_gain_floor_db').value)
                                    if bool(p('postfilter_enabled').value) else None)
        self.hum_enabled = bool(p('hum_removal_enabled').value)

        errors = []
        hum_fixed_raw = str(p('hum_frequencies_hz').value).strip()
        self.hum_fixed = None
        if hum_fixed_raw:
            try:
                self.hum_fixed = [float(f) for f in hum_fixed_raw.split(',') if f.strip()]
            except ValueError:
                errors.append(f'hum_frequencies_hz={hum_fixed_raw!r} must be comma-separated Hz')
        self.hum = None
        if self.hum_enabled:
            self.hum = dict(
                highpass_hz=float(p('hum_highpass_hz').value),
                max_frequency_hz=float(p('hum_max_frequency_hz').value),
                min_prominence_db=float(p('hum_min_prominence_db').value),
                bandwidth_hz=float(p('hum_notch_bandwidth_hz').value),
                max_lines=int(p('hum_max_lines').value),
                fixed_frequencies=self.hum_fixed)
        if self.front_end_enabled and self.beamformer not in BEAMFORMERS:
            errors.append(f'beamformer={self.beamformer!r} must be one of {BEAMFORMERS}')

        self.vad_model_path = p('vad_model_path').value or os.path.join(
            get_package_share_directory('remote_dialogue'), 'models', 'silero_vad.onnx')
        self.speech_threshold = float(p('speech_threshold').value)
        self.neg_threshold = float(p('neg_threshold').value)
        self.min_silence_ms = int(p('min_silence_duration_ms').value)
        self.min_speech_s = float(p('min_speech_duration').value)
        self.max_speech_s = float(p('max_speech_duration_s').value)
        self.pre_speech_ms = int(p('pre_speech_buffer_ms').value)
        self.intensity_threshold = float(p('intensity_threshold').value)
        self.audio_gap_timeout_s = float(p('audio_gap_timeout_s').value)
        self.end_silence_s = float(p('end_silence_s').value)
        if not 0.0 <= self.neg_threshold <= self.speech_threshold <= 1.0:
            errors.append('need 0 <= neg_threshold <= speech_threshold <= 1')
        if self.min_silence_ms <= 0 or self.max_speech_s <= 0:
            errors.append('min_silence_duration_ms and max_speech_duration_s must be > 0')
        for name in ('min_speech_duration', 'pre_speech_buffer_ms', 'intensity_threshold',
                     'audio_gap_timeout_s', 'end_silence_s'):
            if float(p(name).value) < 0.0:
                errors.append(f'{name} must be >= 0')
        if not self.server_url.startswith(('ws://', 'wss://')):
            errors.append(f'server_url must start with ws:// or wss:// (set it or ${URL_ENV})')
        if not self.token:
            errors.append(f'${TOKEN_ENV} is not set')
        if self.output_rate not in SUPPORTED_OUTPUT_RATES:
            errors.append(f'output_sample_rate must be one of {SUPPORTED_OUTPUT_RATES}')
        if not self.language:
            errors.append('language must not be empty')
        for name in ('playback_piece_s', 'playback_lead_s', 'turn_timeout_s',
                     'language_timeout_s', 'reconnect_interval_s'):
            if float(p(name).value) <= 0.0:
                errors.append(f'{name} must be > 0')
        for name in ('playback_tail_s', 'mic_guard_s'):
            if float(p(name).value) < 0.0:
                errors.append(f'{name} must be >= 0')
        return errors

    # ── lifecycle ────────────────────────────────────────────────────────────

    def on_configure(self, state):
        """Validate parameters and create the ROS interface."""
        errors = self._read_parameters()
        if errors:
            for error in errors:
                self.get_logger().error(f'Configuration error: {error}')
            return TransitionCallbackReturn.FAILURE

        try:
            vad = SileroVad(self.vad_model_path)
        except Exception as e:  # noqa: B902 - any load failure is a configuration error
            self.get_logger().error(
                f'Cannot load the Silero VAD model {self.vad_model_path}: {e} '
                '(scripts/fetch_models.sh puts it in remote_dialogue/models/)')
            return TransitionCallbackReturn.FAILURE
        self.segmenter = SpeechSegmenter(
            vad, self.speech_threshold, self.neg_threshold, self.min_silence_ms,
            self.min_speech_s, self.max_speech_s, self.pre_speech_ms)
        self.get_logger().info(
            f'VAD on the robot: Silero, start >= {self.speech_threshold}, end after '
            f'{self.min_silence_ms} ms < {self.neg_threshold}, segments '
            f'{self.min_speech_s}-{self.max_speech_s} s with {self.pre_speech_ms} ms lookback')

        self._services_group = ReentrantCallbackGroup()
        self._audio_group = MutuallyExclusiveCallbackGroup()
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(String, '/remote_dialogue/state', 10)
        self.transcript_pub = self.create_publisher(
            DialogueTranscript, '/remote_dialogue/transcript', 10)
        self.language_pub = self.create_publisher(String, '/remote_dialogue/language', latched)
        self.connected_pub = self.create_publisher(Bool, '/remote_dialogue/connected', latched)

        self.speaker_client = self.create_client(
            SendAudioBuffer, self.speaker_service, callback_group=self._services_group)
        self.set_language_srv = self.create_service(
            SetDialogueLanguage, '/remote_dialogue/set_language', self._set_language_cb,
            callback_group=self._services_group)
        self.reset_srv = self.create_service(
            ResetDialogue, '/remote_dialogue/reset', self._reset_cb,
            callback_group=self._services_group)
        self.set_listening_srv = self.create_service(
            SetBool, '/remote_dialogue/set_listening', self._set_listening_cb,
            callback_group=self._services_group)
        self.action_server = ActionServer(
            self, RemoteDialogueTurn, '/remote_dialogue', self._execute_turn,
            goal_callback=self._goal_cb, cancel_callback=lambda _goal: CancelResponse.ACCEPT,
            callback_group=self._services_group)

        single_microphone = MicrophoneConverter(channel=self.microphone_channel)
        if self.front_end_enabled:
            front_end = FrontEnd(self.beamformer, self.look_azimuth_deg, self.min_wng_db,
                                 self.postfilter_floor_db, self.hum, logger=self.get_logger())
            self.converter = FilteredMicrophoneConverter(front_end, single_microphone)
            hum = ('off' if not self.hum_enabled else
                   f'at {self.hum_fixed} Hz' if self.hum_fixed else 'on (detected lines)')
            self.get_logger().info(
                f'Microphone to server: front end, beamformer {self.beamformer} at '
                f'{self.look_azimuth_deg:.0f} deg, post-filter '
                f'{"off" if self.postfilter_floor_db is None else "on"}, hum removal {hum}')
        else:
            self.converter = single_microphone
            self.get_logger().info(
                f'Microphone to server: channel {self.microphone_channel} alone (front end off)')
        self.gate = MicrophoneGate(guard_s=self.mic_guard_s)
        self.scheduler = PlaybackScheduler(self.output_rate, piece_s=self.piece_s,
                                           lead_s=self.lead_s)
        self._publish_connected(False)
        self._publish_language(self.language)
        self.get_logger().info(
            f'remote_dialogue configured: language={self.language}, '
            f'output {self.output_rate} Hz, speaker {self.speaker_service}')
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state):
        """Connect to the server and start streaming the microphone."""
        self.session = DialogueSession(
            self.server_url, self.token, language=self.requested_language,
            output_sample_rate=self.output_rate, greet_on_connect=self.greet_on_connect,
            on_event=self._on_server_event, on_audio=self._on_server_audio,
            on_connection=self._on_connection, logger=self.get_logger(),
            reconnect_interval_s=self.reconnect_interval_s)
        self.session.start()
        self._playback_stop.clear()
        self._playback_thread = threading.Thread(
            target=self._playback_loop, name='remote_dialogue_playback', daemon=True)
        self._playback_thread.start()
        self.audio_sub = self.create_subscription(
            AudioBuffer, self.microphone_topic, self._audio_cb, 10,
            callback_group=self._audio_group)
        # Same callback group as the audio, so it never runs alongside it.
        self.gap_timer = self.create_timer(0.1, self._check_audio_gap,
                                           callback_group=self._audio_group)
        self.get_logger().info('remote_dialogue activated')
        return super().on_activate(state)

    def on_deactivate(self, state):
        """Stop the microphone stream, playback and the server session."""
        self._shutdown_runtime()
        self.get_logger().info('remote_dialogue deactivated')
        return super().on_deactivate(state)

    def on_cleanup(self, state):
        """Destroy the ROS interface."""
        self.action_server.destroy()
        for srv in (self.set_language_srv, self.reset_srv, self.set_listening_srv):
            self.destroy_service(srv)
        self.destroy_client(self.speaker_client)
        for pub in (self.state_pub, self.transcript_pub, self.language_pub,
                    self.connected_pub):
            self.destroy_publisher(pub)
        self.get_logger().info('remote_dialogue cleaned up')
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state):
        """Close the session if the node is shut down from any state."""
        self._shutdown_runtime()
        return TransitionCallbackReturn.SUCCESS

    def stop_for_shutdown(self, timeout_s=1.0):
        """Abort a running turn while the context is still valid (Ctrl+C).

        The turn's thread sees `_shutting_down` within 0.1 s, aborts its goal
        (so the client gets a result) and returns; wait up to `timeout_s`.
        """
        self._shutting_down = True
        deadline = time.monotonic() + timeout_s
        with self._lock:
            self._turn_changed.notify_all()
            while self._turn is not None and time.monotonic() < deadline:
                self._turn_changed.wait(0.05)

    def _shutdown_runtime(self):
        if self.gap_timer is not None:
            try:
                self.destroy_timer(self.gap_timer)
            except Exception:  # noqa: B902 - the context may already be shut down
                pass
            self.gap_timer = None
        if self.audio_sub is not None:
            try:
                self.destroy_subscription(self.audio_sub)
            except Exception:  # noqa: B902 - the context may already be shut down
                pass
            self.audio_sub = None
        self._playback_stop.set()
        if self._playback_thread is not None:
            self._playback_thread.join(2.0)
            self._playback_thread = None
        if self.session is not None:
            self.session.stop()
            self.session = None
        with self._lock:
            if self._turn is not None:
                self._turn.on_disconnect()
                self._turn_changed.notify_all()

    # ── publishing ───────────────────────────────────────────────────────────

    def _publish_connected(self, ready):
        self.connected_pub.publish(Bool(data=bool(ready)))

    def _publish_language(self, language):
        self.language_pub.publish(String(data=language))

    # ── server callbacks (session thread) ────────────────────────────────────

    def _on_connection(self, connected, ready):
        if rclpy.ok(context=self.context):
            self._publish_connected(ready)
        with self._lock:
            self._turn_changed.notify_all()   # wakes turns waiting for ready
        if not ready:
            with self._lock:
                self.gate.server_speaking = False
                self.scheduler.flush(time.monotonic())
                self.scheduler.reply_complete = False
                if not connected and self._turn is not None:
                    self._turn.on_disconnect()
                    self._turn_changed.notify_all()

    def _on_server_event(self, event):
        kind = event.get('type')
        now = time.monotonic()
        if kind == 'state':
            state = str(event.get('state', ''))
            self.state_pub.publish(String(data=state))
            self._vlog(f'server state: {state}')
            with self._lock:
                if state == 'speaking':
                    self.gate.server_speaking = True
                    self.scheduler.reply_complete = False
                elif state == 'idle' and self.gate.server_speaking:
                    self.scheduler.mark_reply_complete()
                if self._turn is not None and self._turn.on_state(state):
                    self._turn_changed.notify_all()
                if (self._turn is not None and not self._turn.heard and
                        not self._turn.text_mode):
                    self.gate.turn_open = True   # dropped without a reply: listen again
        elif kind == 'transcript':
            msg = DialogueTranscript(role=str(event.get('role', '')),
                                     text=str(event.get('text', '')),
                                     turn_id=int(event.get('turn_id', 0)))
            self.transcript_pub.publish(msg)
            self._vlog(f'{msg.role} [{msg.turn_id}]: {msg.text}')
            with self._lock:
                if self._turn is not None:
                    self._turn.on_transcript(msg.role, msg.text, msg.turn_id)
                    self._turn_changed.notify_all()
        elif kind == 'language':
            self.language = str(event.get('language', self.language))
            self._publish_language(self.language)
            self._language_confirmed.set()
            self.get_logger().info(f'Server language: {self.language}')
        elif kind == 'ready':
            self.language = str(event.get('language', self.language))
            self._publish_language(self.language)
        elif kind == 'interrupt':
            with self._lock:
                self.scheduler.flush(now)
        elif kind == 'error':
            self.get_logger().warning(f'Voice server error: {event.get("message", "")}')
        elif kind == 'sources':
            self._vlog(f'sources: {[i.get("title") for i in event.get("items", [])]}')

    def _on_server_audio(self, data):
        with self._lock:
            self.scheduler.push(data, time.monotonic())

    # ── microphone (ROS audio thread) ────────────────────────────────────────

    def _audio_cb(self, msg):
        # Convert every message, connected or not: the front end's filters and
        # its hum-line detector (8 s of history) stay current for the next turn.
        try:
            # Float, not rounded to 16 bits: the VAD gets what speech_event's
            # gets, so the two cut utterances at the same samples. Rounding
            # happens once, when an utterance is sent (_send_utterance).
            samples = self.converter.samples(msg.data, msg.channel_map, msg.frequency)
        except ValueError as e:
            self.get_logger().error(f'Microphone audio rejected: {e}',
                                    throttle_duration_sec=10.0)
            return
        self._last_audio = time.monotonic()
        session = self.session
        connected = session is not None and session.connected
        with self._lock:
            live = connected and self.gate.is_live(self._last_audio, self.scheduler.end_time)
        if not live:
            # Not the visitor's turn (or no server): send nothing, drop an open
            # utterance, and keep no lookback of the robot's own voice.
            events = self.segmenter.abort()
            if connected:
                self._send_events(session, events)
            return
        intense = channel_rms(msg.data, msg.channel_map) >= self.intensity_threshold
        self._send_events(session, self.segmenter.push(samples, intense))

    def _check_audio_gap(self):
        """Close an utterance the audio stream stopped in the middle of."""
        if (self.audio_gap_timeout_s <= 0.0 or self.segmenter is None or
                not self.segmenter.active or self._last_audio is None):
            return
        if time.monotonic() - self._last_audio < self.audio_gap_timeout_s:
            return
        self.get_logger().warning('No audio in the middle of an utterance; sending what was heard')
        events = self.segmenter.finish('audio_gap')
        session = self.session
        if session is not None and session.connected:
            self._send_events(session, events)

    def _send_utterance(self, session, audio):
        """Send an utterance as raw 16 kHz 16-bit mono PCM in 20 ms frames, then silence.

        One frame per binary message, as the server reads its microphone
        stream: it ignores one large message (a whole WAV file). The
        trailing `end_silence_s` of zeros lets its end-of-speech detection
        close the utterance.
        """
        pcm = to_pcm16(audio)
        pcm += bytes(2 * int(round(self.end_silence_s * 16000)))
        for i in range(0, len(pcm), FRAME_BYTES):
            session.send_audio(pcm[i:i + FRAME_BYTES])

    def _send_events(self, session, events):
        """Act on the segmenter's events: collect an utterance, then send it."""
        for kind, value in events:
            if kind == 'start':
                self._utterance = [value]
                self._vlog(f'VAD: speech start ({len(value) / 16000:.2f} s with lookback)')
                with self._lock:
                    if self._turn is not None:
                        self._turn.on_speech_start()
                        self._turn_changed.notify_all()
            elif kind == 'audio':
                self._utterance.append(value)
            elif kind == 'end':
                audio = np.concatenate(self._utterance)
                self._utterance = []
                self._send_utterance(session, audio)
                self._vlog(f'VAD: speech end ({value}); sent {audio.size / 16000:.2f} s '
                           f'+ {self.end_silence_s:.1f} s silence as 20 ms PCM frames')
                with self._lock:
                    if self._turn is not None:
                        self._turn.on_speech_end()
                        # One utterance per turn: the microphone stays closed
                        # until the reply (unless set_listening holds it open).
                        self.gate.turn_open = False
                        self._turn_changed.notify_all()
            elif kind == 'cancel':
                self._utterance = []
                self._vlog(f'VAD: utterance dropped ({value}); nothing sent')
                with self._lock:
                    if self._turn is not None:
                        self._turn.on_speech_cancel()
                        self._turn_changed.notify_all()

    # ── speaker (playback thread) ────────────────────────────────────────────

    def _send_to_speaker(self, stereo):
        if not self.speaker_client.service_is_ready():
            if not self._speaker_missing_warned:
                self.get_logger().warning(
                    f'{self.speaker_service} is not available; reply audio is dropped '
                    '(is naoqi_driver running?)')
                self._speaker_missing_warned = True
            return
        self._speaker_missing_warned = False
        request = SendAudioBuffer.Request()
        request.audio_data = stereo
        done = threading.Event()
        future = self.speaker_client.call_async(request)
        future.add_done_callback(lambda _f: done.set())
        if not done.wait(1.0):
            self.get_logger().warning('send_audio_buffer did not answer within 1 s',
                                      throttle_duration_sec=5.0)
            return
        result = future.result()
        if result is not None and not result.success:
            self.get_logger().warning(f'send_audio_buffer failed: {result.message}',
                                      throttle_duration_sec=5.0)

    def _playback_loop(self):
        while not self._playback_stop.wait(0.01):
            now = time.monotonic()
            with self._lock:
                piece = self.scheduler.next_piece(now)
                done = piece is None and self.scheduler.take_playback_done(now, self.tail_s)
            if piece is not None:
                self._send_to_speaker(mono_to_robot_stereo(piece, self.output_rate))
                continue
            if done:
                session = self.session
                if session is not None:
                    session.send_json({'type': 'playback_done'})
                self._vlog('playback_done sent')
                with self._lock:
                    self.gate.robot_speech_ended(time.monotonic())
                    if self._turn is not None:
                        self._turn.on_playback_done()
                        self._turn_changed.notify_all()

    # ── services ─────────────────────────────────────────────────────────────

    def _set_listening_cb(self, request, response):
        with self._lock:
            self.gate.listening_enabled = bool(request.data)
        response.success = True
        response.message = f'listening {"enabled" if request.data else "disabled"}'
        return response

    def _set_language_cb(self, request, response):
        language = request.language.strip()
        session = self.session
        if not language:
            response.success, response.message = False, 'language is empty'
            return response
        if session is None or not session.ready:
            response.success, response.message = False, 'voice server not connected'
            return response
        self._language_confirmed.clear()
        self.requested_language = language
        session.set_language_hint(language)
        session.send_json({'type': 'set_language', 'language': language})
        if not self._language_confirmed.wait(self.language_timeout_s):
            response.success = False
            response.message = f'no confirmation within {self.language_timeout_s:.0f} s'
            return response
        # "auto" is confirmed with the language the server is in now.
        response.success = language == 'auto' or self.language == language
        response.message = f'language is {self.language}'
        return response

    def _reset_cb(self, request, response):
        session = self.session
        if session is None or not session.ready:
            response.success, response.message = False, 'voice server not connected'
            return response
        message = {'type': 'reset', 'greet': bool(request.greet)}
        if request.language.strip():
            message['language'] = request.language.strip()
            self.requested_language = message['language']
            session.set_language_hint(message['language'])
        session.send_json(message)
        response.success, response.message = True, 'reset sent'
        return response

    # ── action ───────────────────────────────────────────────────────────────

    def _goal_cb(self, _goal):
        with self._lock:
            return GoalResponse.REJECT if self._turn is not None else GoalResponse.ACCEPT

    def _execute_turn(self, goal_handle):
        goal = goal_handle.request
        result = RemoteDialogueTurn.Result()
        # Not ready yet (models loading, or reconnecting): wait for it up to
        # the goal's `wait` rather than failing at once, so a behavior tree
        # that loops turns does not spin while the server comes up.
        deadline = time.monotonic() + max(0.0, float(goal.wait))
        with self._lock:
            while not (self.session is not None and self.session.ready):
                remaining = deadline - time.monotonic()
                if (remaining <= 0.0 or goal_handle.is_cancel_requested or
                        self._shutting_down or not rclpy.ok(context=self.context)):
                    break
                self._turn_changed.wait(min(remaining, 0.2))
        session = self.session
        if session is None or not session.ready:
            result.status = 'not_connected'
            if goal_handle.is_cancel_requested:
                result.status = 'cancelled'
                goal_handle.canceled()
            elif rclpy.ok(context=self.context):
                goal_handle.abort()
            return result

        text = goal.text.strip()
        now = time.monotonic()
        tracker = TurnTracker(now, max(0.0, float(goal.wait)), self.turn_timeout_s,
                              text_mode=bool(text), user_text=text)
        with self._lock:
            if self._turn is not None:
                result.status = 'busy'
                goal_handle.abort()
                return result
            self._turn = tracker
            self.gate.turn_open = not text
        if text:
            session.send_json({'type': 'text_input', 'text': text})
        self._vlog(f'turn started ({"text" if text else f"listening {goal.wait:.1f} s"})')

        outcome = None
        last_state = None
        try:
            with self._lock:
                while True:
                    now = time.monotonic()
                    outcome = tracker.outcome(now)
                    if outcome is not None:
                        break
                    if self._shutting_down or not rclpy.ok(context=self.context):
                        outcome = (False, 'shutdown')
                        break
                    if goal_handle.is_cancel_requested:
                        outcome = (False, 'cancelled')
                        break
                    if tracker.state != last_state:
                        last_state = tracker.state
                        goal_handle.publish_feedback(
                            RemoteDialogueTurn.Feedback(state=tracker.state))
                    self._turn_changed.wait(0.1)
        finally:
            with self._lock:
                self._turn = None
                self.gate.turn_open = False

        success, status = outcome
        result.success = success
        result.status = status
        result.user_text = tracker.user_text
        result.assistant_text = tracker.assistant_text()
        result.language = self.language
        result.turn_id = max(tracker.turn_id, 0)
        self._vlog(f'turn ended: {status} user="{result.user_text}" '
                   f'reply="{result.assistant_text}"')
        if not rclpy.ok(context=self.context):
            return result
        if status == 'cancelled' and goal_handle.is_cancel_requested:
            goal_handle.canceled()
        elif success:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return result
