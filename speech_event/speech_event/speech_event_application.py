#!/home/yoha/sound/bin/python3

"""speech_event_application.py

Entry point for the speech_recognition lifecycle node.
Running this module starts SpeechRecognitionNode and spins it on a
multi-threaded executor until shutdown.

The speech_recognition node performs voice-activity detection (Silero VAD) and
speech-to-text transcription (Whisper) on audio from the robot's microphone.
Depending on the `action_server` parameter, it either runs continuously and
publishes transcripts to a topic, or gates audio processing behind an ASR
action server that returns a transcript per goal.

Subscribers:
    /audio (naoqi_bridge_msgs/AudioBuffer)
        Raw multi-channel microphone audio (topic name set by the
        `microphone_topic` parameter).

Publishers:
    /speech_event/vad_speech_prob (std_msgs/Float32)
        Per-chunk Silero VAD speech probability.
    /speech_event/text (std_msgs/String)
        Transcribed speech segments (standalone/non-action-server mode).

Services:
    /speech_event/set_enabled (std_srvs/SetBool)
        Enable or disable audio processing (e.g. mute mic during TTS).

Actions:
    /speech_recognition (dec_interfaces/SpeechRecognition)
        Waits for speech onset and returns the transcription once the
        speaker finishes (only created when `action_server` is true).

Parameters (code defaults; overridden by speech_event_configuration.yaml):
    microphone_topic (string, default: "/audio")
    sample_rate (int, default: 16000)
    input_sample_rate (int, default: 48000)
    device (string, default: "cuda")
    compute_type (string, default: "float16")
    language (string, default: "en")
    whisper_model_id (string, default: "deepdml/faster-whisper-large-v3-turbo-ct2")
    speech_threshold (double, default: 0.7)
    neg_threshold (double, default: 0.35)
    min_silence_duration_ms (int, default: 300)
    max_speech_duration_s (double, default: 10.0)
    min_speech_duration (double, default: 0.3)
    pre_speech_buffer_ms (int, default: 200)
    intensity_threshold (double, default: 0.001)
    transcription_timeout_s (double, default: 5.0)
    audio_gap_timeout_s (double, default: 1.0)
    action_server (bool, default: true)
    vad_always_active (bool, default: false)
    front_end_enabled (bool, default: true)
    beamformer (string, default: "superdirective")
    look_azimuth_deg (double, default: 0.0)
    min_white_noise_gain_db (double, default: -10.0)
    postfilter_enabled (bool, default: false)
    postfilter_gain_floor_db (double, default: -12.0)
    hum_removal_enabled (bool, default: true)
    hum_highpass_hz (double, default: 70.0)
    hum_max_frequency_hz (double, default: 7500.0)
    hum_min_prominence_db (double, default: 10.0)
    hum_notch_bandwidth_hz (double, default: 4.0)
    hum_max_lines (int, default: 20)
    hum_frequencies_hz (string, default: "")
    save_utterances_dir (string, default: "" = off): save every utterance
        passed to Whisper there, as utterance_<date-time>.wav (16 kHz,
        16-bit, mono) with its transcript in a .txt

Lifecycle:
    configure  -> load Silero VAD and Whisper models, create the front end,
                  set up buffers, and create publishers, the set_enabled
                  service, and the action server (only if `action_server`)
    activate   -> activate publishers and subscribe to the microphone topic
    deactivate -> unsubscribe from the microphone topic and deactivate publishers
    cleanup    -> destroy publishers, service, action server, and release models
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

import rclpy
import rclpy.logging
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from .speech_event_implementation import SpeechRecognitionNode


def main(args=None):
    """Initialize and run the speech event node."""
    rclpy_inited = False
    node = None
    executor = None
    try:
        # Ctrl+C raises KeyboardInterrupt here instead of going through rclpy's
        # signal handler, which shuts the context down first: every log line
        # and cleanup step after that failed with "Failed to publish log
        # message to rosout: publisher's context is invalid".
        rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
        rclpy_inited = True

        node_name = "speech_recognition"
        software_version = "v1.0"

        node = SpeechRecognitionNode()
        node.get_logger().info(
            f"{node_name} {software_version}\n"
            "\t\t\t    This program comes with ABSOLUTELY NO WARRANTY."
        )
        node.get_logger().info(f"{node_name}: startup.")

        executor = MultiThreadedExecutor()
        executor.add_node(node)
        # Wake every 0.2 s: Python only sees Ctrl+C between waits.
        while rclpy.ok():
            executor.spin_once(timeout_sec=0.2)

    except (KeyboardInterrupt, ExternalShutdownException):
        # A /speech_recognition goal still waiting for speech runs on an
        # executor thread: let it abort (and tell its client) while the
        # context is still valid, instead of returning with no state after.
        if node is not None:
            node.stop_for_shutdown()

    except Exception as e:
        # If node exists, use its logger; else fall back to a standalone ROS logger
        try:
            node.get_logger().error(f"Unhandled exception: {e}")
        except Exception:
            rclpy.logging.get_logger("speech_recognition").error(f"Unhandled exception: {e}")

    finally:
        if executor is not None:
            executor.shutdown(timeout_sec=1.0)
        if node is not None:
            node.destroy_node()
        if rclpy_inited:
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()
