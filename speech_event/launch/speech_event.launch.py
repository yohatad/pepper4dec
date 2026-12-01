"""speech_event.launch.py

Launch the speech_event nodes against the shared package configuration.

Nodes started:
    speech_event/speech_event (node: speech_recognition)
        Silero VAD + Whisper (or ElevenLabs) transcription; serves the /speech_recognition
        action and the /speech_event/set_enabled service.
    speech_event/speech_event_localization (node: sound_localization)
        SRP-PHAT sound-source azimuth from the 4-microphone array.
    speech_event/speech_event_recorder (node: audio_recorder)
        Only with record_audio:=true. Records the raw microphone stream to
        WAV, about 1.4 GB an hour at 48 kHz x 4 channels, under
        ~/.ros/speech_event/ by default and for at most max_seconds (1 hour
        in the shipped configuration).

Launch arguments:
    record_audio (default: "false")
        Also start audio_recorder.
    asr_engine (default: "" = the configuration's)
        Speech-to-text for this run: whisper (local) or elevenlabs (ElevenLabs
        Scribe in the cloud; needs ELEVENLABS_API_KEY and network access).

Configuration:
    config/speech_event_configuration.yaml — one block per node, keyed by
    node name (speech_recognition, sound_localization, audio_recorder).

Prerequisites:
    naoqi_driver must be publishing /audio. The speech_recognition
    node loads Whisper on configure and expects a CUDA device unless the
    device parameter is set to "cpu".

Usage:
    ros2 launch speech_event speech_event.launch.py
    ros2 launch speech_event speech_event.launch.py record_audio:=true
    ros2 launch speech_event speech_event.launch.py asr_engine:=elevenlabs

Each node's ROS interface is documented in its application file
(speech_event_application.py, speech_event_localization.py,
speech_event_recorder.py).

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: September 8, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import os
import tempfile

import launch
import launch_ros.actions
import yaml
from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration


ASR_ENGINES = ('whisper', 'elevenlabs')


def asr_engine_parameters(config, engine):
    """speech_recognition's parameter files: config, plus an asr_engine override.

    A node-named YAML entry beats a parameter dict, so the override goes in a
    second YAML. engine "" = the configuration's.
    """
    engine = engine.strip()
    if not engine:
        return [config]
    if engine not in ASR_ENGINES:
        raise RuntimeError('asr_engine must be one of %s, not %r' % (ASR_ENGINES, engine))
    with tempfile.NamedTemporaryFile(
            'w', prefix='speech_recognition_', suffix='.yaml', delete=False) as f:
        yaml.safe_dump({'speech_recognition': {'ros__parameters': {'asr_engine': engine}}}, f)
    return [config, f.name]


def _speech_recognition(context, config):
    return [launch_ros.actions.Node(
        package='speech_event',
        executable='speech_event',
        name='speech_recognition',
        parameters=asr_engine_parameters(
            config, LaunchConfiguration('asr_engine').perform(context)),
        output='screen',
    )]


def generate_launch_description():
    config = os.path.join(
        get_package_share_directory('speech_event'),
        'config',
        'speech_event_configuration.yaml'
    )

    return launch.LaunchDescription([
        DeclareLaunchArgument(
            'record_audio',
            default_value='false',
            description='Also start audio_recorder, which writes the raw '
                        'microphone stream to WAV (about 1.4 GB an hour)'
        ),
        DeclareLaunchArgument(
            'asr_engine',
            default_value='',
            description='Speech-to-text for this run: whisper or elevenlabs '
                        '(empty = the configuration)'
        ),
        OpaqueFunction(function=_speech_recognition, args=[config]),
        launch_ros.actions.Node(
            package='speech_event',
            executable='speech_event_localization',
            name='sound_localization',
            parameters=[config],
            output='screen',
        ),
        launch_ros.actions.Node(
            package='speech_event',
            executable='speech_event_recorder',
            name='audio_recorder',
            parameters=[config],
            output='screen',
            condition=IfCondition(LaunchConfiguration('record_audio')),
        ),
    ])
