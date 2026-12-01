"""
asr_cm_pipeline.launch.py: launch the ASR -> ConversationManager -> speech pipeline.

The reply is spoken by Pepper's own NAOqi voice (SpeechWithFeedback), or with
tts:=text_to_speech by the text_to_speech node (ElevenLabs or Kokoro), for
languages NAOqi cannot speak, e.g. Amharic with ElevenLabs eleven_v4.

Nodes started:
    speech_event/speech_event (node: speech_recognition)
        Microphone capture, VAD, and ASR; publishes
        /speech_event/vad_speech_prob and serves /speech_recognition.
    conversation_manager/conversation_manager (node: conversation_manager)
        RAG + LLM; serves the /conversation_manager action. Gets its package
        YAML, then the collection_name/verbose_mode launch overrides.
    text_to_speech/text_to_speech (node: text_to_speech), tts:=text_to_speech only
        Speaks the replies (/text_to_speech), with its package YAML's engine
        or tts_engine. Started through text_to_speech.launch.py.
    behavior_controller/behavior_controller (node: behavior_controller)
        BehaviorTree.CPP executor running asr_cm_tts_pipeline.xml (NAOqi
        voice) or asr_cm_text_to_speech_pipeline.xml (tts:=text_to_speech).
        Gets its package YAML, with scenario_specification forced to it.
    nav2_lifecycle_manager/lifecycle_manager (node:
    lifecycle_manager_asr_cm_pipeline)
        Drives configure -> activate for the lifecycle nodes above, in that
        order. Without it they stay UNCONFIGURED and the pipeline does
        nothing.

Launch arguments:
    collection_name (default: "upanzi_knowledge")
        ChromaDB collection used by conversation_manager.
    verbose_mode (default: "false")
        Verbose logging on conversation_manager. behavior_controller, which
        also declares verbose_mode, reads it from its own config file.
    tts (default: "naoqi")
        Who speaks the replies: "naoqi" (Pepper's voice, SpeechWithFeedback)
        or "text_to_speech" (the text_to_speech node).
    tts_engine (default: "" = text_to_speech's configured engine)
        tts:=text_to_speech only: elevenlabs_pepper, kokoro_pepper, ...
    asr_engine (default: "" = speech_event's configured engine)
        speech_event's speech-to-text: "whisper" (local) or "elevenlabs"
        (ElevenLabs Scribe in the cloud; finds the language itself when the
        configured language is "" or "auto").

Configuration:
    Each node is given its package config YAML as parameters (the nodes do
    not read the files themselves; without it they run on code defaults,
    e.g. a localhost LLM and the lab_tour scenario).

Prerequisites (start separately before this launch):
    ros2 launch dec_launch naoqi_driver.launch.py nao_ip:=<PEPPER_IP>
    That wrapper turns the microphones on (/audio, which speech_event needs);
    naoqi_driver's own launch leaves audio off. SpeechWithFeedback connects to
    /naoqi_driver/speech_with_feedback, which naoqi_driver serves.

    tts:=text_to_speech with an ElevenLabs engine, and asr_engine:=elevenlabs,
    need ELEVENLABS_API_KEY.

Usage:
    ros2 launch dec_launch asr_cm_pipeline.launch.py
    ros2 launch dec_launch asr_cm_pipeline.launch.py verbose_mode:=true
    ros2 launch dec_launch asr_cm_pipeline.launch.py tts:=text_to_speech
    ros2 launch dec_launch asr_cm_pipeline.launch.py tts:=text_to_speech asr_engine:=elevenlabs

Each node's ROS interface is documented in its application file.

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

import yaml
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, LogInfo,
                            OpaqueFunction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

TTS_CHOICES = ('naoqi', 'text_to_speech')
ASR_ENGINES = ('whisper', 'elevenlabs')


def generate_launch_description():

    # ── Launch arguments ──────────────────────────────────────────────────────

    declare_collection_name = DeclareLaunchArgument(
        'collection_name',
        default_value='upanzi_knowledge',
        description='ChromaDB collection name used by conversation_manager'
    )

    declare_verbose = DeclareLaunchArgument(
        'verbose_mode',
        default_value='false',
        description='Enable verbose logging on conversation_manager; '
                    'behavior_controller takes verbose_mode from its own config'
    )

    # ── Package share directories ─────────────────────────────────────────────

    speech_event_share = get_package_share_directory('speech_event')
    conversation_manager_share = get_package_share_directory('conversation_manager')
    behavior_controller_share = get_package_share_directory('behavior_controller')

    # ── Config file paths ─────────────────────────────────────────────────────

    # speech_event uses a ROS2-format params file — pass via parameters=
    speech_event_config = os.path.join(
        speech_event_share, 'config', 'speech_event_configuration.yaml')

    conversation_manager_config = os.path.join(
        conversation_manager_share, 'config',
        'conversation_manager_configuration.yaml')

    behavior_controller_config = os.path.join(
        behavior_controller_share, 'config',
        'behavior_controller_configuration.yaml')

    # ── Node definitions ──────────────────────────────────────────────────────

    # 1. Speech event — microphone, VAD, ASR
    #    The node name MUST be speech_recognition: that is the key
    #    speech_event_configuration.yaml stores its parameters under, and ROS2
    #    matches parameter blocks by node name. Naming it anything else leaves
    #    the node running entirely on its code defaults.
    #    It declares no 'verbose_mode' parameter, so that argument is not
    #    passed here.
    #    Built in _speech_event_node, for the asr_engine override.

    # 2. Conversation manager — package YAML, then the launch overrides
    conversation_manager_node = Node(
        package='conversation_manager',
        executable='conversation_manager',
        name='conversation_manager',
        output='screen',
        parameters=[conversation_manager_config, {
            'collection_name': LaunchConfiguration('collection_name'),
            'verbose_mode':    LaunchConfiguration('verbose_mode'),
        }],
    )

    declare_tts = DeclareLaunchArgument(
        'tts',
        default_value='naoqi',
        description='Who speaks the replies: naoqi (Pepper\'s voice) or '
                    'text_to_speech (the text_to_speech node: ElevenLabs, Kokoro)'
    )

    declare_tts_engine = DeclareLaunchArgument(
        'tts_engine',
        default_value='',
        description='tts:=text_to_speech only: the text_to_speech engine; '
                    'empty = its configuration\'s'
    )

    declare_asr_engine = DeclareLaunchArgument(
        'asr_engine',
        default_value='',
        description='speech_event\'s speech-to-text: whisper (local) or '
                    'elevenlabs (cloud; needs ELEVENLABS_API_KEY); empty = its configuration\'s'
    )

    return LaunchDescription([
        declare_collection_name,
        declare_verbose,
        declare_tts,
        declare_tts_engine,
        declare_asr_engine,

        LogInfo(msg='[asr_cm_pipeline] Starting speech_event...'),
        OpaqueFunction(function=_speech_event_node, args=[speech_event_config]),

        LogInfo(msg='[asr_cm_pipeline] Starting conversation_manager...'),
        conversation_manager_node,

        OpaqueFunction(function=_speech_and_behavior,
                       args=[behavior_controller_config]),
    ])


def _speech_event_node(context, speech_event_config):
    # speech_event (node speech_recognition), with the asr_engine override.
    # A node-named YAML entry beats a parameter dict, so the override goes in
    # a second YAML, as speech_event.launch.py does it.
    parameters = [speech_event_config]
    engine = LaunchConfiguration('asr_engine').perform(context).strip()
    if engine:
        if engine not in ASR_ENGINES:
            raise RuntimeError('asr_engine must be one of %s, not %r' % (ASR_ENGINES, engine))
        with tempfile.NamedTemporaryFile(
                'w', prefix='speech_recognition_', suffix='.yaml', delete=False) as f:
            yaml.safe_dump(
                {'speech_recognition': {'ros__parameters': {'asr_engine': engine}}}, f)
        parameters.append(f.name)
    return [Node(
        package='speech_event',
        executable='speech_event',
        name='speech_recognition',
        output='screen',
        parameters=parameters,
    )]


def _speech_and_behavior(context, behavior_controller_config):
    """Who speaks (tts), the matching tree, and the lifecycle manager."""
    tts = LaunchConfiguration('tts').perform(context).strip()
    if tts not in TTS_CHOICES:
        raise RuntimeError('tts must be one of %s, not %r' % (TTS_CHOICES, tts))
    actions = []
    managed = ['speech_recognition', 'conversation_manager']

    if tts == 'text_to_speech':
        # Its own launch file: its configuration, and the tts_engine override
        # done the way its parameters need (a second YAML).
        actions += [
            LogInfo(msg='[asr_cm_pipeline] Starting text_to_speech...'),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(
                    get_package_share_directory('text_to_speech'), 'launch',
                    'text_to_speech.launch.py')),
                launch_arguments={
                    'tts_engine': LaunchConfiguration('tts_engine'),
                }.items()),
        ]
        managed.append('text_to_speech')
        scenario = 'asr_cm_text_to_speech_pipeline'
    else:
        # SpeechWithFeedback connects to /naoqi_driver/speech_with_feedback,
        # which is served by naoqi_driver (started separately).
        scenario = 'asr_cm_tts_pipeline'

    # 3. Behavior controller — package YAML, scenario pinned to this pipeline
    behavior_controller_node = Node(
        package='behavior_controller',
        executable='behavior_controller',
        name='behavior_controller',
        output='screen',
        parameters=[behavior_controller_config, {
            'scenario_specification': scenario,
        }],
    )

    # ── Launch description ────────────────────────────────────────────────────

    # All the nodes above are lifecycle nodes: they come up UNCONFIGURED and
    # do nothing until something drives them to active. dec_system.launch.py
    # uses nav2_lifecycle_manager for this; without one here the pipeline
    # launched cleanly and then sat idle. bond_timeout is 0.0 because these
    # nodes do not implement the bond protocol nav2's own C++ nodes use.
    lifecycle_manager_node = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_asr_cm_pipeline',
        output='screen',
        parameters=[{
            'autostart': True,
            'bond_timeout': 0.0,
            'node_names': managed + ['behavior_controller'],
        }],
    )

    return actions + [
        LogInfo(msg=f'[asr_cm_pipeline] Starting behavior_controller ({scenario}.xml)...'),
        behavior_controller_node,

        LogInfo(msg='[asr_cm_pipeline] Starting lifecycle manager (configure -> activate)...'),
        lifecycle_manager_node,
    ]
