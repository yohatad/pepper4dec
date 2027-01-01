#!/usr/bin/env python3
"""
dec_system.launch.py: top-level launch file for the Pepper4DEC system.

Brings up every dec_system package (each with its own launch file, some of
which nest further launch files for their dependencies, e.g. overt_attention's
launch nests person_detection and face_detection) and then sequences their
lifecycle nodes from `unconfigured` to `active` in dependency order via
nav2_lifecycle_manager.

Launch files included:
    overt_attention/attention_system.launch.py — camera, person and face
        detection, saliency, and the attention controller.
    fast_lio/localization_l2.launch.py — only when enable_navigation is false
        (see Notes); rviz:=false, sensor_tf_scope:=mount.
    animate_behavior, gesture_execution, speech_event, text_to_speech,
        conversation_manager, behavior_controller — each package's own launch
        file, unmodified.
    pepper_navigation/<nav_profile> — the selected Nav2 bringup, only when
        enable_navigation is true; pepper_social_nav/pepper_nav2_social.launch.py
        (with its people tracker) for nav_profile social.

Nodes started:
    nav2_lifecycle_manager/lifecycle_manager (node: lifecycle_manager_dec_system)
        Drives configure -> activate for person_detection, face_detection,
        age_gender_detection (only with age_gender:=true), overt_attention,
        animate_behavior, gesture_action_server, speech_recognition,
        text_to_speech, conversation_manager, and behavior_controller.
        bond_timeout is 0.0 because these nodes do not implement the bond
        protocol nav2's own C++ lifecycle nodes use, and
        the localization nodes are plain rclcpp nodes, so they are
        deliberately absent from the managed list.

Launch arguments:
    enable_navigation (default: "true")
        Bring up pepper_navigation (the Nav2 navigation/localization stack).
    nav_profile (default: "fastloc"; choices: amcl, fastloc, odom, pointloc, social)
        Which Nav2 bringup to use when enable_navigation is true.
        fastloc = fastlio_localization, FAST-LIO with the prior map inside the
        iEKF; pointloc = the Point-LIO equivalent; amcl = AMCL on FAST-LIO
        odom; odom = TEST profile on wheel odometry from a known start pose,
        with no lidar and NO obstacle sensing.
    attention_realsense (default: "true")
        Start the RealSense for person/face detection and overt attention.
        false when they use Pepper's own front camera instead.
    age_gender (default: "false")
        Also start age_gender_detection (on face_detection's camera topic).
        Its estimates are logged to ~/.ros/age_gender/, and behavior_controller
        adapts its speech to them (its GetVisitorProfile node); without them
        Pepper's speech is neutral. With nav_profile social it also estimates
        people who do not look at Pepper (require_mutual_gaze false), whose
        ages the social navigation uses.
    behavior_controller_prefix (default: "")
        Run behavior_controller under a debugger, e.g.
        "gdb -batch -ex run -ex bt --args" to get the stack of a crash.
    tts_engine (default: "", text_to_speech's configuration)
        Voice for this run, e.g. elevenlabs_pepper instead of the configured
        naoqi_ros (Pepper's own voice).
    scenario, environment_knowledge_base (default: "", the configuration's)
        Passed to behavior_controller: which tree, and which environment
        knowledge base.
    conversation_knowledge (default: "upanzi")
        What Pepper answers questions about: "upanzi" (the DEC) or
        "robotics_lab" (the lab tour's robots); conversation_manager's
        knowledge argument.
    record_audio (default: "false")
        Passed to speech_event.launch.py: also record the raw microphones to
        WAV (about 1.4 GB an hour, under ~/.ros/speech_event/).

Configuration:
    None of its own; each included launch file loads its package's YAML.

Usage:
    ros2 launch dec_launch dec_system.launch.py
    ros2 launch dec_launch dec_system.launch.py nav_profile:=amcl
    Social navigation, keeping its distance from people by their age:
        ros2 launch dec_launch dec_system.launch.py nav_profile:=social age_gender:=true
    ros2 launch dec_launch dec_system.launch.py enable_navigation:=false
    Wheel-odometry test of a tour, with Pepper's camera (see
    pepper_nav2_odom.launch.py and behavior_controller's
    testAreaKnowledgeBase.yaml):
        ros2 launch dec_launch dec_system.launch.py nav_profile:=odom attention_realsense:=false \
            scenario:=dec_Tour environment_knowledge_base:=testAreaKnowledgeBase.yaml \
            start_x:=0.62 start_y:=0.02 start_yaw_deg:=0.5

Design notes:
    The absolute `map -> base_footprint` pose (`/localization/pose`, consumed
    by gesture_execution for pointing IK) comes from fast_lio's
    fastlio_localization, which publishes pose AND twist composed into
    base_footprint and applies the map constraint inside the iEKF at scan
    rate rather than as a discrete map->odom correction beside the filter.

    Every `nav_profile` already nests its own localization, so
    it is launched standalone here only when navigation is off -- launching it
    twice would fight over the `map -> odom` transform.

    The localization include is wrapped in a scoped GroupAction because
    IncludeLaunchDescription emits its launch_arguments as
    SetLaunchConfiguration into the current context, so an unscoped
    'rviz': 'false' would leak into the nav profile's own 'rviz' argument.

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
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction,
                            IncludeLaunchDescription, OpaqueFunction)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

# Nav2 bringups selectable via `nav_profile`. See pepper_navigation/README.md
# for the trade-offs.
NAV_PROFILES = {
    # Default. fastlio_localization: the prior map IS the ikd-Tree the iEKF
    # registers against, so the map constrains the estimate at scan rate from
    # inside the filter, with no map->odom correction step to jump.
    'fastloc': 'pepper_nav2_fastloc.launch.py',
    # Same arrangement with Point-LIO carrying the prior map instead.
    'pointloc': 'pepper_nav2_pointloc.launch.py',
    'amcl': 'pepper_nav2_amcl.launch.py',
    # TEST profile: wheel odometry from a known start pose, no lidar, no
    # obstacle sensing (see pepper_nav2_odom.launch.py).
    'odom': 'pepper_nav2_odom.launch.py',
    # fastloc with pepper_social_nav's social costmap layer and social force
    # critic, and its people tracker; age_gender_detection then also
    # estimates the ages of people who do not look at Pepper.
    'social': ('pepper_social_nav', 'pepper_nav2_social.launch.py'),
}


def _include(package, launch_file, **kwargs):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory(package), 'launch', launch_file)
        ),
        **kwargs
    )


def _nav_stack(context, *args, **kwargs):
    """
    Resolve `nav_profile` to a launch file at runtime.

    No membership check needed: the argument's `choices` are generated from
    NAV_PROFILES below, so the two cannot drift apart and launch rejects an
    unknown profile before this ever runs.
    """
    profile = LaunchConfiguration('nav_profile').perform(context)
    package, launch_file = ('pepper_navigation', NAV_PROFILES[profile]) \
        if isinstance(NAV_PROFILES[profile], str) else NAV_PROFILES[profile]
    arguments = {'run_tracker': 'true'} if profile == 'social' else {}
    return [
        _include(package, launch_file, launch_arguments=arguments.items(),
                 condition=IfCondition(LaunchConfiguration('enable_navigation')))
    ]


# The DEC lifecycle nodes, in the order the manager brings them up.
MANAGED_NODES = [
    'person_detection',
    'face_detection',
    'overt_attention',
    'animate_behavior',
    'gesture_action_server',
    'speech_recognition',
    'text_to_speech',
    'conversation_manager',
    'behavior_controller',
]


def _managed_nodes(age_gender):
    """MANAGED_NODES, with age_gender_detection after face_detection if it runs."""
    nodes = list(MANAGED_NODES)
    if age_gender:
        nodes.insert(nodes.index('face_detection') + 1, 'age_gender_detection')
    return nodes


def _lifecycle_manager(context, *args, **kwargs):
    """
    Sequence configure -> activate for the DEC lifecycle nodes.

    bond_timeout is disabled because these nodes don't implement the bond
    protocol used by nav2's C++ lifecycle nodes. The localization nodes are
    plain rclcpp nodes, not lifecycle ones, so they are absent from the list.
    """
    age_gender = LaunchConfiguration('age_gender').perform(context).lower() in (
        'true', '1', 'yes', 'on')
    return [Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_dec_system',
        output='screen',
        parameters=[{
            'autostart': True,
            'bond_timeout': 0.0,
            'node_names': _managed_nodes(age_gender),
        }],
    )]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'enable_navigation',
            default_value='true',
            description='Whether to bring up pepper_navigation '
                        '(Nav2 navigation/localization stack)'
        ),
        DeclareLaunchArgument(
            'nav_profile',
            default_value='fastloc',
            choices=sorted(NAV_PROFILES),
            description='Which Nav2 bringup to use when enable_navigation is '
                        'true. fastloc = fastlio_localization, FAST-LIO with '
                        'the prior map inside the iEKF (the default); '
                        'pointloc = the Point-LIO equivalent; '
                        'amcl = AMCL on FAST-LIO odom; '
                        'social = fastloc with social navigation'
        ),
        DeclareLaunchArgument(
            'record_audio',
            default_value='false',
            description='Also record the raw microphones to WAV '
                        '(speech_event audio_recorder, about 1.4 GB an hour)'
        ),

        DeclareLaunchArgument(
            'attention_realsense',
            default_value='true',
            description="Start the RealSense for perception; false when the "
                        "detectors use Pepper's own camera (naoqi_driver "
                        "use_camera:=true)"
        ),
        DeclareLaunchArgument(
            'age_gender', default_value='false',
            description='Also start age_gender_detection; behavior_controller '
                        'adapts its speech to the estimates'
        ),
        DeclareLaunchArgument(
            'behavior_controller_prefix', default_value='',
            description='Run behavior_controller under a debugger, e.g. '
                        '"gdb -batch -ex run -ex bt --args"'
        ),
        DeclareLaunchArgument(
            'tts_engine', default_value='',
            description='text_to_speech engine for this run, e.g. naoqi_ros '
                        '(empty = its configuration)'
        ),
        DeclareLaunchArgument(
            'conversation_knowledge', default_value='upanzi',
            description="conversation_manager's knowledge: upanzi (the DEC) or "
                        "robotics_lab (the lab tour's robots)"
        ),
        DeclareLaunchArgument(
            'scenario', default_value='',
            description='Behaviour tree for behavior_controller (empty = its configuration)'
        ),
        DeclareLaunchArgument(
            'environment_knowledge_base', default_value='',
            description='Environment knowledge base for behavior_controller '
                        '(empty = its configuration)'
        ),

        # Perception: shared camera + person/face detection + overt attention
        _include('overt_attention', 'attention_system.launch.py',
                 launch_arguments={
                     'launch_realsense': LaunchConfiguration('attention_realsense'),
                     'age_gender': LaunchConfiguration('age_gender'),
                     # Social navigation needs the ages of passers-by too
                     'age_require_mutual_gaze': PythonExpression([
                         "'false' if '", LaunchConfiguration('nav_profile'),
                         "' == 'social' else ''"]),
                     # Body turns go through the collision monitor (/cmd_vel_raw);
                     # the odometry profile has none, nor has no navigation at all
                     'base_turn_cmd_vel_topic': PythonExpression([
                         "'/cmd_vel' if '", LaunchConfiguration('nav_profile'),
                         "' == 'odom' or '", LaunchConfiguration('enable_navigation'),
                         "' == 'false' else '/cmd_vel_raw'"])}.items()),

        # Localization, only when no nav profile is nesting it already.
        # Owns map -> odom and publishes /localization/pose.
        # Scoped GroupAction: IncludeLaunchDescription emits its
        # launch_arguments as SetLaunchConfiguration into the CURRENT context,
        # so an unscoped 'rviz': 'false' would leak into the nav profile's own
        # 'rviz' argument -- same trap pepper_nav2_fastloc.launch.py hit.
        GroupAction([
            _include('fast_lio', 'localization_l2.launch.py',
                     launch_arguments={'rviz': 'false',
                                       'sensor_tf_scope': 'mount'}.items()),
        ], condition=UnlessCondition(LaunchConfiguration('enable_navigation'))),

        # Actuation
        _include('animate_behavior', 'animate_behavior.launch.py'),
        _include('gesture_execution', 'gesture_execution.launch.py'),

        # Speech / dialogue
        _include('speech_event', 'speech_event.launch.py',
                 launch_arguments={
                     'record_audio': LaunchConfiguration('record_audio')}.items()),
        _include('text_to_speech', 'text_to_speech.launch.py',
                 launch_arguments={'tts_engine': LaunchConfiguration('tts_engine')}.items()),
        _include('conversation_manager', 'conversation_manager.launch.py',
                 launch_arguments={
                     'knowledge': LaunchConfiguration('conversation_knowledge')}.items()),

        # Navigation stack (own internal lifecycle manager)
        OpaqueFunction(function=_nav_stack),

        # Top-level behavior orchestration (BT)
        _include('behavior_controller', 'behavior_controller.launch.py',
                 launch_arguments={
                     'launch_prefix': LaunchConfiguration('behavior_controller_prefix'),
                     'scenario': LaunchConfiguration('scenario'),
                     'environment_knowledge_base':
                         LaunchConfiguration('environment_knowledge_base')}.items()),

        # Sequence configure -> activate for the lifecycle nodes above, in
        # dependency order.
        OpaqueFunction(function=_lifecycle_manager),
    ])
