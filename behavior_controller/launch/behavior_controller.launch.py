#!/usr/bin/env python3
"""
behavior_controller.launch.py: launch the behavior_controller node with its package configuration.

Nodes started:
    behavior_controller/behavior_controller (node: behavior_controller)
        BehaviorTree.CPP tour-guide mission executor.
    behavior_controller/bt_viewer.py (node: bt_viewer), with viewer:=true
        Live view of the tree in a browser, http://<this machine>:8070.

Launch arguments:
    scenario (default: "", the configuration's scenario_specification)
        Behaviour tree to run, e.g. dec_Tour.
    environment_knowledge_base (default: "", the configuration's)
        Environment knowledge base file in data/, e.g.
        testAreaKnowledgeBase.yaml.
    Both are written to a second parameter file: a node-named entry in the
    configuration YAML would win over a plain parameter override.
    viewer (default: "true")
        Also start bt_viewer: the live, Groot2-style view of the tree at
        http://<this machine>:8070 (viewer_port).
    viewer_port (default: "8070")
    launch_prefix (default: "")
        Run behavior_controller under a debugger, e.g.
        launch_prefix:="gdb -batch -ex run -ex bt --args" prints the stack of a crash.

Configuration:
    config/behavior_controller_configuration.yaml — selects the scenario and
    the culture/environment knowledge bases loaded from data/.

Prerequisites:
    The behavior tree ticks action and service clients across the system
    (animate_behavior, gesture_execution, Nav2, speech_event,
    conversation_manager, text_to_speech, overt_attention). Nodes that are
    not running make the corresponding BT nodes fail rather than block, so
    start this last — dec_system.launch.py sequences it for you.

Usage:
    ros2 launch behavior_controller behavior_controller.launch.py
    ros2 launch behavior_controller behavior_controller.launch.py \
        scenario:=dec_Tour environment_knowledge_base:=testAreaKnowledgeBase.yaml

The node's ROS interface is documented in behavior_controller_application.cpp.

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
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def _node(context, *args, **kwargs):
    """Build the node, with scenario/knowledge-base overrides in a second parameter file."""
    config = os.path.join(
        get_package_share_directory('behavior_controller'),
        'config',
        'behavior_controller_configuration.yaml'
    )
    overrides = {}
    scenario = LaunchConfiguration('scenario').perform(context)
    kb = LaunchConfiguration('environment_knowledge_base').perform(context)
    if scenario:
        overrides['scenario_specification'] = scenario
    if kb:
        overrides['environment_knowledge_base'] = kb
    parameters = [config]
    if overrides:
        # A node-named YAML entry beats a parameter dict, so the overrides go
        # in a YAML of their own, loaded after the configuration.
        with tempfile.NamedTemporaryFile(
                'w', prefix='behavior_controller_', suffix='.yaml', delete=False) as f:
            yaml.safe_dump({'behavior_controller': {'ros__parameters': overrides}}, f)
        parameters.append(f.name)
    return [
        Node(
            package='behavior_controller',
            executable='behavior_controller',
            name='behavior_controller',
            parameters=parameters,
            # TurnTo reads Pepper's pose. /tf_nav is /tf without the joint
            # tree (~4150 transforms/s), as Nav2 and gesture_execution read it.
            remappings=[('/tf', '/tf_nav')],
            output='screen',
            prefix=LaunchConfiguration('launch_prefix').perform(context) or None,
        ),
        Node(
            package='behavior_controller',
            executable='bt_viewer.py',
            name='bt_viewer',
            parameters=[{'port': int(LaunchConfiguration('viewer_port').perform(context))}],
            output='screen',
            condition=IfCondition(LaunchConfiguration('viewer')),
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'scenario', default_value='',
            description='Behaviour tree in data/ (without .xml); empty = the configuration'),
        DeclareLaunchArgument(
            'environment_knowledge_base', default_value='',
            description='Environment knowledge base in data/; empty = the configuration'),
        DeclareLaunchArgument(
            'viewer', default_value='true',
            description='Start bt_viewer, the live view of the tree in a browser'),
        DeclareLaunchArgument('viewer_port', default_value='8070'),
        DeclareLaunchArgument(
            'launch_prefix', default_value='',
            description='Command to run behavior_controller under, e.g. gdb'),
        OpaqueFunction(function=_node),
    ])
