#!/usr/bin/env python3
"""gesture_generator.launch.py

Launch the gesture_generator node with its package configuration.

Nodes started:
    gesture_generator/gesture_generator (node: gesture_generator)
        Co-speech gestures from the speech audio (GenerateGesture service).

Launch arguments:
    autostart (default: "true")
        Configure and activate the node once it starts (it is a lifecycle
        node). "false" when a lifecycle manager brings it up instead.

Configuration:
    config/gesture_generator_configuration.yaml: the model, and how the
    motion is fitted to Pepper (amplitude, smoothing, speed limits).

Prerequisites:
    The node's virtual environment (VENV_GESTURE_GENERATOR in venv_map.sh)
    with PyTorch and the PantoMatrix code; see the package README. A GPU is
    used when there is one.

Usage:
    ros2 launch gesture_generator gesture_generator.launch.py

The node's ROS interface is documented in gesture_generator_application.py.

Author:      Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email:       dec-pepper-tour@andrew.cmu.edu
Date:        January 2, 2027
Version:     v1.0

Copyright (C) 2027 Carnegie Mellon University Africa
This software is provided 'as-is' for research and
educational purposes within the DEC project.
"""

# Standard library
import os

# ROS2
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.events import matches_action
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition


def generate_launch_description() -> LaunchDescription:
    """Start the node; with autostart, configure it and activate it once configured."""
    config = os.path.join(get_package_share_directory('gesture_generator'), 'config',
                          'gesture_generator_configuration.yaml')
    node = LifecycleNode(package='gesture_generator', executable='gesture_generator',
                         name='gesture_generator', namespace='', parameters=[config],
                         output='screen')
    autostart = IfCondition(LaunchConfiguration('autostart'))
    configure = EmitEvent(event=ChangeState(
        lifecycle_node_matcher=matches_action(node),
        transition_id=Transition.TRANSITION_CONFIGURE), condition=autostart)
    # Only configuring -> inactive: inactive is also where a deactivate ends, and
    # activating again then would undo it
    activate = RegisterEventHandler(OnStateTransition(
        target_lifecycle_node=node, start_state='configuring', goal_state='inactive',
        entities=[EmitEvent(event=ChangeState(
            lifecycle_node_matcher=matches_action(node),
            transition_id=Transition.TRANSITION_ACTIVATE))]), condition=autostart)
    return LaunchDescription([
        DeclareLaunchArgument('autostart', default_value='true',
                              description='Configure and activate the node on start'),
        node, activate, configure,
    ])
