#!/usr/bin/env python3
"""conversation_manager.launch.py

Launch the conversation_manager node with its package configuration.

Nodes started:
    conversation_manager/conversation_manager (node: conversation_manager)
        Retrieval-augmented dialogue action server over the Upanzi knowledge
        base.

Launch arguments:
    knowledge (default: "upanzi")
        What Pepper answers questions about: "upanzi" (the Upanzi Network,
        the DEC) or "robotics_lab" (the Robotics and AI Lab's robots,
        config/conversation_manager_robotics_lab.yaml on top).

Configuration:
    config/conversation_manager_configuration.yaml — collection name, LLM and
    embedding models, and retrieval settings.

Prerequisites:
    An OpenAI-compatible LLM endpoint must be reachable at llm_base_url, and
    LLM_API_KEY must be exported in the environment (it is deliberately not a
    ROS parameter). The ChromaDB collection is built on first configure from
    the knowledge-base JSON in data/.

Usage:
    ros2 launch conversation_manager conversation_manager.launch.py
    ros2 launch conversation_manager conversation_manager.launch.py knowledge:=robotics_lab

The node's ROS interface is documented in conversation_manager_application.py.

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

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

KNOWLEDGE = {'upanzi': [], 'robotics_lab': ['conversation_manager_robotics_lab.yaml']}


def _node(context):
    """The node, with the configuration of the chosen knowledge on top."""
    knowledge = LaunchConfiguration('knowledge').perform(context)
    if knowledge not in KNOWLEDGE:
        raise RuntimeError(f"knowledge:={knowledge}: one of {', '.join(KNOWLEDGE)}")
    config_dir = os.path.join(get_package_share_directory('conversation_manager'), 'config')
    configs = [os.path.join(config_dir, f) for f in
               ['conversation_manager_configuration.yaml'] + KNOWLEDGE[knowledge]]
    return [Node(
        package='conversation_manager',
        executable='conversation_manager',
        name='conversation_manager',
        parameters=configs,
        output='screen',
    )]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'knowledge', default_value='upanzi', choices=sorted(KNOWLEDGE),
            description='What Pepper answers questions about'),
        OpaqueFunction(function=_node),
    ])
