#!/usr/bin/env python3
"""
attention_system.launch.py: bring up the overt attention stack (camera, perception, control).

Nodes started:
    overt_attention/overt_attention_saliency (node: saliency_node)
        Boolean Map Saliency over the camera frames; process_hz is forced to
        1.0 here, overriding the YAML value.
    overt_attention/overt_attention (node: overt_attention)
        Attention controller arbitrating engaged faces, detected faces, and
        saliency peaks into head commands.
    overt_attention/overt_attention_visualization (node: attention_visualization)
        Debug overlay; started only when enable_viz is true.

Launch files included:
    realsense_camera.launch.py — the shared camera feed.
    person_detection.launch.py — tracked persons.
    face_detection.launch.py with launch_camera:=false — faces and mutual
        gaze, reusing the camera started above rather than its own; with
        age_gender:=true also age/gender estimates.

Launch arguments:
    params_file (default: <share>/config/overt_attention_configuration.yaml)
        Parameter file passed to all three overt_attention nodes.
    enable_viz (default: "true")
        Start the visualization node.
    launch_realsense (default: "true")
        Start the RealSense driver. Set false when the detectors use Pepper's
        own front camera (camera: pepper in their configuration), started with
        dec_launch naoqi_driver.launch.py use_camera:=true.
    age_gender (default: "false")
        Passed to face_detection.launch.py: also start age_gender_detection.
    age_require_mutual_gaze (default: "", the configuration's)
        Passed to face_detection.launch.py: "false" also estimates the ages of
        people who do not look at Pepper (social navigation).
    base_turn_cmd_vel_topic (default: "/cmd_vel_raw")
        Where overt_attention sends its body turns. /cmd_vel when no collision
        monitor forwards /cmd_vel_raw (Nav2's odometry profile, no navigation).

Configuration:
    config/overt_attention_configuration.yaml — a shared wildcard block plus
    per-node blocks for saliency_node and overt_attention.

Prerequisites:
    A RealSense camera on USB; naoqi_driver for the head commands published
    on /joint_angles.

Usage:
    ros2 launch overt_attention attention_system.launch.py enable_viz:=false

Each node's ROS interface is documented in overt_attention_application.cpp.

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: September 8, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition
from ament_index_python.packages import get_package_share_directory
import os
import tempfile

import yaml


def _attention_controller(context, *args, **kwargs):
    """
    Start the attention controller, with base_turn_cmd_vel_topic in a second parameter file.

    A node-named entry in the configuration beats a parameter dict, so the
    override goes in a YAML of its own, loaded after the configuration.
    """
    params_file = LaunchConfiguration('params_file').perform(context)
    topic = LaunchConfiguration('base_turn_cmd_vel_topic').perform(context)
    with tempfile.NamedTemporaryFile(
            'w', prefix='overt_attention_', suffix='.yaml', delete=False) as f:
        yaml.safe_dump(
            {'overt_attention': {'ros__parameters': {'base_turn_cmd_vel_topic': topic}}}, f)
    return [Node(
        package='overt_attention',
        executable='overt_attention',
        name='overt_attention',
        parameters=[params_file, f.name],
        output='screen'
    )]


def generate_launch_description():
    pkg_dir = get_package_share_directory('overt_attention')
    params_file = os.path.join(pkg_dir, 'config', 'overt_attention_configuration.yaml')

    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=params_file,
            description='Path to parameters file'
        ),

        DeclareLaunchArgument(
            'enable_viz',
            default_value='true',
            description='Enable visualization'
        ),

        DeclareLaunchArgument(
            'age_gender',
            default_value='false',
            description='Also start age_gender_detection (face_detection.launch.py)'
        ),

        DeclareLaunchArgument(
            'age_require_mutual_gaze',
            default_value='',
            description="age_gender_detection's require_mutual_gaze (empty = its "
                        "configuration)"
        ),

        DeclareLaunchArgument(
            'base_turn_cmd_vel_topic',
            default_value='/cmd_vel_raw',
            description="Where overt_attention sends its body turns: /cmd_vel_raw (through "
                        "Nav2's collision monitor), or /cmd_vel when no collision monitor runs"
        ),

        DeclareLaunchArgument(
            'launch_realsense',
            default_value='true',
            description='Start the RealSense driver. false when the detectors use '
                        "Pepper's own camera (camera: pepper in their configuration), "
                        "started with naoqi_driver's use_camera:=true"
        ),

        # Shared camera feed for person/face detection and attention
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(pkg_dir, 'launch', 'realsense_camera.launch.py')
            ),
            condition=IfCondition(LaunchConfiguration('launch_realsense'))
        ),

        # Person detection (nested dependency; camera feed shared from above)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(
                    get_package_share_directory('person_detection'),
                    'launch', 'person_detection.launch.py'
                )
            )
        ),

        # Face detection (nested dependency, requires person detection)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(
                    get_package_share_directory('face_detection'),
                    'launch', 'face_detection.launch.py'
                )
            ),
            launch_arguments={
                'launch_camera': 'false',
                'age_gender': LaunchConfiguration('age_gender'),
                'age_require_mutual_gaze': LaunchConfiguration('age_require_mutual_gaze'),
            }.items()
        ),

        # Saliency node
        Node(
            package='overt_attention',
            executable='overt_attention_saliency',
            name='saliency_node',
            parameters=[
                LaunchConfiguration('params_file'),
                {'process_hz': 1.0}
            ],
            output='screen'
        ),

        # Attention controller
        OpaqueFunction(function=_attention_controller),

        # Visualization
        Node(
            package='overt_attention',
            executable='overt_attention_visualization',
            name='attention_visualization',
            parameters=[LaunchConfiguration('params_file')],
            output='screen',
            condition=IfCondition(LaunchConfiguration('enable_viz'))
        ),
    ])
