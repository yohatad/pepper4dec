"""audio_preprocessing.launch.py

Launch the audio_preprocessing node against the package configuration.

Nodes started:
    audio_preprocessing/audio_preprocessing (node: audio_preprocessing)
        Beamforms the four head microphones on /audio, removes the fan and
        mains hum, and publishes one enhanced 16 kHz channel on
        /audio/enhanced.

Configuration:
    config/audio_preprocessing_configuration.yaml

Prerequisites:
    naoqi_driver must be publishing /audio (or a bag replaying it).

Usage:
    ros2 launch audio_preprocessing audio_preprocessing.launch.py

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: November 29, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import os

from ament_index_python.packages import get_package_share_directory
import launch
import launch_ros.actions


def generate_launch_description():
    config = os.path.join(get_package_share_directory('audio_preprocessing'),
                          'config', 'audio_preprocessing_configuration.yaml')
    return launch.LaunchDescription([
        launch_ros.actions.Node(
            package='audio_preprocessing',
            executable='audio_preprocessing',
            name='audio_preprocessing',
            parameters=[config],
            output='screen',
        ),
    ])
