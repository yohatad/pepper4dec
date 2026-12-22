"""
pepper_nav2_social.launch.py: Nav2 with the CSSR-Nav social layer and critic.

pepper_navigation's fastloc profile (pepper_nav2_fastloc.launch.py), with its
Nav2 parameters extended by pepper_social_nav.social_params: social_layer in
both costmaps and SocialForceCritic in the MPPI controller
(config/nav2_social_overlay.yaml). Every argument of the fastloc launch works
here too (map, rviz, collision_monitor, ...).

The layer and the critic read /people_tracker/bystanders: start the tracker
here (run_tracker:=true) or with perception_offboard.launch.py.

Arguments:
    norm_personal_space (default: "true")
        Personal space around people (D1.2 3-1).
    norm_elder_zone (default: "true")
        Wider space for older people, and a zone ahead of them (D1.2 2-27).
    social_force (default: "true")
        The social force critic in MPPI.
    run_tracker (default: "false")
        Start people_tracker here (config/people_tracker.yaml).

Usage:
    ros2 launch pepper_social_nav pepper_nav2_social.launch.py
    ros2 launch pepper_social_nav pepper_nav2_social.launch.py norm_elder_zone:=false

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: December 22, 2026
Version: v1.0

Copyright (C) 2026 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from pepper_social_nav.social_params import SWITCHES, social_params


def _navigation(context):
    nav_share = get_package_share_directory('pepper_navigation')
    switches = {name: LaunchConfiguration(name).perform(context).lower() == 'true'
                for name in SWITCHES}
    params = social_params(
        os.path.join(nav_share, 'config', 'nav2_params_fastloc.yaml'), switches=switches)
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(nav_share, 'launch', 'pepper_nav2_fastloc.launch.py')),
        launch_arguments={'params_file': params}.items())]


def generate_launch_description():
    """Fastloc Nav2 with the social additions, and optionally the tracker."""
    social_share = get_package_share_directory('pepper_social_nav')
    return LaunchDescription([
        DeclareLaunchArgument('norm_personal_space', default_value='true',
                              description='Personal space around people (D1.2 3-1).'),
        DeclareLaunchArgument('norm_elder_zone', default_value='true',
                              description='More space for older people and a zone '
                                          'ahead of them (D1.2 2-27).'),
        DeclareLaunchArgument('social_force', default_value='true',
                              description='The social force critic in MPPI.'),
        DeclareLaunchArgument('run_tracker', default_value='false',
                              description='Start people_tracker here.'),
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='Use the /clock topic.'),
        OpaqueFunction(function=_navigation),
        Node(
            package='pepper_social_nav', executable='people_tracker',
            name='people_tracker', output='screen',
            parameters=[os.path.join(social_share, 'config', 'people_tracker.yaml'),
                        {'use_sim_time': LaunchConfiguration('use_sim_time')}],
            condition=IfCondition(LaunchConfiguration('run_tracker'))),
    ])
