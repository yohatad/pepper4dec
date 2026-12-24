"""pepper_nav2_odom.launch.py

Nav2 on wheel odometry from a known start pose: a TEST profile for running the
behaviour trees without the lidar or the RealSense, in a small cleared area.

Pepper must be standing on a marked spot whose map pose is given by start_x,
start_y and start_yaw_deg when this starts (or when
/start_pose_localization/reset is called). The odometry is never corrected,
so keep runs short and small.

THERE IS NO OBSTACLE SENSING. The costmaps hold only the map, and there is no
collision monitor or sensor_guard (both need the lidar): the controller drives
/cmd_vel directly. naoqi_driver's bumper stop and its laser/sonar proximity
backstop are the only safety. Clear the area and stay close to the robot.

Nodes started:
    pepper_slam/wheel_odom_tf: /pepper_odom -> odom -> base_footprint.
    pepper_navigation/start_pose_localization: map -> odom at the start pose,
        and /localization/pose for gesture_execution.
    nav2_map_server/map_server: the 2D map as /map.
    controller_server, planner_server, behavior_server, bt_navigator.
    pepper_navigation/tf_nav_relay: /tf without the joint tree, on /tf_nav.
    nav2_lifecycle_manager (lifecycle_manager_navigation).
    rviz2, with rviz:=true.

Launch arguments:
    map (default: <share>/map/pepper_map_20261126_aligned_fixed.yaml)
    start_x, start_y, start_yaw_deg (default: 0, 0, 0): the start spot in the
        map; the default is the map origin, where mapping started.
    rviz (default: "false")
    use_sim_time (default: "false")

Prerequisites:
    naoqi_driver running with publish_wheel_odom_tf false (dec_launch's
    default; wheel_odom_tf here owns odom -> base_footprint).

Usage:
    ros2 launch pepper_navigation pepper_nav2_odom.launch.py
    ros2 launch dec_launch dec_system.launch.py nav_profile:=odom
    ros2 service call /start_pose_localization/reset std_srvs/srv/Trigger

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
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from nav2_common.launch import RewrittenYaml

from pepper_navigation import nav2_nodes


def generate_launch_description():
    pkg_share = get_package_share_directory('pepper_navigation')
    use_sim_time = LaunchConfiguration('use_sim_time')
    rviz = LaunchConfiguration('rviz')

    configured_params = RewrittenYaml(
        source_file=os.path.join(pkg_share, 'config', 'nav2_params_odom.yaml'),
        root_key='',
        param_rewrites={'use_sim_time': use_sim_time},
        convert_types=True)

    start_pose_localization = Node(
        package='pepper_navigation',
        executable='start_pose_localization.py',
        name='start_pose_localization',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'start_x': ParameterValue(LaunchConfiguration('start_x'), value_type=float),
            'start_y': ParameterValue(LaunchConfiguration('start_y'), value_type=float),
            'start_yaw_deg': ParameterValue(
                LaunchConfiguration('start_yaw_deg'), value_type=float),
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument(
            'map',
            default_value=os.path.join(
                pkg_share, 'map', 'pepper_map_20261126_aligned_fixed.yaml'),
            description='2D occupancy grid served as /map.'),
        DeclareLaunchArgument('start_x', default_value='0.0',
                              description='Start spot x in the map (m).'),
        DeclareLaunchArgument('start_y', default_value='0.0',
                              description='Start spot y in the map (m).'),
        DeclareLaunchArgument('start_yaw_deg', default_value='0.0',
                              description='Start heading in the map (deg, 0 = +x).'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument(
            'rviz_config', default_value=os.path.join(pkg_share, 'rviz', 'nav2_odom.rviz')),
        nav2_nodes.wheel_odom_tf(use_sim_time, 'odom', None),
        start_pose_localization,
        nav2_nodes.map_server(use_sim_time, LaunchConfiguration('map')),
        # No collision monitor or sensor_guard: the controller drives /cmd_vel.
        *nav2_nodes.nav2_servers(configured_params, cmd_vel_out='cmd_vel'),
        nav2_nodes.tf_nav_relay(use_sim_time),
        nav2_nodes.rviz(use_sim_time, LaunchConfiguration('rviz_config'), IfCondition(rviz)),
        nav2_nodes.lifecycle_manager(use_sim_time, [
            'map_server',
            'controller_server',
            'planner_server',
            'behavior_server',
            'bt_navigator',
        ]),
    ])
