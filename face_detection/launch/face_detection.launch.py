#!/usr/bin/env python3

"""
face_detection.launch.py: launch the face_detection node, optionally with its camera driver.

Nodes started:
    face_detection/face_detection (node: face_detection)
        YOLO face detection plus SixDRepNet head pose and mutual gaze.
    face_detection/age_gender_detection (node: age_gender_detection)
        Only when age_gender is true: MiVOLO age/gender estimates of people
        looking at Pepper, on face_detection's camera topic, published and
        logged (see age_gender_detection_configuration.yaml).
    naoqi_driver/naoqi_driver_node or realsense2_camera/realsense2_camera_node
        Only when launch_camera is true. Which one starts is read from the
        camera parameter in the YAML config, not from a launch argument.

Launch arguments:
    age_gender (default: "false")
        Also start age_gender_detection. Its image topic and use_compressed
        follow face_detection's camera and use_compressed.
    age_require_mutual_gaze (default: "", the configuration's)
        age_gender_detection's require_mutual_gaze: "false" also estimates
        people who do not look at Pepper, for social navigation.
    launch_camera (default: "false")
        Start the camera driver as well. Leave false when the frames come
        from a ROS2 bag or from another launch file.
    qi_url (default: "tcp://172.29.111.230:9559")
    roscore_ip (default: "127.0.0.1")
    network_interface (default: "wlp0s20f3")
        Passed to naoqi_driver_node when launch_camera is true and
        camera == "pepper".

Configuration:
    config/face_detection_configuration.yaml — read twice: passed to the node
    as parameters, and parsed here to decide which camera driver to start
    and which camera topic age_gender_detection reads.
    config/age_gender_detection_configuration.yaml — age_gender_detection's
    parameters, when age_gender is true.

Prerequisites:
    With launch_camera false, /camera/color/image_raw_custom and the matching
    depth topic must already be published. The naoqi_driver branch defaults its
    qi-url / roscore_ip / network_interface to this robot; override them via the
    qi_url, roscore_ip, and network_interface launch arguments for a different
    robot or network.

Usage:
    ros2 launch face_detection face_detection.launch.py launch_camera:=true
    ros2 launch face_detection face_detection.launch.py age_gender:=true

The node's ROS interface is documented in face_detection_application.cpp.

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
from launch.actions import OpaqueFunction
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
import yaml
import os
from ament_index_python.packages import get_package_share_directory


def _truthy(value):
    return value.lower() in ['true', '1', 'yes', 'on']


def _age_gender_camera(node_params):
    """
    Return (image_topic, use_compressed) for age_gender_detection.

    The same rules as face_detection's own (dec_common CameraLifecycleNode):
    realsense and video read the RealSense colour topic, pepper the front
    camera, from data/pepper_topics.yaml; only the RealSense has compressed
    images.
    """
    camera = node_params.get("camera", "pepper")
    topics_file = os.path.join(
        get_package_share_directory("face_detection"), "data", "pepper_topics.yaml")
    with open(topics_file, "r") as f:
        topics = yaml.safe_load(f)
    if camera in ("realsense", "video"):
        topic = topics["RealSenseCameraRGB"]
    elif camera == "pepper":
        topic = topics["PepperFrontCamera"]
    else:
        raise ValueError(f"face_detection camera '{camera}' is not realsense, video or pepper")
    compressed = bool(node_params.get("use_compressed", False)) and camera == "realsense"
    return topic, compressed


def launch_setup(context, *args, **kwargs):
    # Get launch argument value
    launch_camera = LaunchConfiguration('launch_camera').perform(context)
    launch_camera_bool = _truthy(launch_camera)

    # Load the camera type from the YAML file
    config_file = os.path.join(
        get_package_share_directory("face_detection"),
        "config", "face_detection_configuration.yaml"
    )
    with open(config_file, "r") as f:
        params = yaml.safe_load(f)

    node_params = params.get("face_detection", {}).get("ros__parameters", {})
    camera_value = node_params.get("camera", "pepper")  # default fallback

    qi_url = LaunchConfiguration('qi_url').perform(context)
    roscore_ip = LaunchConfiguration('roscore_ip').perform(context)
    network_interface = LaunchConfiguration('network_interface').perform(context)

    actions = []

    # Only launch camera if launch_camera argument is true
    if launch_camera_bool:
        if camera_value == "pepper":
            actions.append(
                Node(
                    package="naoqi_driver",
                    executable="naoqi_driver_node",
                    namespace="naoqi_driver",
                    arguments=[
                        "--qi-url=" + qi_url,
                        "--roscore_ip=" + roscore_ip,
                        "--network_interface=" + network_interface,
                        "--namespace=naoqi_driver",
                    ],
                    output="screen",
                )
            )
        elif camera_value == "realsense":
            actions.append(
                Node(
                    package="realsense2_camera",
                    executable="realsense2_camera_node",
                    namespace="",
                    parameters=[{
                        "camera_name": "",
                        "rgb_camera.color_profile": "640x480x15",
                        "depth_module.depth_profile": "640x480x15",
                        "align_depth.enable": True,
                        "enable_sync": True,
                        "enable_infra1": False,
                        "enable_infra2": False,
                        "enable_accel": True,
                        "enable_gyro": True,
                        "publish_tf": True,

                        # Set QoS to BEST_EFFORT
                        'qos_overrides./camera.aligned_depth_to_color.image_raw'
                        '.publisher.reliability': 'best_effort',
                        'qos_overrides./camera.color.image_raw.publisher.reliability':
                        'best_effort',
                        'qos_overrides./camera.depth.image_rect_raw.publisher.reliability':
                        'best_effort',
                    }],
                    output="screen",
                )
            )
    else:
        # Log that camera launch is skipped
        print("Camera launch is disabled (launch_camera=false). "
              "Assuming topics are available from ROS2 bag or other source.")

    # Add face detection node
    actions.append(
        Node(
            package="face_detection",
            executable="face_detection",
            name="face_detection",
            output="screen",
            parameters=[config_file],
        )
    )

    if _truthy(LaunchConfiguration('age_gender').perform(context)):
        image_topic, use_compressed = _age_gender_camera(node_params)
        overrides = {"image_topic": image_topic, "use_compressed": use_compressed}
        mutual_gaze = LaunchConfiguration('age_require_mutual_gaze', default='').perform(context)
        if mutual_gaze:
            overrides["require_mutual_gaze"] = _truthy(mutual_gaze)
        actions.append(
            Node(
                package="face_detection",
                executable="age_gender_detection",
                name="age_gender_detection",
                output="screen",
                parameters=[
                    os.path.join(get_package_share_directory("face_detection"),
                                 "config", "age_gender_detection_configuration.yaml"),
                    overrides,
                ],
            )
        )

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'age_gender',
            default_value='false',
            description="Also start age_gender_detection on face_detection's camera topic"
        ),
        DeclareLaunchArgument(
            'age_require_mutual_gaze',
            default_value='',
            description="age_gender_detection's require_mutual_gaze (empty = its "
                        "configuration); false for social navigation"
        ),
        DeclareLaunchArgument(
            'launch_camera',
            default_value='false',
            description='Whether to launch the camera driver (set to false when using ROS2 bags)'
        ),
        DeclareLaunchArgument(
            'qi_url',
            default_value='tcp://172.29.111.230:9559',
            description='Pepper NAOqi URL (naoqi_driver branch, launch_camera=true)'
        ),
        DeclareLaunchArgument(
            'roscore_ip',
            default_value='127.0.0.1',
            description='ROS core IP passed to naoqi_driver_node'
        ),
        DeclareLaunchArgument(
            'network_interface',
            default_value='wlp0s20f3',
            description='Network interface passed to naoqi_driver_node'
        ),
        OpaqueFunction(function=launch_setup)
    ])
