#!/usr/bin/env python3
"""
face_detection.launch.py's age_gender option.

age_gender_detection must read the camera face_detection reads, by the same
rules as dec_common's CameraLifecycleNode, and start only when asked.

Run via: colcon test --packages-select face_detection

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Date: December 21, 2026
Version: v1.0

Copyright (C) 2026 Carnegie Mellon University Africa
"""

import importlib.util
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node
import pytest
import yaml


def _launch_module():
    path = os.path.join(get_package_share_directory('face_detection'),
                        'launch', 'face_detection.launch.py')
    spec = importlib.util.spec_from_file_location('face_detection_launch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LAUNCH = _launch_module()
TOPICS = yaml.safe_load(open(os.path.join(
    get_package_share_directory('face_detection'), 'data', 'pepper_topics.yaml')))


@pytest.mark.parametrize('camera, use_compressed, topic, compressed', [
    ('realsense', False, TOPICS['RealSenseCameraRGB'], False),
    ('realsense', True, TOPICS['RealSenseCameraRGB'], True),
    ('video', True, TOPICS['RealSenseCameraRGB'], False),
    ('pepper', False, TOPICS['PepperFrontCamera'], False),
    # Pepper's camera has no compressed stream; face_detection falls back too.
    ('pepper', True, TOPICS['PepperFrontCamera'], False),
])
def test_camera_follows_face_detection(camera, use_compressed, topic, compressed):
    params = {'camera': camera, 'use_compressed': use_compressed}
    assert LAUNCH._age_gender_camera(params) == (topic, compressed)


def test_unknown_camera_is_refused():
    with pytest.raises(ValueError):
        LAUNCH._age_gender_camera({'camera': 'webcam'})


def test_option_defaults_to_off():
    args = {a.name: a.default_value[0].text
            for a in LAUNCH.generate_launch_description().entities
            if isinstance(a, DeclareLaunchArgument)}
    assert args['age_gender'] == 'false'


def _nodes(age_gender, **more):
    context = LaunchContext()
    context.launch_configurations.update({
        'launch_camera': 'false', 'qi_url': '', 'roscore_ip': '',
        'network_interface': '', 'age_gender': age_gender, **more})
    return [a for a in LAUNCH.launch_setup(context) if isinstance(a, Node)]


def _overrides(node):
    """Return the override dict: the last parameter entry, after the YAML file."""
    # launch_ros keeps each value as YAML text.
    override = node._Node__parameters[-1]
    return {k[0].text: v if isinstance(v, (bool, str)) else
            yaml.safe_load(''.join(part.text for part in v))
            for k, v in override.items()}


def _executables(nodes):
    return [n.node_executable for n in nodes]


def test_off_starts_face_detection_only():
    assert _executables(_nodes('false')) == ['face_detection']


def test_on_starts_age_gender_with_face_detections_camera():
    nodes = _nodes('true')
    assert _executables(nodes) == ['face_detection', 'age_gender_detection']
    params = yaml.safe_load(open(os.path.join(
        get_package_share_directory('face_detection'), 'config',
        'face_detection_configuration.yaml')))['face_detection']['ros__parameters']
    topic, compressed = LAUNCH._age_gender_camera(params)
    assert _overrides(nodes[1]) == {'image_topic': topic, 'use_compressed': compressed}


def test_mutual_gaze_left_to_the_configuration_by_default():
    nodes = _nodes('true', age_require_mutual_gaze='')
    assert 'require_mutual_gaze' not in _overrides(nodes[1])


def test_social_navigation_turns_mutual_gaze_off():
    nodes = _nodes('true', age_require_mutual_gaze='false')
    assert _overrides(nodes[1])['require_mutual_gaze'] is False
