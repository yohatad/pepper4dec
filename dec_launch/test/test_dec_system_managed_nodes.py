#!/usr/bin/env python3
"""
dec_system.launch.py manages age_gender_detection only when it runs.

A node in the lifecycle manager's list that is not running stops the manager
at that node, so nothing after it would come up; a running node missing from
the list is never configured.

Run via: colcon test --packages-select dec_launch

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Date: December 21, 2026
Version: v1.0

Copyright (C) 2026 Carnegie Mellon University Africa
"""

import importlib.util
import os

from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument


def _launch_module():
    path = os.path.join(get_package_share_directory('dec_launch'),
                        'launch', 'dec_system.launch.py')
    spec = importlib.util.spec_from_file_location('dec_system_launch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LAUNCH = _launch_module()


def test_off_leaves_the_list_as_it_was():
    assert LAUNCH._managed_nodes(False) == LAUNCH.MANAGED_NODES
    assert 'age_gender_detection' not in LAUNCH._managed_nodes(False)


def test_on_adds_age_gender_right_after_face_detection():
    nodes = LAUNCH._managed_nodes(True)
    assert nodes.index('age_gender_detection') == nodes.index('face_detection') + 1
    assert [n for n in nodes if n != 'age_gender_detection'] == LAUNCH.MANAGED_NODES


def test_the_constant_is_not_modified():
    LAUNCH._managed_nodes(True)
    assert 'age_gender_detection' not in LAUNCH.MANAGED_NODES


def test_option_defaults_to_off():
    args = {a.name: a.default_value[0].text
            for a in LAUNCH.generate_launch_description().entities
            if isinstance(a, DeclareLaunchArgument)}
    assert args['age_gender'] == 'false'
