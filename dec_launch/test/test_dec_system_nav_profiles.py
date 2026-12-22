#!/usr/bin/env python3
"""
Test dec_system.launch.py's nav profiles.

Each names a launch file that exists, and the social profile runs the people
tracker and lets age_gender_detection estimate people who do not look at
Pepper.

Run via: colcon test --packages-select dec_launch

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Date: December 22, 2026
Version: v1.0

Copyright (C) 2026 Carnegie Mellon University Africa
"""

import importlib.util
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription
import pytest


def _launch_module():
    path = os.path.join(get_package_share_directory('dec_launch'),
                        'launch', 'dec_system.launch.py')
    spec = importlib.util.spec_from_file_location('dec_system_launch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LAUNCH = _launch_module()


def _context(profile):
    context = LaunchContext()
    context.launch_configurations.update({'nav_profile': profile,
                                          'enable_navigation': 'true'})
    return context


def _loaded(profile):
    """Return the nav include for profile and its file's path (loading expands it)."""
    context = _context(profile)
    include, = LAUNCH._nav_stack(context)
    include.launch_description_source.get_launch_description(context)
    return include, include.launch_description_source.location


@pytest.mark.parametrize('profile', sorted(LAUNCH.NAV_PROFILES))
def test_every_profile_names_an_existing_launch_file(profile):
    _, path = _loaded(profile)
    assert os.path.exists(path)


def test_social_runs_the_people_tracker():
    include, path = _loaded('social')
    assert path.endswith(
        os.path.join('pepper_social_nav', 'launch', 'pepper_nav2_social.launch.py'))
    assert ('run_tracker', 'true') in include.launch_arguments


def _mutual_gaze(profile):
    attention, = [e for e in LAUNCH.generate_launch_description().entities
                  if isinstance(e, IncludeLaunchDescription)
                  and 'age_require_mutual_gaze' in dict(e.launch_arguments)]
    value = dict(attention.launch_arguments)['age_require_mutual_gaze']
    return value.perform(_context(profile))


def test_social_estimates_ages_without_mutual_gaze():
    assert _mutual_gaze('social') == 'false'


@pytest.mark.parametrize('profile', ['fastloc', 'amcl'])
def test_other_profiles_keep_the_configuration(profile):
    assert _mutual_gaze(profile) == ''
