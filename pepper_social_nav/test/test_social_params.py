"""Tests for pepper_social_nav.social_params: the social additions to a Nav2 file."""

import os
import sys

import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pepper_social_nav.social_params import add_social, social_params  # noqa: E402

HERE = os.path.dirname(__file__)
OVERLAY = os.path.join(HERE, '..', 'config', 'nav2_social_overlay.yaml')
FASTLOC = os.path.join(HERE, '..', '..', 'pepper_navigation', 'config',
                       'nav2_params_fastloc.yaml')


def load(path):
    with open(path) as f:
        return yaml.safe_load(f)


def ros(params, node):
    if node.endswith('costmap'):
        return params[node][node]['ros__parameters']
    return params[node]['ros__parameters']


@pytest.fixture
def fastloc():
    return load(FASTLOC)


def test_layer_goes_in_before_inflation(fastloc):
    out = add_social(fastloc, load(OVERLAY))
    for costmap in ('local_costmap', 'global_costmap'):
        plugins = ros(out, costmap)['plugins']
        assert plugins.index('social_layer') == plugins.index('inflation_layer') - 1
        assert ros(out, costmap)['social_layer']['plugin'] == 'pepper_social_nav::ProxemicLayer'


def test_critic_is_added_once(fastloc):
    overlay = load(OVERLAY)
    out = add_social(add_social(fastloc, overlay), overlay)
    critics = ros(out, 'controller_server')['FollowPath']['critics']
    assert critics.count('SocialForceCritic') == 1
    assert ros(out, 'controller_server')['FollowPath']['SocialForceCritic']['enabled']


def test_everything_else_is_the_profile(fastloc):
    out = add_social(fastloc, load(OVERLAY))
    for costmap in ('local_costmap', 'global_costmap'):
        del ros(out, costmap)['social_layer']
        ros(out, costmap)['plugins'].remove('social_layer')
    follow = ros(out, 'controller_server')['FollowPath']
    del follow['SocialForceCritic']
    follow['critics'].remove('SocialForceCritic')
    assert out == fastloc


def test_topic_and_switches(fastloc):
    out = add_social(fastloc, load(OVERLAY), people_topic='/sim/people',
                     switches={'norm_elder_zone': False, 'social_force': False})
    for costmap in ('local_costmap', 'global_costmap'):
        layer = ros(out, costmap)['social_layer']
        assert layer['topic'] == '/sim/people'
        assert layer['norm_elder_zone'] is False
        assert layer['norm_personal_space'] is True
    critic = ros(out, 'controller_server')['FollowPath']['SocialForceCritic']
    assert critic['topic'] == '/sim/people'
    assert critic['enabled'] is False


def test_unknown_switch_is_refused(fastloc):
    with pytest.raises(ValueError):
        add_social(fastloc, load(OVERLAY), switches={'norm_groups': True})


def test_written_file_loads(fastloc):
    path = social_params(FASTLOC, OVERLAY)
    try:
        assert 'social_layer' in ros(load(path), 'global_costmap')['plugins']
    finally:
        os.remove(path)
