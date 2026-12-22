"""
social_params.py: Nav2 parameters for social navigation, from another profile's.

social_params() reads a Nav2 parameter file (pepper_navigation's
nav2_params_fastloc.yaml), adds what config/nav2_social_overlay.yaml defines,
and writes the result to a temporary file:

    - social_layer (pepper_social_nav::ProxemicLayer) in both costmaps, just
      before their inflation layer;
    - SocialForceCritic in the MPPI controller's critics.

Everything else stays as in the file it extends, so social navigation drives
like that profile apart from the social costs.

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: December 22, 2026
Version: v1.0

Copyright (C) 2026 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import copy
import os
import tempfile

import yaml

LAYER = 'social_layer'
CRITIC = 'SocialForceCritic'
COSTMAPS = ('local_costmap', 'global_costmap')

# Launch switches -> (where in the overlay, key). For ablation runs.
SWITCHES = {
    'norm_personal_space': (LAYER, 'norm_personal_space'),
    'norm_elder_zone': (LAYER, 'norm_elder_zone'),
    'social_force': (CRITIC, 'enabled'),
}


def default_overlay():
    """Return the path of the installed (or source) nav2_social_overlay.yaml."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('pepper_social_nav'),
                            'config', 'nav2_social_overlay.yaml')
    except Exception:  # not installed: the source tree
        return os.path.join(os.path.dirname(__file__), '..', 'config',
                            'nav2_social_overlay.yaml')


def _ros_parameters(params, node):
    """Return params[node][node]['ros__parameters'] for a costmap, else params[node]."""
    if node in COSTMAPS:
        return params[node][node]['ros__parameters']
    return params[node]['ros__parameters']


def add_social(params, overlay, people_topic=None, switches=None):
    """
    Return a copy of params (a loaded Nav2 file) with the overlay's additions.

    people_topic, when given, replaces the topic the layer and the critic read
    (the simulators' ground truth, say). switches maps names in SWITCHES to
    booleans.
    """
    out = copy.deepcopy(params)
    for costmap in COSTMAPS:
        target = _ros_parameters(out, costmap)
        layer = dict(_ros_parameters(overlay, costmap)[LAYER])
        target[LAYER] = layer
        plugins = list(target.get('plugins', []))
        if LAYER not in plugins:
            if 'inflation_layer' in plugins:
                plugins.insert(plugins.index('inflation_layer'), LAYER)
            else:
                plugins.append(LAYER)
        target['plugins'] = plugins

    follow_path = _ros_parameters(out, 'controller_server')['FollowPath']
    follow_path[CRITIC] = dict(
        _ros_parameters(overlay, 'controller_server')['FollowPath'][CRITIC])
    critics = list(follow_path.get('critics', []))
    if CRITIC not in critics:
        critics.append(CRITIC)
    follow_path['critics'] = critics

    if people_topic:
        for costmap in COSTMAPS:
            _ros_parameters(out, costmap)[LAYER]['topic'] = people_topic
        follow_path[CRITIC]['topic'] = people_topic

    for name, value in (switches or {}).items():
        if name not in SWITCHES:
            raise ValueError(f'unknown switch {name!r}; one of {", ".join(SWITCHES)}')
        where, key = SWITCHES[name]
        if where == LAYER:
            for costmap in COSTMAPS:
                _ros_parameters(out, costmap)[LAYER][key] = bool(value)
        else:
            follow_path[CRITIC][key] = bool(value)
    return out


def social_params(source, overlay=None, people_topic=None, switches=None):
    """
    Write source (a Nav2 parameter file) with the social additions.

    Returns the path of the written file. overlay defaults to the package's
    nav2_social_overlay.yaml; people_topic and switches as in add_social().
    """
    with open(source) as f:
        params = yaml.safe_load(f)
    with open(overlay or default_overlay()) as f:
        extra = yaml.safe_load(f)
    result = add_social(params, extra, people_topic, switches)
    with tempfile.NamedTemporaryFile(
            'w', prefix='pepper_social_nav2_', suffix='.yaml', delete=False) as f:
        yaml.safe_dump(result, f, default_flow_style=False, sort_keys=False)
    return f.name
