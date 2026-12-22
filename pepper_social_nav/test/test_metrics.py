"""Tests for pepper_social_nav.metrics: the elder zone, collision monitor holds."""

import math
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pepper_social_nav.metrics import held_back, in_elder_zone  # noqa: E402


def person(x=0.0, y=0.0, theta=0.0, older=True, facing_known=True):
    return SimpleNamespace(pose=SimpleNamespace(x=x, y=y, theta=theta),
                           older=older, facing_known=facing_known)


@pytest.mark.parametrize('x, y, inside', [
    (1.0, 0.0, True),     # straight ahead
    (1.9, 0.9, True),     # near the far corner
    (2.1, 0.0, False),    # beyond its depth
    (1.0, 1.1, False),    # beside it
    (-0.5, 0.0, False),   # behind
])
def test_zone_ahead_of_the_way_they_face(x, y, inside):
    assert in_elder_zone(person(), x, y, 2.0, 2.0) is inside


def test_zone_turns_with_the_person():
    facing_south = person(2.2, 0.75, -math.pi / 2)
    assert in_elder_zone(facing_south, 2.2, -0.5, 2.0, 2.0)
    assert not in_elder_zone(facing_south, 2.2, 1.5, 2.0, 2.0)


def test_no_zone_for_younger_people_or_unknown_facing():
    assert not in_elder_zone(person(older=False), 1.0, 0.0, 2.0, 2.0)
    assert not in_elder_zone(person(facing_known=False), 1.0, 0.0, 2.0, 2.0)


def twist(v=0.0, w=0.0):
    return SimpleNamespace(linear=SimpleNamespace(x=v), angular=SimpleNamespace(z=w))


def test_a_stop_or_heavy_slowdown_holds_the_command_back():
    assert held_back(twist(0.3), twist(0.0))
    assert held_back(twist(0.3), twist(0.09))          # slowdown_ratio 0.3
    assert held_back(twist(0.0, 0.5), twist(0.0, 0.0))  # turning stopped too


def test_passing_the_command_or_no_command_is_not_holding_back():
    assert not held_back(twist(0.3), twist(0.3))
    assert not held_back(twist(0.3, 0.4), twist(0.25, 0.4))
    assert not held_back(twist(0.0), twist(0.0))
    assert not held_back(None, twist(0.0))
