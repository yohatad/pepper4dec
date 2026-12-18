"""
Check every environment knowledge base's tour against the map it is for.

The other tests run the tours against simulated navigation, which accepts any
pose. These check the poses themselves on the occupancy grid Nav2 loads:

  - every stop, and the standby pose, is on a free cell with room around it
    (a stop next to a wall sits inside the costmaps' inflation, and Nav2 may
    stop short of it or fail to settle there);
  - Pepper can drive from the standby pose to every stop, through free cells
    wide enough for its footprint;
  - every gesture target is in front of Pepper at its stop: the deictic
    gesture fails for a target behind it, and the tour then describes the
    exhibit without pointing.

A knowledge base is tied to its map in KB_MAPS. One whose map is not in the
repository maps to None and is skipped; a new knowledge base must be added
there, so that choice is made explicitly.
"""

import math
import os

import numpy as np
import pytest
import yaml
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')

# Knowledge base -> map .yaml in pepper_navigation/map, or None when that
# map is not in the repository.
KB_MAPS = {
    'labEnvironmentKnowledgeBase.yaml': 'pepper_map_20261126_aligned_fixed.yaml',
    'testAreaKnowledgeBase.yaml': 'pepper_map_lc.yaml',
    'decEnvironmentKnowledgeBase.yaml': None,
    'decEnvironmentKnowledgeBase_short.yaml': None,
}

# Distance from a stop to the nearest wall. 0.5 m is the global costmap's
# inflation_radius: closer than that, the goal is inside the inflated band.
MIN_CLEARANCE_M = 0.5
# Pepper's footprint radius plus the costmaps' padding (nav2_params_*.yaml):
# a cell closer than this to a wall is one the planner treats as a collision.
ROBOT_RADIUS_M = 0.26
# How far to the side of Pepper's heading a gesture target may be. The
# gesture fails past 90 deg; the margin covers the heading Pepper actually
# stops at (Nav2's yaw tolerance, localization error).
MAX_POINTING_ANGLE_DEG = 80.0
# KnowledgeManager's standby pose when a knowledge base sets none.
DEFAULT_STANDBY = {'x': 4.0, 'y': 6.8, 'theta': 90.0}


def environment_knowledge_bases():
    return sorted(
        f for f in os.listdir(DATA)
        if f.endswith('.yaml') and 'locations' in (yaml.safe_load(open(os.path.join(DATA, f)))
                                                   or {}))


def map_directory():
    try:
        from ament_index_python.packages import (PackageNotFoundError,
                                                 get_package_share_directory)
    except ImportError:
        pytest.skip('ament_index_python not available')
    try:
        return os.path.join(get_package_share_directory('pepper_navigation'), 'map')
    except PackageNotFoundError:
        pytest.skip('pepper_navigation is not built in this workspace')


class GridMap:
    """A Nav2 map .yaml and its image, read the way map_server reads it."""

    def __init__(self, yaml_path):
        meta = yaml.safe_load(open(yaml_path))
        image = Image.open(os.path.join(os.path.dirname(yaml_path), meta['image']))
        value = np.asarray(image.convert('L'), dtype=float)
        if meta.get('negate', 0):
            value = 255.0 - value
        occupancy = (255.0 - value) / 255.0
        self.occupied = occupancy > meta['occupied_thresh']
        self.free = occupancy < meta['free_thresh']
        self.res = float(meta['resolution'])
        self.ox, self.oy = (float(v) for v in meta['origin'][:2])
        self.h, self.w = value.shape

    def cell(self, x, y):
        """Image (row, column) of map point (x, y); the origin is the bottom-left."""
        return (self.h - 1 - math.floor((y - self.oy) / self.res),
                math.floor((x - self.ox) / self.res))

    def inside(self, row, col):
        return 0 <= row < self.h and 0 <= col < self.w

    def clearance(self, row, col, reach_m=2.0):
        """Distance in metres to the nearest occupied cell, up to reach_m."""
        n = int(reach_m / self.res)
        r0, r1 = max(0, row - n), min(self.h, row + n + 1)
        c0, c1 = max(0, col - n), min(self.w, col + n + 1)
        rows, cols = np.nonzero(self.occupied[r0:r1, c0:c1])
        if rows.size == 0:
            return reach_m
        return float(np.hypot(rows + r0 - row, cols + c0 - col).min()) * self.res

    def traversable(self, radius_m):
        """Free cells at least radius_m from every occupied cell."""
        n = int(math.ceil(radius_m / self.res))
        blocked = np.zeros_like(self.occupied)
        for dr in range(-n, n + 1):
            for dc in range(-n, n + 1):
                if math.hypot(dr, dc) * self.res > radius_m:
                    continue
                src = self.occupied[max(0, -dr):self.h - max(0, dr),
                                    max(0, -dc):self.w - max(0, dc)]
                blocked[max(0, dr):self.h - max(0, -dr),
                        max(0, dc):self.w - max(0, -dc)] |= src
        return self.free & ~blocked


def reachable(mask, start, goals):
    """Which goal cells an 8-connected flood fill from start reaches in mask."""
    seen = np.zeros_like(mask)
    seen[start] = mask[start]
    goals = set(goals)
    while True:
        grown = seen.copy()
        grown[1:, :] |= seen[:-1, :]
        grown[:-1, :] |= seen[1:, :]
        grown[:, 1:] |= seen[:, :-1]
        grown[:, :-1] |= seen[:, 1:]
        grown[1:, 1:] |= seen[:-1, :-1]
        grown[1:, :-1] |= seen[:-1, 1:]
        grown[:-1, 1:] |= seen[1:, :-1]
        grown[:-1, :-1] |= seen[1:, 1:]
        grown &= mask
        if all(grown[g] for g in goals) or (grown == seen).all():
            return {g for g in goals if grown[g]}
        seen = grown


def tour(kb):
    """(name, pose, gesture target) of the standby pose and each tour stop."""
    standby = kb.get('standby_pose', DEFAULT_STANDBY)
    stops = [('standby pose', standby, None)]
    for i in kb['tour_specification']:
        loc = kb['locations'][i]
        name = f"stop {i} ({loc.get('robot_location_description', '')})"
        stops.append((name, loc['robot_location_pose'], loc.get('gesture_target')))
    return stops


def test_every_environment_knowledge_base_names_its_map():
    missing = [f for f in environment_knowledge_bases() if f not in KB_MAPS]
    assert not missing, (
        f'{missing}: add to KB_MAPS in {os.path.basename(__file__)} with the map '
        'the poses are for, or None if that map is not in the repository')


@pytest.mark.parametrize('kb_file', [f for f, m in KB_MAPS.items() if m])
class TestTourOnMap:

    @pytest.fixture
    def setup(self, kb_file):
        kb = yaml.safe_load(open(os.path.join(DATA, kb_file)))
        grid = GridMap(os.path.join(map_directory(), KB_MAPS[kb_file]))
        return kb, grid

    def test_stops_are_on_free_cells_away_from_walls(self, setup):
        kb, grid = setup
        problems = []
        for name, pose, _ in tour(kb):
            row, col = grid.cell(pose['x'], pose['y'])
            if not grid.inside(row, col):
                problems.append(f"{name} at ({pose['x']}, {pose['y']}) is outside the map")
            elif not grid.free[row, col]:
                problems.append(f"{name} at ({pose['x']}, {pose['y']}) is not on a free cell")
            elif grid.clearance(row, col) < MIN_CLEARANCE_M:
                problems.append(
                    f"{name} at ({pose['x']}, {pose['y']}) is "
                    f'{grid.clearance(row, col):.2f} m from a wall (< {MIN_CLEARANCE_M} m)')
        assert not problems, '\n'.join(problems)

    def test_every_stop_can_be_driven_to_from_the_standby_pose(self, setup):
        kb, grid = setup
        stops = tour(kb)
        cells = {name: grid.cell(p['x'], p['y']) for name, p, _ in stops}
        if not all(grid.inside(*c) for c in cells.values()):
            pytest.skip('a stop is outside the map (reported by the free-cell test)')
        mask = grid.traversable(ROBOT_RADIUS_M)
        start = cells['standby pose']
        assert mask[start], 'the standby pose itself is too close to a wall to drive from'
        reached = reachable(mask, start, [c for n, c in cells.items() if n != 'standby pose'])
        cut_off = [n for n, c in cells.items() if n != 'standby pose' and c not in reached]
        assert not cut_off, (
            f'no route for a {2 * ROBOT_RADIUS_M:.2f} m wide robot from the standby pose to: '
            + ', '.join(cut_off))

    def test_gesture_targets_are_in_front_of_pepper(self, setup):
        kb, _ = setup
        problems = []
        for name, pose, target in tour(kb):
            if not target or (target['x'], target['y'], target['z']) == (0, 0, 0):
                continue    # nothing to point at
            bearing = math.degrees(math.atan2(target['y'] - pose['y'], target['x'] - pose['x']))
            off = (bearing - pose['theta'] + 180.0) % 360.0 - 180.0
            if abs(off) > MAX_POINTING_ANGLE_DEG:
                problems.append(
                    f"{name}: target ({target['x']}, {target['y']}) is {off:+.0f} deg from "
                    f"Pepper's heading {pose['theta']} deg (limit "
                    f'+/-{MAX_POINTING_ANGLE_DEG:.0f})')
        assert not problems, '\n'.join(problems)
