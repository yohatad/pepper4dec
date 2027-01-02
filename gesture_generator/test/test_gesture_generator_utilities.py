"""gesture_generator_utilities: a speaking person's motion on Pepper's arm and hip joints."""

import numpy as np
import pytest

from gesture_generator.gesture_generator_utilities import (arm_angles, arm_forward, HIP_LIMITS,
                                                           LIMITS, limit_speed, retarget)

ARM = ['ShoulderPitch', 'ShoulderRoll', 'ElbowYaw', 'ElbowRoll']


@pytest.mark.parametrize('side', ['L', 'R'])
def test_arm_angles_undo_pepper_s_arm_chain(side: str) -> None:
    rng = np.random.default_rng(3)
    for _ in range(300):
        q = [rng.uniform(-1.4, 1.4)] + [rng.uniform(*LIMITS[side + j]) for j in ARM[1:]]
        upper, fore = arm_forward(*q)
        got = arm_angles(upper, fore, side)
        error = np.abs(np.remainder(np.array(got) - q + np.pi, 2 * np.pi) - np.pi)
        if abs(q[3]) < 0.15:
            error[2] = 0.0          # the elbow's yaw does not show when it is straight
        assert error.max() < 1e-6


def test_arms_hanging_down_are_pepper_s_arms_down() -> None:
    # Rest (T pose) rotated so both arms hang: 90 deg about the chest's z axis
    poses = np.zeros((4, 165))
    poses[:, 16 * 3 + 2] = -np.pi / 2            # left shoulder: arm down
    poses[:, 17 * 3 + 2] = np.pi / 2             # right shoulder: arm down
    names, angles = retarget(poses, window=1, max_speed=100.0, blend_s=0.0)
    pose = dict(zip(names, angles[0]))
    assert pose['LShoulderPitch'] == pytest.approx(np.pi / 2, abs=1e-6)
    assert pose['RShoulderPitch'] == pytest.approx(np.pi / 2, abs=1e-6)
    assert abs(pose['LShoulderRoll']) < 0.01 and abs(pose['RShoulderRoll']) < 0.01


def test_motion_starts_and_ends_at_home_within_limits() -> None:
    rng = np.random.default_rng(5)
    poses = rng.normal(0.0, 0.6, (90, 165))
    home = {'LShoulderPitch': 1.74, 'LShoulderRoll': 0.1, 'LElbowYaw': -1.7,
            'LElbowRoll': -0.13, 'RShoulderPitch': 1.74, 'RShoulderRoll': -0.1,
            'RElbowYaw': 1.7, 'RElbowRoll': 0.1}
    names, angles = retarget(poses, home=home, blend_s=0.5)
    rest = [home.get(n, 0.0) for n in names]               # the hips: upright
    assert angles[0] == pytest.approx(rest, abs=1e-6)
    assert angles[-1] == pytest.approx(rest, abs=1e-6)
    limits = {**LIMITS, **HIP_LIMITS}
    for i, name in enumerate(names):
        assert limits[name][0] - 1e-9 <= angles[:, i].min()
        assert angles[:, i].max() <= limits[name][1] + 1e-9


def test_no_joint_faster_than_the_limit() -> None:
    values = np.array([[0.0], [1.0], [1.0], [-1.0]])
    out = limit_speed(values, max_speed=3.0, fps=30)
    assert np.abs(np.diff(out[:, 0])).max() <= 0.1 + 1e-12


def test_the_torso_s_sway_leans_pepper_s_hips_a_little() -> None:
    # The spine bends forward and back, and to the left, about a steady lean
    t = np.arange(120)
    poses = np.zeros((120, 165))
    poses[:, 3 * 3] = 0.3 + 0.1 * np.sin(t / 10)          # spine1 about x: forward
    poses[:, 3 * 3 + 2] = -0.05 * np.sin(t / 15)          # spine1 about z: sideways
    names, angles = retarget(poses, window=1, max_speed=100.0, blend_s=0.0, hip_window=1,
                             hip_max_speed=100.0)
    pitch, roll = angles[:, names.index('HipPitch')], angles[:, names.index('HipRoll')]
    assert abs(np.median(pitch)) < 0.01                   # the steady lean is not copied
    assert 0.05 < np.ptp(pitch) <= 0.30 and np.ptp(roll) > 0.02
    # Leaning further forward is a smaller (more forward) HipPitch
    assert np.corrcoef(poses[:, 9], pitch[:len(poses)])[0, 1] < -0.9
    names, angles = retarget(poses, hip_gain=0.0)
    assert 'HipPitch' not in names


def test_defaults_keep_the_arms_near_pepper_s_gestures_and_the_hips_slow() -> None:
    rng = np.random.default_rng(7)
    poses = np.cumsum(rng.normal(0.0, 0.08, (300, 165)), axis=0)    # a restless speaker
    names, angles = retarget(poses)
    speed = np.abs(np.diff(angles, axis=0)) * 30
    hips = [i for i, n in enumerate(names) if n.startswith('Hip')]
    arms = [i for i in range(len(names)) if i not in hips]
    assert speed[:, arms].max() <= 1.2 + 1e-9
    assert speed[:, hips].max() <= 0.25 + 1e-9
