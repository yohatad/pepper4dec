"""gesture_retarget: a person's arm motion on Pepper's arm joints."""

import numpy as np
import pytest

from text_to_speech.gesture_retarget import (arm_angles, arm_forward, LIMITS, limit_speed,
                                             retarget)

ARM = ['ShoulderPitch', 'ShoulderRoll', 'ElbowYaw', 'ElbowRoll']


@pytest.mark.parametrize('side', ['L', 'R'])
def test_arm_angles_undo_pepper_s_arm_chain(side):
    rng = np.random.default_rng(3)
    for _ in range(300):
        q = [rng.uniform(-1.4, 1.4)] + [rng.uniform(*LIMITS[side + j]) for j in ARM[1:]]
        upper, fore = arm_forward(*q)
        got = arm_angles(upper, fore, side)
        error = np.abs(np.remainder(np.array(got) - q + np.pi, 2 * np.pi) - np.pi)
        if abs(q[3]) < 0.15:
            error[2] = 0.0          # the elbow's yaw does not show when it is straight
        assert error.max() < 1e-6


def test_arms_hanging_down_are_pepper_s_arms_down():
    # Rest (T pose) rotated so both arms hang: 90 deg about the chest's z axis
    poses = np.zeros((4, 165))
    poses[:, 16 * 3 + 2] = -np.pi / 2            # left shoulder: arm down
    poses[:, 17 * 3 + 2] = np.pi / 2             # right shoulder: arm down
    names, angles = retarget(poses, window=1, max_speed=100.0, blend_s=0.0)
    pose = dict(zip(names, angles[0]))
    assert pose['LShoulderPitch'] == pytest.approx(np.pi / 2, abs=1e-6)
    assert pose['RShoulderPitch'] == pytest.approx(np.pi / 2, abs=1e-6)
    assert abs(pose['LShoulderRoll']) < 0.01 and abs(pose['RShoulderRoll']) < 0.01


def test_motion_starts_and_ends_at_home_within_limits():
    rng = np.random.default_rng(5)
    poses = rng.normal(0.0, 0.6, (90, 165))
    home = {'LShoulderPitch': 1.74, 'LShoulderRoll': 0.1, 'LElbowYaw': -1.7,
            'LElbowRoll': -0.13, 'RShoulderPitch': 1.74, 'RShoulderRoll': -0.1,
            'RElbowYaw': 1.7, 'RElbowRoll': 0.1}
    names, angles = retarget(poses, home=home, blend_s=0.5)
    assert angles[0] == pytest.approx([home[n] for n in names], abs=1e-6)
    assert angles[-1] == pytest.approx([home[n] for n in names], abs=1e-6)
    for i, name in enumerate(names):
        assert LIMITS[name][0] - 1e-9 <= angles[:, i].min()
        assert angles[:, i].max() <= LIMITS[name][1] + 1e-9


def test_no_joint_faster_than_the_limit():
    values = np.array([[0.0], [1.0], [1.0], [-1.0]])
    out = limit_speed(values, max_speed=3.0, fps=30)
    assert np.abs(np.diff(out[:, 0])).max() <= 0.1 + 1e-12
