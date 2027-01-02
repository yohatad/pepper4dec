"""gesture_generator_utilities.py

Retargeting for the gesture_generator: a speaking person's motion on Pepper.

The person's motion comes as SMPL-X poses, as the EMAGE model writes them.

For each arm, the directions of the upper arm and the forearm in the chest's
frame give Pepper's ShoulderPitch and ShoulderRoll (upper arm) and ElbowYaw
and ElbowRoll (forearm), as Pepper's arms have these four joints in that
order. Only the directions are used, so the person's size does not matter.
The torso's sway (the chest's lean on the pelvis, about the sentence's own
median, as the model's skeleton leans forward throughout) drives Pepper's
HipPitch and HipRoll, kept small: the base balances Pepper. It has no waist
twist.
The angles are kept in Pepper's joint limits, smoothed, no joint turns faster
than max_speed, and the arms come from and go back to the co-speech home
pose. The head is left alone (overt_attention keeps it on the visitor).

Frames: SMPL-X's chest has x to the person's left, y up, z forward; Pepper's
torso x forward, y to its left, z up. Checked against Pepper's kinematics
(pepper_simulation's URDF): 2000 random arm poses come back within 0.001 deg.

Author:      Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email:       dec-pepper-tour@andrew.cmu.edu
Date:        January 1, 2027
Version:     v1.0

Copyright (C) 2027 Carnegie Mellon University Africa
This software is provided 'as-is' for research and
educational purposes within the DEC project.
"""

# Standard library
from typing import Dict, List, Optional, Tuple, Union

# Third-party
import numpy as np

FPS = 30
# SMPL-X body joints (index into the 55 joints of 'poses')
PELVIS, SPINE1, SPINE2, SPINE3 = 0, 3, 6, 9
COLLAR = {'L': 13, 'R': 14}
SHOULDER = {'L': 16, 'R': 17}
ELBOW = {'L': 18, 'R': 19}
# Pepper's limits (pepper_harmonic.urdf), rad
LIMITS = {
    'LShoulderPitch': (-2.086, 2.086), 'LShoulderRoll': (0.009, 1.562),
    'LElbowYaw': (-2.086, 2.086), 'LElbowRoll': (-1.562, -0.009),
    'RShoulderPitch': (-2.086, 2.086), 'RShoulderRoll': (-1.562, -0.009),
    'RElbowYaw': (-2.086, 2.086), 'RElbowRoll': (0.009, 1.562)}
ARM_JOINTS = ['ShoulderPitch', 'ShoulderRoll', 'ElbowYaw', 'ElbowRoll']
# Pepper's hips for the torso's sway, rad: a small range (HipPitch positive
# leans back, HipRoll positive to Pepper's left), upright at rest
HIP_LIMITS = {'HipPitch': (-0.15, 0.15), 'HipRoll': (-0.10, 0.10)}
HIP_REST = {'HipPitch': 0.0, 'HipRoll': 0.0}
# Pepper's elbow joints sit on the upper arm turned 9 deg about its pitch axis
# (the ElbowYaw joint's origin in pepper_harmonic.urdf)
ELBOW_MOUNT = np.radians(-9.0)
_cm, _sm = np.cos(ELBOW_MOUNT), np.sin(ELBOW_MOUNT)
ELBOW_FRAME = np.array([[_cm, 0, _sm], [0, 1, 0], [-_sm, 0, _cm]])


def axis_angle_to_matrix(v: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 3, 3) of axis-angle vectors (..., 3)."""
    angle = np.linalg.norm(v, axis=-1, keepdims=True)
    axis = v / np.maximum(angle, 1e-9)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    c, s = np.cos(angle[..., 0]), np.sin(angle[..., 0])
    C = 1 - c
    return np.stack([
        np.stack([c + x * x * C, x * y * C - z * s, x * z * C + y * s], -1),
        np.stack([y * x * C + z * s, c + y * y * C, y * z * C - x * s], -1),
        np.stack([z * x * C - y * s, z * y * C + x * s, c + z * z * C], -1)], -2)


def smplx_to_pepper(v: np.ndarray) -> np.ndarray:
    """A direction in SMPL-X's chest frame, in Pepper's torso frame."""
    return np.stack([v[..., 2], v[..., 0], v[..., 1]], -1)


def arm_directions(poses: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """(T, 3) upper arm and forearm unit directions per side, in Pepper's torso frame.

    poses: (T, 165) SMPL-X axis-angle. In the rest pose (T pose) the left
    arm points along the chest's +x, the right along -x.
    """
    R = axis_angle_to_matrix(poses[:, :66].reshape(-1, 22, 3))
    out = {}
    for side, rest in (('L', np.array([1.0, 0, 0])), ('R', np.array([-1.0, 0, 0]))):
        # From the chest (spine3) outwards: collar, shoulder, elbow
        upper = R[:, COLLAR[side]] @ R[:, SHOULDER[side]]
        fore = upper @ R[:, ELBOW[side]]
        out[side] = (smplx_to_pepper(upper @ rest), smplx_to_pepper(fore @ rest))
    return out


def torso_lean(poses: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    The chest's forward and leftward lean on the pelvis, rad, per frame.

    From the spine's three joints (the pelvis's own turn and lean, the
    person's stance, left out), in Pepper's frame.
    """
    R = axis_angle_to_matrix(poses[:, :66].reshape(-1, 22, 3))
    chest = R[:, SPINE1] @ R[:, SPINE2] @ R[:, SPINE3]
    up = smplx_to_pepper(chest @ np.array([0.0, 1.0, 0.0]))
    return np.arctan2(up[:, 0], up[:, 2]), np.arctan2(up[:, 1], up[:, 2])


def arm_angles(u: np.ndarray, f: np.ndarray, side: str,
               yaw_hint: float = 0.0) -> Tuple[float, float, float, float]:
    """Pepper's shoulder pitch, shoulder roll, elbow yaw, elbow roll for one frame.

    u, f: the upper arm's and the forearm's unit directions in the torso frame.
    yaw_hint: the elbow yaw to keep when the elbow is almost straight (then
    the yaw does not show).
    """
    u = u / np.linalg.norm(u)
    f = f / np.linalg.norm(f)
    roll = np.arcsin(np.clip(u[1], -1, 1))
    pitch = np.arctan2(-u[2], u[0])
    # The forearm in the elbow's frame: undo the shoulder's pitch and roll and the mount
    cp, sp, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    fl = (Ry @ Rz @ ELBOW_FRAME).T @ f
    bend = np.arccos(np.clip(fl[0], -1, 1))
    if np.hypot(fl[1], fl[2]) < 0.05:
        yaw = yaw_hint
    elif side == 'L':          # the left elbow bends towards -y (ElbowRoll < 0)
        yaw = np.arctan2(-fl[2], -fl[1])
    else:
        yaw = np.arctan2(fl[2], fl[1])
    elbow = -bend if side == 'L' else bend
    return pitch, roll, yaw, elbow


def arm_forward(pitch: float, roll: float, yaw: float,
                elbow: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    The upper arm's and the forearm's unit directions for Pepper's arm angles.

    The inverse of arm_angles: the same chain as Pepper's arm (shoulder
    pitch about y, roll about z, the elbow's mount, elbow yaw about x, elbow
    roll about z), in the torso frame.
    """
    def rot(axis: str, a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        if axis == 'x':
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        if axis == 'y':
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    shoulder = rot('y', pitch) @ rot('z', roll)
    x = np.array([1.0, 0.0, 0.0])
    return shoulder @ x, shoulder @ ELBOW_FRAME @ rot('x', yaw) @ rot('z', elbow) @ x


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    """A centred moving average over window frames (edges held)."""
    if window <= 1:
        return values
    pad = window // 2
    padded = np.concatenate([np.repeat(values[:1], pad, 0), values,
                             np.repeat(values[-1:], pad, 0)])
    kernel = np.ones(window) / window
    return np.stack([np.convolve(padded[:, j], kernel, 'valid')[:len(values)]
                     for j in range(values.shape[1])], 1)


def limit_speed(values: np.ndarray, max_speed: Union[float, np.ndarray],
                fps: int = FPS) -> np.ndarray:
    """No joint faster than max_speed rad/s (one value, or one per column)."""
    out = values.copy()
    step = max_speed / fps
    for t in range(1, len(out)):
        out[t] = out[t - 1] + np.clip(out[t] - out[t - 1], -step, step)
    return out


def retarget(poses: np.ndarray, fps: int = FPS, amplitude: float = 0.4, window: int = 9,
             max_speed: float = 1.2, home: Optional[Dict[str, float]] = None,
             blend_s: float = 0.5, hip_gain: float = 0.7, hip_window: int = 31,
             hip_max_speed: float = 0.25) -> Tuple[List[str], np.ndarray]:
    """
    Pepper's arm joint angles for an SMPL-X motion: (names, (T, n) angles in rad).

    amplitude scales each joint's motion about its home angle (1: as the
    person moved). home: Pepper's resting angles for joints not retargeted
    and the centre amplitude scales about (the co-speech home pose). The
    arms come from home over the first blend_s seconds and go back to it
    over the last: the generated motion starts and ends anywhere. hip_gain
    scales the torso's sway onto the hips (0: the hips stay upright).

    The defaults keep the arms near Pepper's own gestures (checked against
    the 34 library animations text_to_speech plays: similar speeds, a smaller
    range than a person's, never at a joint limit), and make the hips a slow
    sway: smoothed over about a second, at most 0.25 rad/s, as the hip carries
    the whole upper body.
    """
    home = dict(home or {})
    directions = arm_directions(poses)
    names, columns = [], []
    for side in 'LR':
        u, f = directions[side]
        angles = np.zeros((len(u), 4))
        yaw = 0.0
        for t in range(len(u)):
            angles[t] = arm_angles(u[t], f[t], side, yaw)
            yaw = angles[t, 2]
        # Elbow yaw wraps at +-pi: keep it continuous before smoothing
        angles[:, 2] = np.unwrap(angles[:, 2])
        for j, joint in enumerate(ARM_JOINTS):
            name = side + joint
            values = angles[:, j]
            if amplitude != 1.0 and name in home:
                values = home[name] + amplitude * (values - home[name])
            names.append(name)
            columns.append(np.clip(values, *LIMITS[name]))
    if hip_gain > 0.0:
        forward, left = torso_lean(poses)
        for name, sway in (('HipPitch', -(forward - np.median(forward))),
                           ('HipRoll', left - np.median(left))):
            names.append(name)
            columns.append(np.clip(HIP_REST[name] + hip_gain * sway, *HIP_LIMITS[name]))
    angles = np.stack(columns, 1)
    hips = [i for i, name in enumerate(names) if name in HIP_LIMITS]
    arms = [i for i in range(len(names)) if i not in hips]
    angles[:, arms] = smooth(angles[:, arms], window)
    if hips:
        angles[:, hips] = smooth(angles[:, hips], hip_window)
    rest = np.array([home.get(name, HIP_REST.get(name, angles[0, i]))
                     for i, name in enumerate(names)])
    n = min(int(blend_s * fps), len(angles) // 2)
    if n > 0:
        ramp = np.linspace(0.0, 1.0, n)
        ramp = ramp * ramp * (3 - 2 * ramp)          # smoothstep: no jerk at either end
        angles[:n] = rest + ramp[:, None] * (angles[:n] - rest)
        angles[-n:] = rest + ramp[::-1, None] * (angles[-n:] - rest)
    speeds = np.array([hip_max_speed if i in hips else max_speed for i in range(len(names))])
    angles = limit_speed(angles, speeds, fps)
    # The speed limit can leave the arms short of home at the end: they
    # finish the way at that speed (a few frames more), so the next sentence
    # starts from home
    step = speeds / fps
    last, extra = angles[-1].copy(), []
    while np.abs(rest - last).max() > 1e-9 and len(extra) < 3 * fps:
        last = last + np.clip(rest - last, -step, step)
        extra.append(last.copy())
    if extra:
        angles = np.vstack([angles, extra])
    for i, name in enumerate(names):
        angles[:, i] = np.clip(angles[:, i], *{**LIMITS, **HIP_LIMITS}[name])
    return names, angles
