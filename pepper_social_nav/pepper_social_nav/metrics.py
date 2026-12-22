"""
metrics.py: measures of socially aware navigation over one run.

SocialMetrics records, from the robot's first velocity command on, the robot's
pose (TF) against the people of a dec_interfaces/TrackedPeople topic:

  min_distance_m         closest approach to anyone, metres, centre to centre.
  intimate_zone_s        seconds closer than 0.45 m to someone (Hall's intimate
  personal_zone_s        zone), and closer than 1.2 m (personal zone).
  path_length_m          metres travelled.
  duration_s             seconds from the first motion.
  moving_s, stopped_s    seconds moving and standing still: a robot that keeps
                         its distance by not moving shows here.
  collision_monitor_interventions, collision_monitor_s
                         times the collision monitor started to hold back
                         the controller's command (stop, or less than half of
                         it), and seconds it did: from its input and output
                         (monitor_in_topic, monitor_out_topic), as Humble's
                         collision_monitor publishes no state.
  min_distance_older_m   closest approach to an older person
                         (TrackedPerson.older), metres.
  elder_zone_s           seconds inside the zone ahead of an older person whose
                         facing is known (elder_zone_length deep,
                         elder_zone_width wide, as the social layer's zone).

Parameters: label (names the result file), pedestrians_topic
(/people_tracker/bystanders; /sim/people in Gazebo), robot_frame
(base_footprint), global_frame (map), rate (10 Hz), elder_zone_length (2 m),
elder_zone_width (2 m), monitor_in_topic (/cmd_vel_raw), monitor_out_topic
(/cmd_vel_safe).

scripts/social_metrics.py runs it until Ctrl-C, scripts/social_trial.py for
one navigation goal. Both write ~/.ros/social_metrics_<label>.json.

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: December 22, 2026
Version: v1.0

Copyright (C) 2026 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import json
import math
import os

from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
import rclpy.time
from tf2_ros import Buffer, ConnectivityException, ExtrapolationException
from tf2_ros import LookupException, TransformListener

INTIMATE = 0.45  # m
PERSONAL = 1.2   # m


def in_elder_zone(person, x, y, length, width):
    """
    Return True when (x, y) is in the zone ahead of person, an older person.

    person is a TrackedPerson; the zone is length deep and width wide, ahead
    of the way they face, and exists only when that is known.
    """
    if not (person.older and person.facing_known):
        return False
    theta = person.pose.theta
    dx, dy = x - person.pose.x, y - person.pose.y
    ahead = dx * math.cos(theta) + dy * math.sin(theta)
    side = -dx * math.sin(theta) + dy * math.cos(theta)
    return 0.0 <= ahead <= length and abs(side) <= width / 2.0


def held_back(command, passed):
    """
    Return True when passed (Twist) holds back command (Twist) to under half.

    That is the collision monitor stopping or slowing the controller's
    command. False while there is no command, or it is (almost) zero.
    """
    if command is None:
        return False
    for asked, given, floor in ((command.linear.x, passed.linear.x, 0.02),
                                (command.angular.z, passed.angular.z, 0.05)):
        if abs(asked) > floor and abs(given) < 0.5 * abs(asked):
            return True
    return False


class SocialMetrics(Node):
    """Accumulate proxemic and efficiency metrics over one navigation run."""

    def __init__(self, node_name='social_metrics'):
        super().__init__(node_name)
        self.declare_parameter('label', 'run')
        self.declare_parameter('pedestrians_topic', '/people_tracker/bystanders')
        self.declare_parameter('robot_frame', 'base_footprint')
        self.declare_parameter('global_frame', 'map')
        self.declare_parameter('rate', 10.0)
        self.declare_parameter('elder_zone_length', 2.0)
        self.declare_parameter('elder_zone_width', 2.0)
        self.declare_parameter('monitor_in_topic', '/cmd_vel_raw')
        self.declare_parameter('monitor_out_topic', '/cmd_vel_safe')
        self.label = self.get_parameter('label').value
        self.robot_frame = self.get_parameter('robot_frame').value
        self.global_frame = self.get_parameter('global_frame').value
        self.dt = 1.0 / float(self.get_parameter('rate').value)
        self.zone_length = float(self.get_parameter('elder_zone_length').value)
        self.zone_width = float(self.get_parameter('elder_zone_width').value)

        from dec_interfaces.msg import TrackedPeople
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(
            TrackedPeople, self.get_parameter('pedestrians_topic').value,
            self._people_cb, qos)
        self.create_subscription(Twist, '/cmd_vel', self._cmd_cb, 10)
        self.create_subscription(
            Twist, self.get_parameter('monitor_in_topic').value, self._monitor_in_cb, 10)
        self.create_subscription(
            Twist, self.get_parameter('monitor_out_topic').value, self._monitor_out_cb, 10)

        self.people = []
        self.min_distance = math.inf
        self.min_distance_older = math.inf
        self.intimate_s = 0.0
        self.personal_s = 0.0
        self.elder_zone_s = 0.0
        self.path_length = 0.0
        self.moving_s = 0.0
        self.stopped_s = 0.0
        self.interventions = 0
        self.monitor_s = 0.0
        self._monitor_in = None
        self._held_back = False
        self._last_xy = None
        self._started = False
        self._elapsed = 0.0
        # [t, x, y, yaw] of the robot and [t, id, x, y, theta] of each person, at
        # rate, from the first motion: for plots (social_trial.py writes them)
        self.robot_track = []
        self.people_track = []

        self.create_timer(self.dt, self._tick)
        self.get_logger().info(f"social_metrics recording as '{self.label}'.")

    def _people_cb(self, msg):
        self.people = list(msg.people)

    def _cmd_cb(self, msg):
        speed = math.hypot(msg.linear.x, msg.linear.y)
        if speed > 0.01 or abs(msg.angular.z) > 0.02:
            self._started = True

    def _monitor_in_cb(self, msg):
        self._monitor_in = msg

    def _monitor_out_cb(self, msg):
        held = held_back(self._monitor_in, msg)
        # Count the starts, not every message, or one sustained stop would
        # score as hundreds of interventions.
        if held and not self._held_back and self._started:
            self.interventions += 1
        self._held_back = held

    def _tick(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.global_frame, self.robot_frame, rclpy.time.Time())
        except (LookupException, ConnectivityException, ExtrapolationException):
            return

        x = tf.transform.translation.x
        y = tf.transform.translation.y

        if self._started and self._held_back:
            self.monitor_s += self.dt
        if self._last_xy is not None and self._started:
            step = math.hypot(x - self._last_xy[0], y - self._last_xy[1])
            self.path_length += step
            self._elapsed += self.dt
            if step / self.dt > 0.02:
                self.moving_s += self.dt
            else:
                self.stopped_s += self.dt
        self._last_xy = (x, y)

        if self._started:
            t = round(self._elapsed, 2)
            q = tf.transform.rotation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            self.robot_track.append([t, round(x, 3), round(y, 3), round(yaw, 3)])
            self.people_track += [[t, p.id, round(p.pose.x, 3), round(p.pose.y, 3),
                                   round(p.pose.theta, 3)] for p in self.people]
        if not self._started or not self.people:
            return

        d = min(math.hypot(p.pose.x - x, p.pose.y - y) for p in self.people)
        self.min_distance = min(self.min_distance, d)
        if d < INTIMATE:
            self.intimate_s += self.dt
        if d < PERSONAL:
            self.personal_s += self.dt
        older = [p for p in self.people if p.older]
        if older:
            self.min_distance_older = min(
                self.min_distance_older,
                min(math.hypot(p.pose.x - x, p.pose.y - y) for p in older))
            if any(in_elder_zone(p, x, y, self.zone_length, self.zone_width)
                   for p in older):
                self.elder_zone_s += self.dt

    def summary(self):
        """Return this run's metrics as a plain dict."""
        def metres(d):
            return None if math.isinf(d) else round(d, 3)
        return {
            'label': self.label,
            'min_distance_m': metres(self.min_distance),
            'intimate_zone_s': round(self.intimate_s, 2),
            'personal_zone_s': round(self.personal_s, 2),
            'path_length_m': round(self.path_length, 2),
            'duration_s': round(self._elapsed, 2),
            'moving_s': round(self.moving_s, 2),
            'stopped_s': round(self.stopped_s, 2),
            'collision_monitor_interventions': self.interventions,
            'collision_monitor_s': round(self.monitor_s, 2),
            'min_distance_older_m': metres(self.min_distance_older),
            'elder_zone_s': round(self.elder_zone_s, 2),
        }

    def report(self, extra=None):
        """Log the summary, with extra entries, and write it to its file."""
        s = self.summary()
        s.update(extra or {})
        path = os.path.join(
            os.path.expanduser('~/.ros'), f'social_metrics_{self.label}.json')
        try:
            with open(path, 'w') as f:
                json.dump(s, f, indent=2)
        except OSError as ex:
            self.get_logger().error(f'could not write {path}: {ex}')
            path = '(not written)'

        shown = {k: v for k, v in s.items() if not k.endswith('_track')}
        width = max(len(k) for k in shown)
        lines = '\n'.join(f'  {k:<{width}}  {v}' for k, v in shown.items())
        self.get_logger().info(f'\n--- social metrics ---\n{lines}\n  -> {path}')
        return s
