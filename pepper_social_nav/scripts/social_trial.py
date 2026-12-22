#!/usr/bin/env python3
"""
social_trial.py: drive to one goal and measure it, for social navigation trials.

Sends Nav2 one NavigateToPose goal, records what pepper_social_nav.metrics
lists while the robot drives it, and when the goal ends (or times out) logs
the summary with the goal's outcome and writes
~/.ros/social_metrics_<label>.json, with the robot's and the people's tracks.

To meet people who walk a scripted loop (pepper_gazebo's people.py) at the
same point every trial, the goal can wait for a phase of that loop: it is then
sent at the first simulation time t at which (t - sync_offset) is a multiple
of sync_period.

Parameters, besides those of pepper_social_nav.metrics:
    goal         [x, y, theta_deg] in global_frame, with decimal points
                 (required)
    timeout      seconds the goal may take, default 180
    sync_period  seconds, default 0 (send at once)
    sync_offset  seconds, default 0
    action       default navigate_to_pose

Usage, in Gazebo (pepper_gazebo.launch.py tour:=false social:=true
people:=elder initial_pose:="0.62 0.02 7"):
    ros2 run pepper_social_nav social_trial.py --ros-args -p use_sim_time:=true \
        -p pedestrians_topic:=/sim/people -p label:=elder_social \
        -p goal:="[4.28, 0.48, 7.0]"

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: December 22, 2026
Version: v1.0

Copyright (C) 2026 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import math

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient

from pepper_social_nav.metrics import SocialMetrics

OUTCOMES = {
    GoalStatus.STATUS_SUCCEEDED: 'succeeded',
    GoalStatus.STATUS_ABORTED: 'aborted',
    GoalStatus.STATUS_CANCELED: 'canceled',
}


def next_sync_time(now, period, offset):
    """Return the first time >= now at which (time - offset) is a multiple of period."""
    if period <= 0.0:
        return now
    return offset + math.ceil((now - offset) / period) * period


class SocialTrial(SocialMetrics):
    """SocialMetrics over one NavigateToPose goal."""

    def __init__(self):
        super().__init__('social_trial')
        nan = float('nan')
        self.declare_parameter('goal', [nan, nan, nan])
        self.declare_parameter('timeout', 180.0)
        self.declare_parameter('sync_period', 0.0)
        self.declare_parameter('sync_offset', 0.0)
        self.declare_parameter('action', 'navigate_to_pose')
        self.goal = [float(v) for v in self.get_parameter('goal').value]
        if len(self.goal) != 3 or any(math.isnan(v) for v in self.goal):
            raise ValueError('goal must be [x, y, theta_deg]')
        self.timeout = float(self.get_parameter('timeout').value)
        self.sync_period = float(self.get_parameter('sync_period').value)
        self.sync_offset = float(self.get_parameter('sync_offset').value)
        self.client = ActionClient(self, NavigateToPose, self.get_parameter('action').value)
        self.sent_at = None

    def now_s(self):
        """Return the node's clock (simulation time with use_sim_time), in seconds."""
        return self.get_clock().now().nanoseconds * 1e-9

    def wait_until(self, done, timeout=None):
        """Spin until done() or for timeout seconds of the node's clock; return done()."""
        end = None if timeout is None else self.now_s() + timeout
        while rclpy.ok() and not done():
            if end is not None and self.now_s() > end:
                break
            rclpy.spin_once(self, timeout_sec=0.05)
        return done()

    def run(self):
        """Send the goal and wait for its end; return the outcome as a word."""
        if not self.client.wait_for_server(timeout_sec=120.0):
            return 'no action server'
        # On simulation time the clock reads 0 until /clock arrives
        self.wait_until(lambda: self.now_s() > 0.0)
        start = next_sync_time(self.now_s(), self.sync_period, self.sync_offset)
        self.wait_until(lambda: self.now_s() >= start)

        x, y, theta_deg = self.goal
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = self.global_frame
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        goal.pose.pose.orientation.z = math.sin(math.radians(theta_deg) / 2.0)
        goal.pose.pose.orientation.w = math.cos(math.radians(theta_deg) / 2.0)
        self.sent_at = self.now_s()
        self.get_logger().info(
            f'goal ({x}, {y}, {theta_deg} deg) sent at t = {self.sent_at:.1f} s')
        sent = self.client.send_goal_async(goal)
        if not self.wait_until(sent.done, 30.0):
            return 'not answered'
        handle = sent.result()
        if not handle.accepted:
            return 'rejected'
        result = handle.get_result_async()
        if not self.wait_until(result.done, self.timeout):
            cancel = handle.cancel_goal_async()
            self.wait_until(cancel.done, 5.0)
            return 'timeout'
        status = result.result().status
        return OUTCOMES.get(status, f'status {status}')


def main(args=None):
    rclpy.init(args=args)
    node = SocialTrial()
    outcome = 'interrupted'
    try:
        outcome = node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.report({
            'goal': node.goal,
            'goal_outcome': outcome,
            'sent_at_s': None if node.sent_at is None else round(node.sent_at, 2),
            'robot_track': node.robot_track,
            'people_track': node.people_track,
        })
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
