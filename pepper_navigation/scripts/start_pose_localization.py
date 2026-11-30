#!/usr/bin/env python3
"""Localization from wheel odometry and a known start pose, for testing without the lidar.

The robot is placed at a marked spot whose pose in the map is known (the
start_x, start_y, start_yaw_deg parameters). On the first wheel-odometry
message this node fixes map -> odom so that the robot is at that pose, and
from then on the robot's map pose is just the wheel odometry carried through
that fixed transform. Nothing corrects the drift, so it is only good for short
runs in a small area; put the robot back on the spot and call
/start_pose_localization/reset to start again.

Publishes:
    /tf_static  map -> odom (fixed at the start, again on each reset)
    /localization/pose (nav_msgs/Odometry, frame map, child base_footprint):
        what gesture_execution reads for pointing; the other profiles get it
        from their localizer.

Subscribes:
    /pepper_odom (nav_msgs/Odometry): naoqi_driver's wheel odometry, the same
        input wheel_odom_tf turns into odom -> base_footprint.

Services:
    /start_pose_localization/reset (std_srvs/Trigger): the robot is on the
        start spot again; re-anchor on the next odometry message.

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: November 29, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import math

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster


def yaw_of(q):
    """Yaw of a quaternion message (planar robot)."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def compose(a, b):
    """Planar transform a * b; each is (x, y, yaw)."""
    ax, ay, ath = a
    bx, by, bth = b
    return (ax + bx * math.cos(ath) - by * math.sin(ath),
            ay + bx * math.sin(ath) + by * math.cos(ath),
            math.atan2(math.sin(ath + bth), math.cos(ath + bth)))


def inverse(a):
    """Inverse of a planar transform (x, y, yaw)."""
    x, y, th = a
    return (-x * math.cos(th) - y * math.sin(th), x * math.sin(th) - y * math.cos(th), -th)


def map_to_odom(start, odom_pose):
    """Return the map -> odom that puts the robot (at odom_pose in odom) at start in map."""
    return compose(start, inverse(odom_pose))


class StartPoseLocalization(Node):
    """Anchors wheel odometry to the map at a known start pose."""

    def __init__(self):
        """Read the start pose and wait for the first odometry message."""
        super().__init__('start_pose_localization')
        self.declare_parameter('start_x', 0.0)
        self.declare_parameter('start_y', 0.0)
        self.declare_parameter('start_yaw_deg', 0.0)
        self.declare_parameter('odom_topic', '/pepper_odom')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_footprint')
        p = self.get_parameter
        self.start = (float(p('start_x').value), float(p('start_y').value),
                      math.radians(float(p('start_yaw_deg').value)))
        self.map_frame = p('map_frame').value
        self.odom_frame = p('odom_frame').value
        self.base_frame = p('base_frame').value

        self.anchor = None          # map -> odom, (x, y, yaw)
        self.tf_static = StaticTransformBroadcaster(self)
        self.pose_pub = self.create_publisher(Odometry, '/localization/pose', 10)
        self.create_subscription(Odometry, p('odom_topic').value, self.on_odom, 50)
        self.create_service(Trigger, '~/reset', self.on_reset)
        self.get_logger().info(
            'start_pose_localization: robot starts at (%.2f, %.2f, %.0f deg) in %s; '
            'waiting for %s' % (self.start[0], self.start[1], math.degrees(self.start[2]),
                                self.map_frame, p('odom_topic').value))

    def on_reset(self, _request, response):
        """Re-anchor on the next odometry message (robot back on the start spot)."""
        self.anchor = None
        response.success = True
        response.message = 're-anchoring at the start pose on the next odometry message'
        self.get_logger().info('start_pose_localization: %s' % response.message)
        return response

    def on_odom(self, msg):
        """Anchor on the first message; publish the map pose on every one."""
        odom_pose = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                     yaw_of(msg.pose.pose.orientation))
        if self.anchor is None:
            self.anchor = map_to_odom(self.start, odom_pose)
            self.publish_anchor(msg.header.stamp)
            self.get_logger().info(
                'start_pose_localization: anchored, map -> odom = (%.3f, %.3f, %.1f deg)' % (
                    self.anchor[0], self.anchor[1], math.degrees(self.anchor[2])))
        x, y, yaw = compose(self.anchor, odom_pose)
        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.map_frame
        out.child_frame_id = self.base_frame
        out.pose.pose.position.x = x
        out.pose.pose.position.y = y
        out.pose.pose.orientation.z = math.sin(yaw / 2.0)
        out.pose.pose.orientation.w = math.cos(yaw / 2.0)
        out.twist = msg.twist       # base-frame velocity, unchanged by the anchor
        self.pose_pub.publish(out)

    def publish_anchor(self, stamp):
        """Latch map -> odom on /tf_static."""
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = self.map_frame
        t.child_frame_id = self.odom_frame
        t.transform.translation.x = self.anchor[0]
        t.transform.translation.y = self.anchor[1]
        t.transform.rotation.z = math.sin(self.anchor[2] / 2.0)
        t.transform.rotation.w = math.cos(self.anchor[2] / 2.0)
        self.tf_static.sendTransform(t)


def main(args=None):
    """Spin StartPoseLocalization until shutdown."""
    rclpy.init(args=args)
    node = StartPoseLocalization()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
