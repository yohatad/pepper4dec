#!/usr/bin/env python3
"""
social_metrics.py: measure socially aware navigation until Ctrl-C.

Records what pepper_social_nav.metrics lists (closest approaches, time in
people's personal space and in the zone ahead of older people, path length,
duration, stops, collision monitor interventions) while the robot is driven,
then logs the summary and writes ~/.ros/social_metrics_<label>.json.

Usage:
    ros2 run pepper_social_nav social_metrics.py --ros-args -p label:=baseline
    # drive the route, then Ctrl-C for the summary
    # in Gazebo: -p use_sim_time:=true -p pedestrians_topic:=/sim/people

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: December 22, 2026
Version: v1.1

Copyright (C) 2026 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import rclpy

from pepper_social_nav.metrics import SocialMetrics


def main(args=None):
    rclpy.init(args=args)
    node = SocialMetrics()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.report()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
