/* turn_in_place.h
 *
 * "Did the collision monitor slow a turn in place?", kept free of ROS types so
 * it can be tested directly (test/test_turn_in_place.cpp).
 *
 * Why this exists: Humble's collision_monitor slowdown scales the whole
 * command, turning included. MEASURED in Gazebo on the lab tour (2026-12-27):
 * turns in place (vx 0, wz 0.3 rad/s) next to the exhibits came out at
 * 0.09 rad/s, 286 commands in 4 min. Pepper's footprint is a 0.25 m circle,
 * so turning in place sweeps nothing new: sensor_guard gives such a turn its
 * requested rate back, in the slow zone and in the stop zone alike (user,
 * 2026-12-28: a turn in place should be fast in both). Driving, or driving
 * while turning, keeps the monitor's slowdown and stop.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Email: yohatad123@gmail.com
 * Date: December 27, 2026
 * Version: v1.0
 *
 * Copyright (C) 2026 Carnegie Mellon University Africa
 * This software is provided 'as-is' for research and educational purposes
 * within the DEC project.
 */

#pragma once

#include <cmath>

namespace pepper_navigation
{

struct Velocity
{
  double vx = 0.0;
  double vy = 0.0;
  double wz = 0.0;
};

/// The turn rate to pass on. requested: the collision monitor's input
/// (cmd_vel_raw), received requested_age_s ago; monitored: its output.
/// The requested rate when the request is a turn in place (|vx|, |vy| at most
/// max_linear) that the monitor slowed or stopped; otherwise the monitored
/// rate. A request older than max_age_s is not trusted to be the one the
/// monitor answered.
inline double turnRate(
  const Velocity & requested, double requested_age_s, const Velocity & monitored,
  double max_linear, double max_age_s)
{
  const bool in_place =
    std::abs(requested.vx) <= max_linear && std::abs(requested.vy) <= max_linear;
  const bool fresh = requested_age_s >= 0.0 && requested_age_s <= max_age_s;
  // Stopped (zero), or the same direction and smaller (slowed). A turn the
  // other way, or a faster one, is the monitor's own and is kept.
  const bool stopped = monitored.wz == 0.0 && requested.wz != 0.0;
  const bool slowed = monitored.wz * requested.wz > 0.0 &&
    std::abs(monitored.wz) < std::abs(requested.wz);
  return in_place && fresh && (stopped || slowed) ? requested.wz : monitored.wz;
}

}  // namespace pepper_navigation
