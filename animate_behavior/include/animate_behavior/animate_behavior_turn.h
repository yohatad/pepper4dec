/* animate_behavior_turn.h
 *
 * The base turns of the idle animation: out from the heading Pepper started
 * with, and back to it. Steered by the measured heading, not by time: Pepper
 * can take seconds to start moving and coasts after a stop, so timed turns
 * add up to a drift. This class only decides; it has no ROS in it.
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 */

#pragma once

#include <algorithm>
#include <cmath>

namespace animate_behavior_motion
{

class IdleTurn
{
public:
  static constexpr double kAngle = 28.0 * M_PI / 180.0;   // rad; must stay within 30 deg of home

  static double wrap(double angle) {return std::remainder(angle, 2.0 * M_PI);}

  /// Pepper's pose in the odometry frame.
  void odometry(double x, double y, double yaw, double now)
  {
    x_ = x;
    y_ = y;
    yaw_ = yaw;
    odom_time_ = now;
  }

  /// Begin a turn: out if Pepper is at home, otherwise back. False without odometry.
  bool start(double now)
  {
    if (turning_) {return true;}
    if (now - odom_time_ > kOdomTimeout) {return false;}
    // Moved since the last turn by something else (navigation, attention): a new home.
    if (!has_home_ || std::hypot(x_ - last_x_, y_ - last_y_) > kMoved ||
      std::abs(wrap(yaw_ - last_yaw_)) > kTurned)
    {
      has_home_ = true;
      home_ = yaw_;
    }
    target_ = std::abs(wrap(yaw_ - home_)) > kAngle / 2.0 ? home_ : wrap(home_ + kAngle);
    deadline_ = now + kGiveUp;
    turning_ = true;
    return true;
  }

  /// The angular velocity to command now (rad/s, left positive); 0 ends the turn.
  double step(double now)
  {
    if (!turning_) {return 0.0;}
    const double remaining = wrap(target_ - yaw_);
    if (std::abs(remaining) <= kArrived || now > deadline_ || now - odom_time_ > kOdomTimeout) {
      stop();
      return 0.0;
    }
    return std::copysign(
      std::clamp(kGain * std::abs(remaining), kMinSpeed, kMaxSpeed), remaining);
  }

  void stop()
  {
    if (!turning_) {return;}
    turning_ = false;
    last_x_ = x_;
    last_y_ = y_;
    last_yaw_ = yaw_;
  }

  bool turning() const {return turning_;}

private:
  static constexpr double kMaxSpeed = 0.3;                  // rad/s
  static constexpr double kMinSpeed = 0.1;                  // rad/s
  static constexpr double kGain = 0.8;                      // 1/s: slows down before the target
  static constexpr double kArrived = 3.0 * M_PI / 180.0;    // rad: it coasts this far at kMinSpeed
  static constexpr double kGiveUp = 10.0;                   // s
  static constexpr double kOdomTimeout = 0.5;               // s
  static constexpr double kMoved = 0.1;                     // m
  static constexpr double kTurned = 12.0 * M_PI / 180.0;    // rad, more than it coasts

  double x_ = 0.0, y_ = 0.0, yaw_ = 0.0, odom_time_ = -1e9;
  double last_x_ = 0.0, last_y_ = 0.0, last_yaw_ = 0.0;     // where the last turn ended
  bool has_home_ = false;
  double home_ = 0.0;
  double target_ = 0.0;
  double deadline_ = 0.0;
  bool turning_ = false;
};

}  // namespace animate_behavior_motion
