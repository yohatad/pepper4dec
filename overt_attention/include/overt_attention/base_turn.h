// base_turn.h
//
// Turns Pepper's body towards a visitor who stays far to one side, so the
// head does not stay turned to an extreme angle. This class only decides; it
// has no ROS in it (tested in test_base_turn.cpp). OvertAttentionNode feeds
// it what it sees and publishes the velocity it returns.
//
// A visitor (their face, or their body when the face cannot be seen) who stays
// beyond `start` for `dwell` seconds, in about the same place, starts a turn;
// somebody walking past does not. Their direction is kept in the odometry
// frame, so while the body turns the head can be turned back by the same
// amount (gaze()) and stay on them.

#pragma once

#include <algorithm>
#include <cmath>
#include <optional>

namespace overt_attention
{

struct BaseTurnConfig
{
  double start = 40.0 * M_PI / 180.0;      // rad: a face beyond this ...
  double dwell = 2.5;                      // s: ... for this long starts a turn
  double stop = 8.0 * M_PI / 180.0;        // rad: facing the visitor
  double max_speed = 0.3;                  // rad/s
  double lost_timeout = 1.5;               // s: turning without seeing anybody
};

class BaseTurn
{
public:
  void configure(const BaseTurnConfig & config) {config_ = config;}

  static double wrap(double angle) {return std::remainder(angle, 2.0 * M_PI);}

  /// The body's yaw in the odometry frame.
  void odometry(double yaw, double now)
  {
    odom_yaw_ = yaw;
    odom_time_ = now;
  }

  /// The face being tracked, `bearing` rad left of straight ahead of the body.
  void sawFace(double bearing, double now)
  {
    if (turning_) {
      refine(bearing, now);
      return;
    }
    if (!odom_yaw_) {
      return;
    }
    if (std::abs(bearing) < config_.start) {
      waiting_ = false;
      return;
    }
    const double world = wrap(*odom_yaw_ + bearing);
    if (waiting_ && now - last_seen_ <= kFlicker && std::abs(wrap(world - anchor_)) <= kSamePlace) {
      target_ = wrap(target_ + kSmoothing * wrap(world - target_));
    } else {
      waiting_ = true;
      waiting_since_ = now;
      anchor_ = target_ = world;
    }
    last_seen_ = now;
  }

  /// A person whose face is not detected now: close and to the side, Pepper
  /// often sees only their body. Counts like a face if no face is being
  /// tracked (`alone`); otherwise it only keeps up a wait or a turn for a
  /// face that flickers, as it may be somebody else.
  void sawPerson(double bearing, double now, bool alone)
  {
    if (turning_ || alone) {
      sawFace(bearing, now);
      return;
    }
    if (waiting_ && odom_yaw_ &&
      std::abs(wrap(*odom_yaw_ + bearing - anchor_)) <= kSamePlace)
    {
      last_seen_ = now;
    }
  }

  /// Advance one tick; returns the angular velocity (rad/s, left positive).
  /// Not `allowed`: give the turn up. `paused` (a gesture): stand still, go
  /// on afterwards.
  double step(double now, bool allowed, bool paused)
  {
    const double dt = std::clamp(now - last_step_, 0.0, 0.2);
    last_step_ = now;
    const bool odom_ok = odom_yaw_ && now - odom_time_ <= kOdomTimeout;

    if (!turning_) {
      if (!allowed || paused || !odom_ok || (waiting_ && now - last_seen_ > kFlicker)) {
        waiting_ = false;
      }
      if (!waiting_ || now < cooldown_until_ || now - waiting_since_ < config_.dwell) {
        return 0.0;
      }
      waiting_ = false;
      turning_ = true;
      speed_ = 0.0;
      // Twice the time the turn should take, then something is wrong.
      deadline_ = now + 3.0 + 2.0 * std::abs(remaining()) / config_.max_speed;
    }

    if (paused && allowed && odom_ok) {
      last_seen_ = now;      // the gesture swings the camera: no fair view
      deadline_ += dt;
      speed_ = 0.0;
      return 0.0;
    }
    if (!allowed || !odom_ok || now - last_seen_ > config_.lost_timeout || now > deadline_ ||
      std::abs(remaining()) <= config_.stop)
    {
      abort(now);
      return 0.0;
    }
    const double size = std::min(std::max(std::abs(remaining()), kMinSpeed), config_.max_speed);
    const double wanted = std::copysign(size, remaining());
    speed_ += std::clamp(wanted - speed_, -kAcceleration * dt, kAcceleration * dt);
    return speed_;
  }

  /// Turn at once to a visitor `bearing` rad left of straight ahead, without
  /// waiting for them to stay to the side (a seek found them). False, and no
  /// turn, without odometry or when they are already within `stop`.
  bool turnTo(double bearing, double now)
  {
    if (!odom_yaw_ || std::abs(bearing) <= config_.stop) {
      return false;
    }
    target_ = wrap(*odom_yaw_ + bearing);
    turning_ = true;
    waiting_ = false;
    speed_ = 0.0;
    last_seen_ = now;
    last_step_ = now;
    deadline_ = now + 3.0 + 2.0 * std::abs(bearing) / config_.max_speed;
    return true;
  }

  /// Give up the turn and the wait for one.
  void abort(double now)
  {
    turning_ = false;
    waiting_ = false;
    speed_ = 0.0;
    cooldown_until_ = now + kCooldown;
  }

  bool turning() const {return turning_;}

  /// The body's yaw in the odometry frame, if known.
  std::optional<double> yaw() const {return odom_yaw_;}

  /// Where the visitor is now, rad left of straight ahead: the head's yaw.
  double gaze() const {return remaining();}

private:
  static constexpr double kFlicker = 1.0;                      // s unseen still counts as staying
  static constexpr double kSamePlace = 20.0 * M_PI / 180.0;    // rad, staying rather than walking
  static constexpr double kOtherPerson = 35.0 * M_PI / 180.0;  // rad, not the visitor turned to
  static constexpr double kSmoothing = 0.3;
  static constexpr double kOdomTimeout = 0.5;                  // s
  static constexpr double kCooldown = 2.0;                     // s between turns
  static constexpr double kMinSpeed = 0.12;                    // rad/s
  static constexpr double kAcceleration = 0.5;                 // rad/s^2

  double remaining() const {return odom_yaw_ ? wrap(target_ - *odom_yaw_) : 0.0;}

  void refine(double bearing, double now)
  {
    const double error = wrap(*odom_yaw_ + bearing - target_);
    if (std::abs(error) > kOtherPerson) {
      return;
    }
    target_ = wrap(target_ + kSmoothing * error);
    last_seen_ = now;
  }

  BaseTurnConfig config_;
  std::optional<double> odom_yaw_;
  double odom_time_ = -1e9;
  bool waiting_ = false;      // a face is far to the side, not yet for `dwell`
  bool turning_ = false;
  double waiting_since_ = 0.0;
  double last_seen_ = -1e9;
  double anchor_ = 0.0;       // odometry frame: where the wait started
  double target_ = 0.0;       // odometry frame: the visitor
  double speed_ = 0.0;
  double last_step_ = 0.0;
  double deadline_ = 0.0;
  double cooldown_until_ = 0.0;
};

}  // namespace overt_attention
