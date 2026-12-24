// head_motion.h
//
// Nods and shakes made around wherever the head is looking. The nod used to
// go between fixed head angles (straight ahead), as NAOqi's own Yes_* / No_*
// animations do: on Pepper, with the head turned 30 deg towards a visitor,
// those swung it to straight ahead and left it 31 deg up (2026-12-09). Made
// from the current head angles, the gesture stays on the visitor, and
// overt_attention (which holds the head meanwhile, see head_busy) carries on
// from there.
//
// No ROS: tested in test_head_motion.cpp.

#pragma once

#include <algorithm>
#include <string>
#include <vector>

namespace head_motion
{

// Pepper's head joint limits (rad), from the NAOqi documentation.
constexpr double kYawLimit = 2.0857;
constexpr double kPitchMin = -0.7068;   // up
constexpr double kPitchMax = 0.6371;    // down

inline double clampYaw(double yaw) {return std::clamp(yaw, -kYawLimit, kYawLimit);}
inline double clampPitch(double pitch) {return std::clamp(pitch, kPitchMin, kPitchMax);}

/// Waypoints as {HeadPitch, HeadYaw}, played from where the head is now:
/// the current angles are not repeated as a first waypoint, so no time is
/// spent standing still.
using Waypoints = std::vector<std::vector<double>>;

/// How many times a nod of `duration_s` goes down and up: at least 1.2 s
/// each, so that it is not hurried, and twice at most.
inline int nodCount(double duration_s)
{
  return std::clamp(static_cast<int>(duration_s / 1.2 + 1e-6), 1, 2);
}

/// A nod: `count` times down by 0.4 of `swing_rad` and up past the gaze by
/// 0.6, then back to (pitch, yaw). NAOqi's Yes_1 goes 9 deg down and 19 up;
/// at 23 deg this is 9 and 14, as more looked exaggerated on Pepper. Near a
/// joint limit (looking up at a tall visitor) the swing is moved off the
/// limit, so the nod stays as big.
inline Waypoints nodWaypoints(double pitch, double yaw, double swing_rad, int count)
{
  double down = pitch + 0.4 * swing_rad;
  double up = pitch - 0.6 * swing_rad;
  if (up < kPitchMin) {
    down += kPitchMin - up;
    up = kPitchMin;
  }
  if (down > kPitchMax) {
    up -= down - kPitchMax;
    down = kPitchMax;
  }
  Waypoints waypoints;
  for (int i = 0; i < count; ++i) {
    waypoints.push_back({down, yaw});
    waypoints.push_back({clampPitch(up), yaw});
  }
  waypoints.push_back({pitch, yaw});
  return waypoints;
}

/// A shake shaped like NAOqi's No_3 (measured: 20 deg right, 17 left, 15
/// right): three swings, the first of `angle_rad`, and back to (pitch, yaw).
inline Waypoints shakeWaypoints(double pitch, double yaw, double angle_rad)
{
  return {{pitch, clampYaw(yaw - angle_rad)}, {pitch, clampYaw(yaw + 0.85 * angle_rad)},
    {pitch, clampYaw(yaw - 0.75 * angle_rad)}, {pitch, yaw}};
}

/// True when a gesture moves the head, or the camera in it: pointing turns
/// the head to the target, nod and head_shake move it, a bow or an iconic
/// gesture with the "Leg" part tilts the whole upper body. Arm-only iconic gestures
/// leave it alone. overt_attention does not aim while this is true.
inline bool movesHead(
  const std::string & gesture_type, const std::vector<std::string> & iconic_parts)
{
  if (gesture_type == "deictic" || gesture_type == "nod" || gesture_type == "head_shake" ||
    gesture_type == "bow")
  {
    return true;
  }
  return std::find(iconic_parts.begin(), iconic_parts.end(), "Leg") != iconic_parts.end();
}

}  // namespace head_motion
