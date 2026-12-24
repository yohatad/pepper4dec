// Copyright 2026 Carnegie Mellon University Africa
/**
 * @file gesture_timing.h
 * @brief How long a gesture takes: what a goal's gesture_duration means.
 *
 * gesture_duration is the total time of the gesture, in ms, for every type:
 *
 *  - iconic (wave, welcome, shake): the waypoint times in gesture.yaml are
 *    scaled to that total, keeping the gesture's rhythm; never faster than
 *    MAX_ICONIC_SPEEDUP times its own timing (a shorter request plays at
 *    that limit). 0 = the gesture's own timing.
 *  - deictic, bow, nod: out and back in that total. 0 = DEFAULT_MOTION_DURATION_MS.
 *    A deictic gesture holds the point in between (deicticMoveS).
 *
 * Requests are clamped to [MIN_GESTURE_DURATION_MS, MAX_GESTURE_DURATION_MS].
 * Pure functions, no ROS: tested in test/test_gesture_timing.cpp.
 */

#pragma once

#include <algorithm>
#include <cstdint>

namespace gesture_timing
{

constexpr int64_t MIN_GESTURE_DURATION_MS = 1000;
constexpr int64_t MAX_GESTURE_DURATION_MS = 12000;
/** Deictic, bow and nod when gesture_duration is 0 (what 0 gave before: 2 s). */
constexpr int64_t DEFAULT_MOTION_DURATION_MS = 2000;
/** An iconic arm with no times in gesture.yaml, when gesture_duration is 0. */
constexpr int64_t DEFAULT_ICONIC_DURATION_MS = 3000;
/** A hold never makes the arm go out, or back, in less than this (s). */
constexpr double MIN_DEICTIC_MOVE_S = 1.5;
/** Iconic gestures play at most this many times faster than their own timing. */
constexpr double MAX_ICONIC_SPEEDUP = 2.0;

/** A goal's gesture_duration, clamped; 0 (or less) stays 0 = "the default". */
inline int64_t requestedDurationMs(int64_t gesture_duration_ms)
{
  if (gesture_duration_ms <= 0) {
    return 0;
  }
  return std::clamp(gesture_duration_ms, MIN_GESTURE_DURATION_MS, MAX_GESTURE_DURATION_MS);
}

/** Total seconds of a deictic, bow or nod gesture (out and back). */
inline double motionDurationS(int64_t requested_ms)
{
  return static_cast<double>(requested_ms > 0 ? requested_ms : DEFAULT_MOTION_DURATION_MS) /
         1000.0;
}

/**
 * Seconds a deictic gesture's arm takes to go out, and again to come back; it
 * points for the rest of the gesture, total_s - 2 * this.
 *
 * @param total_s  motionDurationS(goal)
 * @param hold_s   how long to point, wanted. Shortened when it would leave less
 *                 than MIN_DEICTIC_MOVE_S each way, or than a third of a
 *                 gesture too short for that.
 */
inline double deicticMoveS(double total_s, double hold_s)
{
  return std::max(
    (total_s - std::max(hold_s, 0.0)) / 2.0, std::min(MIN_DEICTIC_MOVE_S, total_s / 3.0));
}

/**
 * Factor to multiply an iconic gesture's waypoint times by.
 *
 * @param natural_s     the gesture's own length (its last waypoint time)
 * @param requested_ms  requestedDurationMs(goal); 0 keeps the own timing
 * @return requested / natural, but at least 1 / MAX_ICONIC_SPEEDUP
 */
inline double iconicTimeScale(double natural_s, int64_t requested_ms)
{
  if (requested_ms <= 0 || natural_s <= 0.0) {
    return 1.0;
  }
  const double scale = (static_cast<double>(requested_ms) / 1000.0) / natural_s;
  return std::max(scale, 1.0 / MAX_ICONIC_SPEEDUP);
}

}  // namespace gesture_timing
