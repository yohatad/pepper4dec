/* gaze_filter.h
 *
 * Steadies the per-frame mutual-gaze decision of one or more tracked faces.
 *
 * SixDRepNet's head-pose estimate wobbles by a few degrees from frame to frame
 * on a small, compressed face crop, so a fixed threshold on each frame's angles
 * makes "engaged" flicker whenever the true angle sits near it. Two fixes:
 *
 *  - smoothing: each face's yaw and pitch are averaged over the last
 *    smoothing_s seconds (exponential, time-based, so it does not depend on
 *    the frame rate);
 *  - hysteresis: a face becomes engaged when both smoothed angles are within
 *    enter_deg, and stays engaged until either leaves exit_deg (> enter_deg).
 *
 * A face unseen for longer than forget_s starts over (not engaged), so a new
 * visitor who gets an old track ID inherits nothing.
 *
 * Pure C++, no ROS: the node passes each face's ID, raw angles and the time.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Date: December 26, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 */

#ifndef FACE_DETECTION__GAZE_FILTER_H_
#define FACE_DETECTION__GAZE_FILTER_H_

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>

/** @brief Settings of GazeFilter (face_detection parameters of the same names). */
struct GazeFilterSettings
{
  double enter_deg = 20.0;    ///< sixdrepnet_headpose_angle: become engaged within this
  double exit_deg = 25.0;     ///< gaze_exit_angle: stay engaged until outside this
  double smoothing_s = 0.2;   ///< gaze_smoothing_s: time constant of the angle average; 0 = off
  double forget_s = 1.0;      ///< a face unseen this long starts over
};

/** @brief Smoothed, hysteretic mutual gaze per face ID. */
class GazeFilter
{
public:
  explicit GazeFilter(const GazeFilterSettings & settings = GazeFilterSettings())
  : settings_(settings)
  {
    // exit below enter would make a face drop out the moment it got in.
    settings_.exit_deg = std::max(settings_.exit_deg, settings_.enter_deg);
  }

  /** @brief Add one frame's raw angles (degrees) of face *id* at time *now* (s); return engaged. */
  bool update(const std::string & id, double yaw_deg, double pitch_deg, double now)
  {
    auto it = faces_.find(id);
    if (it == faces_.end() || now - it->second.last_seen > settings_.forget_s ||
      now < it->second.last_seen)
    {
      Face fresh;
      fresh.yaw = yaw_deg;
      fresh.pitch = pitch_deg;
      fresh.last_seen = now;
      fresh.engaged = within(fresh, settings_.enter_deg);
      faces_[id] = fresh;
      return fresh.engaged;
    }
    Face & f = it->second;
    const double dt = now - f.last_seen;
    const double alpha = settings_.smoothing_s > 0.0 ?
      1.0 - std::exp(-dt / settings_.smoothing_s) : 1.0;
    f.yaw += alpha * (yaw_deg - f.yaw);
    f.pitch += alpha * (pitch_deg - f.pitch);
    f.last_seen = now;
    f.engaged = within(f, f.engaged ? settings_.exit_deg : settings_.enter_deg);
    return f.engaged;
  }

  /** @brief Drop faces unseen for longer than forget_s at time *now*. */
  void prune(double now)
  {
    for (auto it = faces_.begin(); it != faces_.end(); ) {
      if (now - it->second.last_seen > settings_.forget_s) {
        it = faces_.erase(it);
      } else {
        ++it;
      }
    }
  }

  /** @brief Forget every face. */
  void clear() {faces_.clear();}

  /** @brief Number of faces remembered. */
  size_t size() const {return faces_.size();}

  /** @brief The settings in use (exit_deg raised to enter_deg if it was below). */
  const GazeFilterSettings & settings() const {return settings_;}

private:
  struct Face
  {
    double yaw = 0.0;
    double pitch = 0.0;
    double last_seen = 0.0;
    bool engaged = false;
  };

  static bool within(const Face & f, double limit_deg)
  {
    return std::abs(f.yaw) < limit_deg && std::abs(f.pitch) < limit_deg;
  }

  GazeFilterSettings settings_;
  std::unordered_map<std::string, Face> faces_;
};

#endif  // FACE_DETECTION__GAZE_FILTER_H_
