/* test_gaze_filter.cpp
 *
 * Unit tests for GazeFilter: the smoothing and hysteresis that steady the
 * per-frame mutual-gaze decision of face_detection.
 *
 * Pure data structure: no ROS graph, no models, no camera. Angles and times
 * are hand-picked so the expected result follows from the definitions
 * (enter within enter_deg, leave past exit_deg, exponential average with
 * time constant smoothing_s, start over after forget_s).
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Date: December 26, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 */

#include <gtest/gtest.h>

#include <cmath>
#include <string>

#include "face_detection/gaze_filter.h"

namespace
{

GazeFilterSettings settings(double smoothing_s)
{
  GazeFilterSettings s;
  s.enter_deg = 20.0;
  s.exit_deg = 25.0;
  s.smoothing_s = smoothing_s;
  s.forget_s = 1.0;
  return s;
}

constexpr double kFrame = 1.0 / 30.0;

}  // namespace

// First sight: the raw angles decide, against the enter threshold.
TEST(GazeFilter, FirstFrameUsesEnterThreshold) {
  GazeFilter f(settings(0.2));
  EXPECT_TRUE(f.update("a", 10.0, -5.0, 0.0));
  EXPECT_FALSE(f.update("b", 22.0, 0.0, 0.0));   // between enter and exit: not yet
  EXPECT_FALSE(f.update("c", 0.0, -21.0, 0.0));  // pitch alone is enough to fail
}

// Without smoothing, hysteresis alone: in at < 20, out only at >= 25.
TEST(GazeFilter, HysteresisKeepsEngagedBetweenThresholds) {
  GazeFilter f(settings(0.0));
  double t = 0.0;
  EXPECT_FALSE(f.update("a", 22.0, 0.0, t += kFrame));
  EXPECT_TRUE(f.update("a", 19.0, 0.0, t += kFrame));
  EXPECT_TRUE(f.update("a", 22.0, 0.0, t += kFrame));   // inside the band: stays
  EXPECT_TRUE(f.update("a", 24.9, 0.0, t += kFrame));
  EXPECT_FALSE(f.update("a", 25.0, 0.0, t += kFrame));  // past exit: out
  EXPECT_FALSE(f.update("a", 22.0, 0.0, t += kFrame));  // band again: stays out
}

// The flicker case: the estimate jumps between 18 and 23 deg every frame.
// Per frame at 20 deg that is on/off/on/off; filtered it never drops out.
TEST(GazeFilter, AlternatingNoiseNearThresholdDoesNotFlicker) {
  GazeFilter f(settings(0.2));
  double t = 0.0;
  ASSERT_TRUE(f.update("a", 18.0, 0.0, t));
  int changes = 0;
  bool last = true;
  for (int i = 1; i < 90; ++i) {
    bool now = f.update("a", (i % 2) ? 23.0 : 18.0, 0.0, t += kFrame);
    changes += (now != last);
    last = now;
  }
  EXPECT_EQ(changes, 0);
  EXPECT_TRUE(last);
}

// One wild frame (a bad estimate) does not knock an engaged face out.
TEST(GazeFilter, SingleOutlierIsAbsorbed) {
  GazeFilter f(settings(0.2));
  double t = 0.0;
  for (int i = 0; i < 30; ++i) {
    ASSERT_TRUE(f.update("a", 5.0, 0.0, t += kFrame));
  }
  EXPECT_TRUE(f.update("a", 60.0, 0.0, t += kFrame));
  EXPECT_TRUE(f.update("a", 5.0, 0.0, t += kFrame));
}

// A real turn away still ends engagement, within a few time constants.
TEST(GazeFilter, RealTurnAwayEndsEngagement) {
  GazeFilter f(settings(0.2));
  double t = 0.0;
  for (int i = 0; i < 30; ++i) {
    ASSERT_TRUE(f.update("a", 0.0, 0.0, t += kFrame));
  }
  // Average after a step to 45 deg: 45 (1 - exp(-dt / 0.2)), past 25 deg
  // once dt > 0.2 ln(45 / 20) = 0.16 s, so out at the 5th frame (0.17 s).
  double turned_at = t;
  double out_at = -1.0;
  for (int i = 0; i < 30 && out_at < 0.0; ++i) {
    if (!f.update("a", 45.0, 0.0, t += kFrame)) {out_at = t;}
  }
  ASSERT_GT(out_at, 0.0);
  EXPECT_NEAR(out_at - turned_at, 0.2 * std::log(45.0 / 20.0), 1.5 * kFrame);
}

// Smoothing is by time, not by frame count: one 0.2 s step equals six 1/30 s steps.
TEST(GazeFilter, SmoothingDependsOnElapsedTimeNotFrameRate) {
  GazeFilter slow(settings(0.2));
  GazeFilter fast(settings(0.2));
  slow.update("a", 40.0, 0.0, 0.0);
  fast.update("a", 40.0, 0.0, 0.0);
  // Both fall to 0 deg; the average after 0.2 s is 40 / e = 14.7 deg either way.
  bool slow_engaged = slow.update("a", 0.0, 0.0, 0.2);
  bool fast_engaged = false;
  for (int i = 1; i <= 6; ++i) {
    fast_engaged = fast.update("a", 0.0, 0.0, i * kFrame);
  }
  EXPECT_TRUE(slow_engaged);
  EXPECT_EQ(slow_engaged, fast_engaged);
  // Just before, at 0.1 s, the average is 40 exp(-0.5) = 24.3 deg: not engaged yet.
  GazeFilter early(settings(0.2));
  early.update("a", 40.0, 0.0, 0.0);
  EXPECT_FALSE(early.update("a", 0.0, 0.0, 0.1));
}

// Faces are independent.
TEST(GazeFilter, FacesAreTrackedSeparately) {
  GazeFilter f(settings(0.2));
  EXPECT_TRUE(f.update("a", 0.0, 0.0, 0.0));
  EXPECT_FALSE(f.update("b", 40.0, 0.0, 0.0));
  EXPECT_TRUE(f.update("a", 0.0, 0.0, kFrame));
  EXPECT_FALSE(f.update("b", 40.0, 0.0, kFrame));
  EXPECT_EQ(f.size(), 2u);
}

// A face unseen past forget_s starts over: an old average does not carry to
// whoever gets that track ID next.
TEST(GazeFilter, UnseenFaceStartsOver) {
  GazeFilter f(settings(0.2));
  EXPECT_TRUE(f.update("a", 0.0, 0.0, 0.0));
  EXPECT_FALSE(f.update("a", 22.0, 0.0, 1.5));   // fresh: 22 is outside enter
  EXPECT_TRUE(f.update("a", 0.0, 0.0, 2.0));
  EXPECT_TRUE(f.update("a", 22.0, 0.0, 2.0 + kFrame));  // not fresh: inside exit, stays
}

TEST(GazeFilter, PruneDropsOnlyStaleFaces) {
  GazeFilter f(settings(0.2));
  f.update("old", 0.0, 0.0, 0.0);
  f.update("new", 0.0, 0.0, 0.9);
  f.prune(1.5);
  EXPECT_EQ(f.size(), 1u);
  f.clear();
  EXPECT_EQ(f.size(), 0u);
}

// An exit angle below the enter angle is raised to it (no instant drop-out).
TEST(GazeFilter, ExitBelowEnterIsRaised) {
  GazeFilterSettings s = settings(0.0);
  s.exit_deg = 10.0;
  GazeFilter f(s);
  EXPECT_DOUBLE_EQ(f.settings().exit_deg, 20.0);
  EXPECT_TRUE(f.update("a", 15.0, 0.0, 0.0));
  EXPECT_TRUE(f.update("a", 15.0, 0.0, kFrame));
}
