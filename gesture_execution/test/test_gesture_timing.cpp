// Copyright 2026 Carnegie Mellon University Africa
/**
 * @file test_gesture_timing.cpp
 * @brief What a goal's gesture_duration means (gesture_timing.h): the total
 *        time of the gesture, for every gesture type.
 */

#include <gtest/gtest.h>

#include "gesture_execution/gesture_timing.h"

namespace gt = gesture_timing;

TEST(RequestedDuration, ZeroMeansDefaultAndValuesAreClamped) {
  EXPECT_EQ(gt::requestedDurationMs(0), 0);
  EXPECT_EQ(gt::requestedDurationMs(-5), 0);
  EXPECT_EQ(gt::requestedDurationMs(300), gt::MIN_GESTURE_DURATION_MS);
  EXPECT_EQ(gt::requestedDurationMs(3000), 3000);
  EXPECT_EQ(gt::requestedDurationMs(60000), gt::MAX_GESTURE_DURATION_MS);
}

TEST(MotionDuration, IsTheTotalNotHalfOfIt) {
  // deictic, bow and nod: 6000 ms is 6 s out and back (it used to be 12 s).
  EXPECT_DOUBLE_EQ(gt::motionDurationS(6000), 6.0);
  EXPECT_DOUBLE_EQ(gt::motionDurationS(1500), 1.5);
}

TEST(MotionDuration, ZeroKeepsThePreviousDefaultOfTwoSeconds) {
  EXPECT_DOUBLE_EQ(gt::motionDurationS(0), 2.0);
}

TEST(DeicticMove, PointsForTheHoldAskedFor) {
  // The tours' 6 s: out in 1.5 s, 3 s of pointing, back in 1.5 s.
  EXPECT_DOUBLE_EQ(gt::deicticMoveS(6.0, 3.0), 1.5);
  EXPECT_DOUBLE_EQ(gt::deicticMoveS(10.0, 5.0), 2.5);
  EXPECT_DOUBLE_EQ(gt::deicticMoveS(6.0, 0.0), 3.0);
  EXPECT_DOUBLE_EQ(gt::deicticMoveS(6.0, -1.0), 3.0);
}

TEST(DeicticMove, AHoldThatDoesNotFitIsShortenedNotTheMoves) {
  EXPECT_DOUBLE_EQ(gt::deicticMoveS(6.0, 5.0), gt::MIN_DEICTIC_MOVE_S);
  // Too short for two 1.5 s moves: thirds, as fast as before there was a hold.
  EXPECT_DOUBLE_EQ(gt::deicticMoveS(3.0, 3.0), 1.0);
  EXPECT_DOUBLE_EQ(gt::deicticMoveS(2.0, 3.0), 2.0 / 3.0);
}

TEST(IconicScale, ZeroKeepsTheGesturesOwnTiming) {
  EXPECT_DOUBLE_EQ(gt::iconicTimeScale(8.2, 0), 1.0);
}

TEST(IconicScale, ScalesToTheRequestedTotal) {
  // The 8.2 s wave asked for 6 s, or slowed to 10 s.
  EXPECT_NEAR(gt::iconicTimeScale(8.2, 6000) * 8.2, 6.0, 1e-9);
  EXPECT_NEAR(gt::iconicTimeScale(8.2, 10000) * 8.2, 10.0, 1e-9);
}

TEST(IconicScale, NeverFasterThanTheSpeedupLimit) {
  // A 3 s wave would be 2.7x its own speed: it plays at 2x, in 4.1 s.
  const double scale = gt::iconicTimeScale(8.2, 3000);
  EXPECT_DOUBLE_EQ(scale, 1.0 / gt::MAX_ICONIC_SPEEDUP);
  EXPECT_NEAR(scale * 8.2, 4.1, 1e-9);
}

TEST(IconicScale, NoNaturalLengthMeansNoScaling) {
  EXPECT_DOUBLE_EQ(gt::iconicTimeScale(0.0, 3000), 1.0);
}
