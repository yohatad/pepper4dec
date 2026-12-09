// test_head_motion.cpp
//
// Nods and head shakes are made around where the head is looking, not from
// straight ahead (head_motion.h), and overt_attention is told to leave the
// head alone for exactly the gestures that move it.

#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include "gesture_execution/head_motion.h"

namespace hm = head_motion;

TEST(HeadMotion, NodGoesDownUpAndBackAroundTheGaze)
{
  // Head turned 0.5 rad towards a visitor, slightly up.
  const auto w = hm::nodWaypoints(-0.1, 0.5, 0.3);
  ASSERT_EQ(w.size(), 3u);
  for (const auto & p : w) {
    EXPECT_DOUBLE_EQ(p[1], 0.5);    // yaw stays on the visitor
  }
  EXPECT_NEAR(w[0][0], 0.0, 1e-9);    // down by a third
  EXPECT_NEAR(w[1][0], -0.3, 1e-9);   // up by two thirds
  EXPECT_DOUBLE_EQ(w[2][0], -0.1);    // back to the gaze
}

TEST(HeadMotion, NodKeepsItsSizeNearThePitchLimits)
{
  for (const double pitch : {-0.68, 0.6}) {   // at a tall visitor; at the floor
    const auto w = hm::nodWaypoints(pitch, 0.0, 0.45);
    EXPECT_NEAR(w[0][0] - w[1][0], 0.45, 1e-9) << pitch;
    EXPECT_GE(w[1][0], hm::kPitchMin);
    EXPECT_LE(w[0][0], hm::kPitchMax);
    EXPECT_DOUBLE_EQ(w[2][0], pitch);
  }
}

TEST(HeadMotion, ShakeTurnsBothWaysAroundTheGaze)
{
  const auto w = hm::shakeWaypoints(-0.1, -0.4, 0.2);
  ASSERT_EQ(w.size(), 4u);
  for (const auto & p : w) {
    EXPECT_DOUBLE_EQ(p[0], -0.1);    // never tilts
  }
  EXPECT_NEAR(w[0][1], -0.6, 1e-9);
  EXPECT_NEAR(w[1][1], -0.23, 1e-9);
  EXPECT_NEAR(w[2][1], -0.55, 1e-9);
  EXPECT_DOUBLE_EQ(w[3][1], -0.4);   // back to the gaze
}

TEST(HeadMotion, ShakeStaysWithinTheYawLimits)
{
  for (const double yaw : {-2.0, 2.0}) {
    for (const auto & p : hm::shakeWaypoints(0.0, yaw, 0.3)) {
      EXPECT_LE(std::abs(p[1]), hm::kYawLimit);
    }
  }
}

TEST(HeadMotion, KnowsWhichGesturesMoveTheHead)
{
  const std::vector<std::string> none;
  for (const std::string t : {"deictic", "nod", "head_shake", "bow"}) {
    EXPECT_TRUE(hm::movesHead(t, none)) << t;
  }
  EXPECT_FALSE(hm::movesHead("iconic", {"RArm"}));               // wave, shake
  EXPECT_TRUE(hm::movesHead("iconic", {"LArm", "RArm", "Leg"}));  // welcome bends
  EXPECT_FALSE(hm::movesHead("shake", {"RArm"}));                 // the handshake
}
