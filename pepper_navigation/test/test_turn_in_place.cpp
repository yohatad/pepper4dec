// sensor_guard's turn in place: the collision monitor's slowdown and stop act
// on the turn too; a turn in place keeps its requested rate in both.

#include <gtest/gtest.h>

#include "pepper_navigation/turn_in_place.h"

using pepper_navigation::turnRate;
using pepper_navigation::Velocity;

namespace
{
constexpr double kMaxLinear = 0.01;
constexpr double kMaxAge = 0.25;

double rate(const Velocity & requested, const Velocity & monitored, double age = 0.05)
{
  return turnRate(requested, age, monitored, kMaxLinear, kMaxAge);
}
}  // namespace

TEST(TurnInPlace, SlowedTurnInPlaceKeepsItsRate)
{
  // As measured in Gazebo: 0.3 rad/s came out at 0.09 (slowdown_ratio 0.3)
  EXPECT_DOUBLE_EQ(rate({0.0, 0.0, 0.3}, {0.0, 0.0, 0.09}), 0.3);
  EXPECT_DOUBLE_EQ(rate({0.0, 0.0, -0.3}, {0.0, 0.0, -0.09}), -0.3);
  // A crawl below the threshold still counts as turning in place
  EXPECT_DOUBLE_EQ(rate({0.005, -0.005, 0.3}, {0.0015, -0.0015, 0.09}), 0.3);
}

TEST(TurnInPlace, StoppedTurnInPlaceKeepsItsRate)
{
  // The stop zone: the footprint is a circle, so turning sweeps nothing new
  EXPECT_DOUBLE_EQ(rate({0.0, 0.0, 0.6}, {0.0, 0.0, 0.0}), 0.6);
  EXPECT_DOUBLE_EQ(rate({0.0, 0.0, -0.6}, {0.0, 0.0, 0.0}), -0.6);
  // Nothing asked, nothing given
  EXPECT_DOUBLE_EQ(rate({0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}), 0.0);
}

TEST(TurnInPlace, StoppedDrivingStaysStopped)
{
  EXPECT_DOUBLE_EQ(rate({0.2, 0.0, 0.3}, {0.0, 0.0, 0.0}), 0.0);
}

TEST(TurnInPlace, DrivingWhileTurningKeepsTheSlowdown)
{
  EXPECT_DOUBLE_EQ(rate({0.2, 0.0, 0.3}, {0.06, 0.0, 0.09}), 0.09);
  EXPECT_DOUBLE_EQ(rate({0.0, 0.05, 0.3}, {0.0, 0.015, 0.09}), 0.09);
}

TEST(TurnInPlace, UnslowedOrOtherCommandsPassAsTheyAre)
{
  // Not slowed
  EXPECT_DOUBLE_EQ(rate({0.0, 0.0, 0.3}, {0.0, 0.0, 0.3}), 0.3);
  // The other way round, or larger: not a slowdown of this request
  EXPECT_DOUBLE_EQ(rate({0.0, 0.0, 0.3}, {0.0, 0.0, -0.09}), -0.09);
  EXPECT_DOUBLE_EQ(rate({0.0, 0.0, 0.1}, {0.0, 0.0, 0.3}), 0.3);
}

TEST(TurnInPlace, OldOrMissingRequestIsNotTrusted)
{
  EXPECT_DOUBLE_EQ(rate({0.0, 0.0, 0.3}, {0.0, 0.0, 0.09}, 0.5), 0.09);
  // Never received: age from kNeverSeen is huge
  EXPECT_DOUBLE_EQ(rate({0.0, 0.0, 0.3}, {0.0, 0.0, 0.09}, 1e30), 0.09);
  EXPECT_DOUBLE_EQ(rate({0.0, 0.0, 0.3}, {0.0, 0.0, 0.09}, -1.0), 0.09);
}
