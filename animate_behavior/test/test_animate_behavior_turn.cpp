// IdleTurn against a simulated base that reacts late and coasts, as Pepper does.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <deque>

#include "animate_behavior/animate_behavior_turn.h"

using animate_behavior_motion::IdleTurn;

namespace
{
constexpr double kDt = 1.0 / 30.0;
double deg(double rad) {return rad * 180.0 / M_PI;}

struct Base
{
  double now = 0.0, x = 0.0, yaw = 0.0, home = 0.0;
  double stuck_until = 0.0;
  double furthest = 0.0;
  std::deque<double> pipeline = std::deque<double>(15, 0.0);   // 0.5 s from command to motion

  void run(IdleTurn & turn, double seconds)
  {
    for (const double end = now + seconds; now < end; now += kDt) {
      turn.odometry(x, 0.0, IdleTurn::wrap(yaw), now);
      pipeline.push_back(turn.step(now));
      if (now >= stuck_until) {yaw += pipeline.front() * kDt;}
      pipeline.pop_front();
      furthest = std::max(furthest, std::abs(yaw - home));
    }
  }
  void turnOnce(IdleTurn & turn)
  {
    run(turn, kDt);
    EXPECT_TRUE(turn.start(now));
    run(turn, 12.0);
    EXPECT_FALSE(turn.turning());
  }
};
}  // namespace

TEST(IdleTurn, GoesOutAndBackWithin30Degrees) {
  IdleTurn turn;
  Base base;
  base.yaw = base.home = 3.0;   // the way out crosses +-180 degrees
  for (int i = 0; i < 10; ++i) {
    base.turnOnce(turn);
    EXPECT_NEAR(deg(base.yaw - base.home), i % 2 == 0 ? 28.0 : 0.0, 3.0);
  }
  EXPECT_LE(deg(base.furthest), 30.0);
}

TEST(IdleTurn, AMissedTurnDoesNotShiftTheHome) {
  IdleTurn turn;
  Base base;
  base.stuck_until = 15.0;      // the whole first turn and the start of the second
  for (int i = 0; i < 9; ++i) {
    base.turnOnce(turn);
  }
  EXPECT_LE(deg(base.furthest), 30.0);
}

TEST(IdleTurn, StoppedHalfwayItGoesBackToTheSameHome) {
  IdleTurn turn;
  Base base;
  base.run(turn, kDt);
  ASSERT_TRUE(turn.start(base.now));
  base.run(turn, 2.0);
  turn.stop();                  // the goal ended; a new one starts later
  base.run(turn, 5.0);
  ASSERT_GT(deg(base.yaw), 14.0);
  base.turnOnce(turn);
  EXPECT_NEAR(deg(base.yaw), 0.0, 3.0);
}

TEST(IdleTurn, TakesANewHomeAfterPepperWasMoved) {
  IdleTurn turn;
  Base base;
  base.turnOnce(turn);
  base.x = 2.0;
  base.yaw = base.home = -1.0;
  base.furthest = 0.0;
  base.turnOnce(turn);
  EXPECT_NEAR(deg(base.yaw - base.home), 28.0, 3.0);
}

TEST(IdleTurn, DoesNotTurnBlind) {
  IdleTurn turn;
  EXPECT_FALSE(turn.start(0.0));
  turn.odometry(0.0, 0.0, 0.0, 0.0);
  ASSERT_TRUE(turn.start(0.1));
  EXPECT_GT(turn.step(0.2), 0.0);
  EXPECT_EQ(turn.step(1.0), 0.0);   // odometry lost
  EXPECT_FALSE(turn.turning());
}
