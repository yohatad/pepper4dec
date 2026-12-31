// test_base_turn.cpp
//
// When Pepper turns its body towards a visitor, and when it must not
// (base_turn.h). A 20 Hz loop turns a simulated body with the velocity the
// class returns.

#include <gtest/gtest.h>

#include <cmath>

#include "overt_attention/base_turn.h"

using overt_attention::BaseTurn;

namespace
{

constexpr double kDeg = M_PI / 180.0;
constexpr double kDt = 0.05;

class BaseTurnTest : public ::testing::Test
{
protected:
  /// Run for `seconds`; `visible` shows a face at `person` (odometry frame).
  void run(double seconds, double person, bool visible = true)
  {
    for (double end = now_ + seconds; now_ < end; now_ += kDt) {
      if (odom_alive_) {turn_.odometry(body_, now_);}
      if (visible) {turn_.sawFace(BaseTurn::wrap(person - body_), now_);}
      velocity_ = turn_.step(now_, allowed_, paused_);
      if (turn_.turning() && !started_) {started_ = now_;}
      EXPECT_LE(std::abs(velocity_), 0.3 + 1e-9);
      body_ += velocity_ * kDt;
      peak_ = std::max(peak_, std::abs(velocity_));
    }
  }

  BaseTurn turn_;
  double now_ = 100.0, body_ = 0.0, velocity_ = 0.0, peak_ = 0.0;
  std::optional<double> started_;
  bool allowed_ = true, paused_ = false, odom_alive_ = true;
};

}  // namespace

TEST_F(BaseTurnTest, TurnsToFaceAVisitorWhoStaysToTheSide)
{
  for (const double person : {70.0 * kDeg, -70.0 * kDeg}) {
    turn_ = BaseTurn();
    body_ = 0.0;
    started_.reset();
    const double t0 = now_;
    run(15.0, person);
    ASSERT_TRUE(started_);
    EXPECT_NEAR(*started_ - t0, 2.5, 0.2);
    EXPECT_NEAR(body_, person, 9.0 * kDeg);
    EXPECT_FALSE(turn_.turning());
    EXPECT_EQ(velocity_, 0.0);
  }
}

TEST_F(BaseTurnTest, GazeFollowsTheVisitorWhileTheBodyTurns)
{
  run(4.0, 70.0 * kDeg);
  ASSERT_TRUE(turn_.turning());
  turn_.odometry(body_, now_);
  EXPECT_NEAR(turn_.gaze() + body_, 70.0 * kDeg, 1.0 * kDeg);
}

TEST_F(BaseTurnTest, LeavesAVisitorInFrontToTheHead)
{
  run(10.0, 35.0 * kDeg);
  EXPECT_EQ(body_, 0.0);
}

TEST_F(BaseTurnTest, IgnoresSomebodyWalkingPast)
{
  // -80 to 80 deg at 20 deg/s (1 deg per step): 2 s beyond 40 deg
  for (int p = -80; p <= 80; ++p) {
    run(kDt, p * kDeg);
  }
  run(3.0, 0.0, false);
  EXPECT_EQ(body_, 0.0);
}

TEST_F(BaseTurnTest, ABriefGlanceIsNotEnoughButAFlickeringFaceIs)
{
  run(1.5, 70.0 * kDeg);
  run(3.0, 0.0, false);
  EXPECT_EQ(body_, 0.0);
  for (int i = 0; i < 8; ++i) {    // seen half the time, as on the robot
    run(0.4, 70.0 * kDeg);
    run(0.4, 70.0 * kDeg, false);
  }
  EXPECT_GT(body_, 0.3);
}

TEST_F(BaseTurnTest, StopsWhenTheVisitorIsLost)
{
  run(3.5, 70.0 * kDeg);
  ASSERT_TRUE(turn_.turning());
  run(1.7, 0.0, false);
  EXPECT_FALSE(turn_.turning());
  EXPECT_EQ(velocity_, 0.0);
}

TEST_F(BaseTurnTest, StopsAtOnceWhenNotAllowed)
{
  run(3.5, 70.0 * kDeg);
  ASSERT_TRUE(turn_.turning());
  allowed_ = false;
  run(kDt, 70.0 * kDeg);
  EXPECT_EQ(velocity_, 0.0);
  const double body = body_;
  run(10.0, 70.0 * kDeg);
  EXPECT_EQ(body_, body);
}

TEST_F(BaseTurnTest, WaitsForAGestureThenFinishesTheTurn)
{
  run(3.5, 70.0 * kDeg);
  paused_ = true;
  run(kDt, 70.0 * kDeg);
  const double body = body_;
  run(2.5, 70.0 * kDeg, false);
  EXPECT_EQ(body_, body);
  paused_ = false;
  run(8.0, 70.0 * kDeg);
  EXPECT_NEAR(body_, 70.0 * kDeg, 9.0 * kDeg);
}

TEST_F(BaseTurnTest, TurnsToAPersonWhoseFaceIsNeverSeen)
{
  for (int i = 0; i < 300; ++i) {
    turn_.odometry(body_, now_);
    turn_.sawPerson(60.0 * kDeg - body_, now_, true);
    run(kDt, 0.0, false);
  }
  EXPECT_NEAR(body_, 60.0 * kDeg, 9.0 * kDeg);
}

TEST_F(BaseTurnTest, ABodyKeepsUpTheWaitForAFaceThatFlickers)
{
  // As on the robot: a face for an instant every 2 s, their body all the time.
  for (int i = 0; i < 200; ++i) {
    turn_.odometry(body_, now_);
    if (i % 40 == 0) {turn_.sawFace(60.0 * kDeg - body_, now_);}
    turn_.sawPerson(60.0 * kDeg - body_, now_, false);
    run(kDt, 0.0, false);
  }
  EXPECT_NEAR(body_, 60.0 * kDeg, 9.0 * kDeg);
}

TEST_F(BaseTurnTest, SomebodyElseDoesNotStartATurnWhileAFaceIsTracked)
{
  for (int i = 0; i < 200; ++i) {
    turn_.odometry(body_, now_);
    turn_.sawFace(5.0 * kDeg, now_);
    turn_.sawPerson(60.0 * kDeg, now_, false);
    run(kDt, 0.0, false);
  }
  EXPECT_EQ(body_, 0.0);
}

TEST_F(BaseTurnTest, StopsWhenOdometryDies)
{
  run(3.5, 70.0 * kDeg);
  odom_alive_ = false;
  run(0.6, 70.0 * kDeg);
  EXPECT_EQ(velocity_, 0.0);
  EXPECT_FALSE(turn_.turning());
}

TEST_F(BaseTurnTest, GivesUpWhenTheBodyDoesNotTurn)
{
  for (int i = 0; i < 400; ++i) {    // 20 s, wheels blocked
    run(kDt, 70.0 * kDeg);
    body_ = 0.0;
    if (started_ && !turn_.turning()) {return;}
  }
  FAIL() << "kept driving a body that does not turn";
}

TEST_F(BaseTurnTest, TurnsAcrossTheOdometryWrap)
{
  body_ = 170.0 * kDeg;
  run(15.0, -120.0 * kDeg);    // 70 deg to the left, past +-180
  EXPECT_NEAR(body_, 240.0 * kDeg, 9.0 * kDeg);
}

// A seek (SeekVisitors) found the visitor: the turn starts at once, even for
// one only 20 degrees to the side, and ends facing them.
TEST_F(BaseTurnTest, TurnsAtOnceToAVisitorASeekFound)
{
  for (const double person : {20.0 * kDeg, -100.0 * kDeg}) {
    turn_ = BaseTurn();
    body_ = 0.0;
    turn_.odometry(body_, now_);
    ASSERT_TRUE(turn_.turnTo(person, now_));
    EXPECT_TRUE(turn_.turning());
    run(15.0, person);
    EXPECT_NEAR(body_, person, 9.0 * kDeg);
    EXPECT_FALSE(turn_.turning());
  }
}

TEST_F(BaseTurnTest, NoSeekTurnWithoutOdometryOrWhenAlreadyFacingTheVisitor)
{
  EXPECT_FALSE(turn_.turnTo(60.0 * kDeg, now_));     // no odometry yet
  turn_.odometry(0.0, now_);
  EXPECT_FALSE(turn_.turnTo(5.0 * kDeg, now_));      // within the stop angle
  EXPECT_FALSE(turn_.turning());
  ASSERT_TRUE(turn_.yaw());
  EXPECT_EQ(*turn_.yaw(), 0.0);
}
