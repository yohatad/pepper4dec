// Copyright (C) 2026 Upanzi Network. BSD-3-Clause.
/** Tests for the social layer's cost shapes (cssr_costs.hpp). */

#include <gtest/gtest.h>

#include <cmath>

#include "pepper_social_nav/cssr_costs.hpp"

using pepper_social_nav::SocialCostParams;
using pepper_social_nav::SocialPerson;
using pepper_social_nav::kMaxSocialCost;
using pepper_social_nav::personalSpaceCost;
using pepper_social_nav::personalSpaceReach;
using pepper_social_nav::personalSpaceSigma;
using pepper_social_nav::socialCost;
using pepper_social_nav::socialReach;

namespace
{

/// The overlay's defaults: passing_cost 10 at a 1 m gap, radii 0.25 m.
SocialCostParams defaults()
{
  SocialCostParams c;
  c.sigma = personalSpaceSigma(1.0, 10.0);
  return c;
}

/// A person at the origin, standing, facing +x when facing_known.
SocialPerson standing(bool older = false, bool facing_known = false)
{
  SocialPerson p;
  p.older = older;
  p.facing_known = facing_known;
  return p;
}

}  // namespace

TEST(PersonalSpace, PassingCostAtPassingDistance)
{
  const double sigma = personalSpaceSigma(1.0, 10.0);
  EXPECT_NEAR(personalSpaceCost(1.0, sigma), 10.0, 1e-9);
  EXPECT_DOUBLE_EQ(personalSpaceCost(0.0, sigma), kMaxSocialCost);
  EXPECT_DOUBLE_EQ(personalSpaceCost(-0.3, sigma), kMaxSocialCost);  // overlapping
}

TEST(PersonalSpace, FallsWithTheGapAndEndsAtItsReach)
{
  const double sigma = personalSpaceSigma(1.0, 10.0);
  double previous = kMaxSocialCost + 1.0;
  for (double gap = 0.0; gap <= 2.0; gap += 0.05) {
    const double cost = personalSpaceCost(gap, sigma);
    EXPECT_LT(cost, previous) << "gap " << gap;
    previous = cost;
  }
  EXPECT_NEAR(personalSpaceCost(personalSpaceReach(sigma), sigma), 1.0, 1e-9);
}

TEST(PersonalSpace, ShorterThanThePapersBubble)
{
  // CSSR-Nav's 200*exp(-d^2/0.5) + 128*exp(-d^2/2) still costs 78 one metre
  // from the person's centre and 17 at two; with passing_distance 1 m between
  // outlines (1.5 m between centres) the cost is 10 there and under 1 at 2 m.
  const SocialCostParams c = defaults();
  EXPECT_NEAR(socialCost(standing(), 1.5, 0.0, c), 10.0, 1e-6);
  EXPECT_LT(socialCost(standing(), 2.0, 0.0, c), 1.0);
  EXPECT_GT(socialCost(standing(), 1.0, 0.0, c), 100.0);
}

TEST(ElderSpace, OlderPeopleGetMoreRoom)
{
  const SocialCostParams c = defaults();
  for (double d : {0.8, 1.2, 1.6}) {
    EXPECT_GT(socialCost(standing(true), 0.0, d, c), socialCost(standing(false), 0.0, d, c))
      << "at " << d << " m";
  }
  // x1.2: the passing cost moves from a 1.0 m gap to a 1.2 m gap.
  EXPECT_NEAR(socialCost(standing(true), 0.5 + 1.2, 0.0, c), 10.0, 1e-6);
}

TEST(ElderZone, AheadOfAnOlderPersonFacingKnown)
{
  SocialCostParams c = defaults();
  c.personal_space = false;   // the zone alone
  const SocialPerson older = standing(true, true);
  EXPECT_DOUBLE_EQ(socialCost(older, 1.5, 0.0, c), 180.0);    // ahead
  EXPECT_DOUBLE_EQ(socialCost(older, 1.9, 0.9, c), 180.0);    // ahead, to the side
  EXPECT_DOUBLE_EQ(socialCost(older, -1.5, 0.0, c), 0.0);     // behind
  EXPECT_DOUBLE_EQ(socialCost(older, 1.5, 1.2, c), 0.0);      // wider than 2 m
  EXPECT_DOUBLE_EQ(socialCost(older, 2.2, 0.0, c), 0.0);      // deeper than 2 m

  SocialPerson turned = older;
  turned.theta = M_PI / 2.0;   // facing +y
  EXPECT_DOUBLE_EQ(socialCost(turned, 0.0, 1.5, c), 180.0);
  EXPECT_DOUBLE_EQ(socialCost(turned, 1.5, 0.0, c), 0.0);
}

TEST(ElderZone, NeedsOlderFacingAndTheSwitch)
{
  SocialCostParams c = defaults();
  c.personal_space = false;
  EXPECT_DOUBLE_EQ(socialCost(standing(true, false), 1.5, 0.0, c), 0.0);   // facing unknown
  EXPECT_DOUBLE_EQ(socialCost(standing(false, true), 1.5, 0.0, c), 0.0);   // not older
  c.elder_norm = false;
  EXPECT_DOUBLE_EQ(socialCost(standing(true, true), 1.5, 0.0, c), 0.0);
}

TEST(ElderNorm, OffTreatsOlderPeopleAsEveryoneElse)
{
  SocialCostParams c = defaults();
  c.elder_norm = false;
  for (double x : {0.8, 1.2, 1.6, 2.5}) {
    EXPECT_DOUBLE_EQ(
      socialCost(standing(true, true), x, 0.0, c),
      socialCost(standing(false, true), x, 0.0, c));
  }
}

TEST(ElderZone, AddsToPersonalSpaceUpToTheCap)
{
  const SocialCostParams c = defaults();
  const SocialPerson older = standing(true, true);
  SocialCostParams space_only = c;
  space_only.elder_zone_cost = 0.0;
  const double space = socialCost(older, 1.6, 0.0, space_only);
  EXPECT_NEAR(socialCost(older, 1.6, 0.0, c), std::min(space + 180.0, kMaxSocialCost), 1e-9);
  EXPECT_DOUBLE_EQ(socialCost(older, 0.6, 0.0, c), kMaxSocialCost);
}

TEST(Walking, LongerAheadThanBehind)
{
  const SocialCostParams c = defaults();
  SocialPerson walker = standing();
  walker.vx = 1.2;
  EXPECT_GT(socialCost(walker, 2.0, 0.0, c), socialCost(walker, -2.0, 0.0, c));
  EXPECT_NEAR(socialCost(walker, -1.5, 0.0, c), 10.0, 1e-6);   // behind: as standing
  SocialCostParams off = c;
  off.use_velocity_scaling = false;
  EXPECT_NEAR(socialCost(walker, 2.0, 0.0, off), socialCost(walker, -2.0, 0.0, off), 1e-9);
}

TEST(Reach, NothingBeyondIt)
{
  const SocialCostParams c = defaults();
  const double reach = socialReach(c) + 1e-3;   // just past it
  SocialPerson worst = standing(true, true);
  worst.vx = 2.0;   // walking fast, older, facing known
  for (int k = 0; k < 72; ++k) {
    const double a = k * M_PI / 36.0;
    EXPECT_LT(socialCost(worst, reach * std::cos(a), reach * std::sin(a), c), 1.0)
      << "at " << a << " rad";
  }
}
