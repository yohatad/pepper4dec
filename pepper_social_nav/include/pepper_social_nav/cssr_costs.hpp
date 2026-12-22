// Copyright (C) 2026 Upanzi Network. BSD-3-Clause.
/**
 * The cost shapes of the CSSR-Nav social layer (ProxemicLayer), apart from
 * the costmap so they can be tested on their own.
 *
 * Personal space, D1.2 norm 3-1 ("One should maintain a distance of one meter
 * or less when passing someone"): a Gaussian in the GAP between Pepper's
 * outline and the person's, whose width puts the cost at passing_cost where
 * the gap is passing_distance. Older people, D1.2 norm 2-27 as CSSR-Nav
 * implements it: their personal space is elder_space_scale wider, and a
 * rectangle ahead of them (elder_zone_length deep, elder_zone_width wide) costs
 * elder_zone_cost.
 */

#ifndef PEPPER_SOCIAL_NAV__CSSR_COSTS_HPP_
#define PEPPER_SOCIAL_NAV__CSSR_COSTS_HPP_

#include <algorithm>
#include <cmath>

namespace pepper_social_nav
{

/// Highest cost the layer writes: nav2_costmap_2d's MAX_NON_OBSTACLE. People
/// are a cost to avoid, never a wall: lethal or inscribed cells would make the
/// planner fail when someone stands in a doorway.
constexpr double kMaxSocialCost = 252.0;

/**
 * Width of the personal space Gaussian, so that its cost has fallen from
 * kMaxSocialCost (bodies touching) to passing_cost at passing_distance.
 */
inline double personalSpaceSigma(double passing_distance, double passing_cost)
{
  const double cost = std::clamp(passing_cost, 1e-3, kMaxSocialCost - 1e-3);
  return std::max(passing_distance, 1e-3) / std::sqrt(2.0 * std::log(kMaxSocialCost / cost));
}

/// Personal space cost at a gap (m) between Pepper's outline and the person's.
inline double personalSpaceCost(double gap, double sigma)
{
  const double g = std::max(gap, 0.0);
  return kMaxSocialCost * std::exp(-(g * g) / (2.0 * sigma * sigma));
}

/// Gap beyond which the personal space cost is below 1, i.e. nothing.
inline double personalSpaceReach(double sigma)
{
  return sigma * std::sqrt(2.0 * std::log(kMaxSocialCost));
}

/// One person as the layer sees them, in the costmap frame.
struct SocialPerson
{
  double x{0.0};
  double y{0.0};
  double vx{0.0};
  double vy{0.0};
  bool facing_known{false};
  double theta{0.0};      ///< facing, when facing_known
  bool older{false};
};

/// The layer's settings, one switch per norm.
struct SocialCostParams
{
  bool personal_space{true};      ///< D1.2 3-1
  double sigma{0.39};             ///< from personalSpaceSigma()
  double person_radius{0.25};     ///< m, half a person's shoulder width
  double robot_radius{0.25};      ///< m, Pepper's inscribed radius
  /// Ahead of a walking person the bubble is up to this many times longer
  /// (reached at 1.2 m/s), so Pepper does not cut across their path.
  bool use_velocity_scaling{true};
  double walking_front_scale{2.0};
  /// D1.2 2-27, as in CSSR-Nav: older people's wider personal space and the
  /// zone ahead of them. elder_zone_cost 0 keeps only the wider space.
  bool elder_norm{true};
  double elder_space_scale{1.2};
  double elder_zone_length{2.0};
  double elder_zone_width{2.0};
  double elder_zone_cost{180.0};
};

/**
 * Cost a person adds at the point (wx, wy): personal space plus, for an older
 * person whose facing is known, the zone ahead of them (summed, as in
 * CSSR-Nav's C_cultural), capped at kMaxSocialCost.
 */
inline double socialCost(const SocialPerson & p, double wx, double wy, const SocialCostParams & c)
{
  const double dx = wx - p.x;
  const double dy = wy - p.y;
  double cost = 0.0;

  if (c.personal_space) {
    double along = dx;
    double across = dy;
    const double speed = std::hypot(p.vx, p.vy);
    if (c.use_velocity_scaling && speed > 1e-3) {
      // Into the walker's frame; shrink distances ahead of them, which
      // stretches the bubble along their path.
      const double h = std::atan2(p.vy, p.vx);
      along = dx * std::cos(h) + dy * std::sin(h);
      across = -dx * std::sin(h) + dy * std::cos(h);
      if (along > 0.0) {
        along /= 1.0 + (c.walking_front_scale - 1.0) * std::min(1.0, speed / 1.2);
      }
    }
    double gap = std::hypot(along, across) - c.person_radius - c.robot_radius;
    if (p.older && c.elder_norm) {
      gap /= c.elder_space_scale;
    }
    cost += personalSpaceCost(gap, c.sigma);
  }

  if (c.elder_norm && p.older && p.facing_known) {
    const double ahead = dx * std::cos(p.theta) + dy * std::sin(p.theta);
    const double side = -dx * std::sin(p.theta) + dy * std::cos(p.theta);
    if (ahead >= 0.0 && ahead <= c.elder_zone_length &&
      std::fabs(side) <= c.elder_zone_width / 2.0)
    {
      cost += c.elder_zone_cost;
    }
  }
  return std::min(cost, kMaxSocialCost);
}

/// Distance from a person beyond which socialCost() is 0.
inline double socialReach(const SocialCostParams & c)
{
  double reach = 0.0;
  if (c.personal_space) {
    const double older = c.elder_norm ? std::max(1.0, c.elder_space_scale) : 1.0;
    reach = c.person_radius + c.robot_radius + personalSpaceReach(c.sigma) * older;
    if (c.use_velocity_scaling) {
      reach *= std::max(1.0, c.walking_front_scale);
    }
  }
  if (c.elder_norm) {
    reach = std::max(reach, std::hypot(c.elder_zone_length, c.elder_zone_width / 2.0));
  }
  return reach;
}

}  // namespace pepper_social_nav

#endif  // PEPPER_SOCIAL_NAV__CSSR_COSTS_HPP_
