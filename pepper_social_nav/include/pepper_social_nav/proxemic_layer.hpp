// Copyright (C) 2026 Upanzi Network. BSD-3-Clause.
/**
 * CSSR-Nav social costmap layer: the space people need, around the bodies the
 * lidar already puts into the costmap.
 *
 * It paints, per tracked person (dec_interfaces/TrackedPeople, by default the
 * tracker's bystanders, so the tour's audience is left out):
 *   - personal space (norm_personal_space, D1.2 3-1), stretched ahead of
 *     someone walking (use_velocity_scaling);
 *   - for an older person (TrackedPerson.older), a wider personal space and a
 *     zone ahead of them (norm_elder_zone, D1.2 2-27 as in CSSR-Nav).
 * The shapes are in cssr_costs.hpp. People are transformed into the costmap's
 * frame, and dropped when the topic is older than message_timeout.
 */

#ifndef PEPPER_SOCIAL_NAV__PROXEMIC_LAYER_HPP_
#define PEPPER_SOCIAL_NAV__PROXEMIC_LAYER_HPP_

#include <mutex>
#include <string>
#include <vector>

#include "dec_interfaces/msg/tracked_people.hpp"
#include "nav2_costmap_2d/layer.hpp"
#include "nav2_costmap_2d/layered_costmap.hpp"
#include "pepper_social_nav/cssr_costs.hpp"
#include "rclcpp/rclcpp.hpp"

namespace pepper_social_nav
{

class ProxemicLayer : public nav2_costmap_2d::Layer
{
public:
  ProxemicLayer() = default;

  void onInitialize() override;
  void updateBounds(
    double robot_x, double robot_y, double robot_yaw,
    double * min_x, double * min_y, double * max_x, double * max_y) override;
  void updateCosts(
    nav2_costmap_2d::Costmap2D & master_grid,
    int min_i, int min_j, int max_i, int max_j) override;

  void reset() override;
  bool isClearable() override {return false;}

private:
  void peopleCallback(const dec_interfaces::msg::TrackedPeople::SharedPtr msg);
  /// The people to paint now, in the costmap frame: none when stale.
  std::vector<SocialPerson> currentPeople();

  rclcpp::Subscription<dec_interfaces::msg::TrackedPeople>::SharedPtr sub_;
  dec_interfaces::msg::TrackedPeople msg_;
  rclcpp::Time last_msg_time_{0, 0, RCL_ROS_TIME};
  std::mutex mutex_;

  std::vector<SocialPerson> people_;   ///< this cycle's, from updateBounds
  bool have_last_bounds_{false};       ///< last cycle painted, to clear it
  double last_min_x_{0.0}, last_min_y_{0.0}, last_max_x_{0.0}, last_max_y_{0.0};

  std::string topic_;
  double message_timeout_{1.0};
  SocialCostParams params_;
};

}  // namespace pepper_social_nav

#endif  // PEPPER_SOCIAL_NAV__PROXEMIC_LAYER_HPP_
