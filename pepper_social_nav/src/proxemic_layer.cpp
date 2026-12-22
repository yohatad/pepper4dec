// Copyright (C) 2026 Upanzi Network. BSD-3-Clause.
/** Implementation of the CSSR-Nav social costmap layer. */

#include "pepper_social_nav/proxemic_layer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "nav2_costmap_2d/cost_values.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "tf2/utils.h"

namespace pepper_social_nav
{

void ProxemicLayer::onInitialize()
{
  auto node = node_.lock();
  if (!node) {
    throw std::runtime_error{"ProxemicLayer: failed to lock node"};
  }

  declareParameter("enabled", rclcpp::ParameterValue(true));
  declareParameter("topic", rclcpp::ParameterValue(std::string("/people_tracker/bystanders")));
  declareParameter("message_timeout", rclcpp::ParameterValue(1.0));
  declareParameter("norm_personal_space", rclcpp::ParameterValue(true));
  declareParameter("passing_distance", rclcpp::ParameterValue(1.0));
  declareParameter("passing_cost", rclcpp::ParameterValue(10.0));
  declareParameter("person_radius", rclcpp::ParameterValue(0.25));
  declareParameter("use_velocity_scaling", rclcpp::ParameterValue(true));
  declareParameter("walking_front_scale", rclcpp::ParameterValue(2.0));
  declareParameter("norm_elder_zone", rclcpp::ParameterValue(true));
  declareParameter("elder_space_scale", rclcpp::ParameterValue(1.2));
  declareParameter("elder_zone_length", rclcpp::ParameterValue(2.0));
  declareParameter("elder_zone_width", rclcpp::ParameterValue(2.0));
  declareParameter("elder_zone_cost", rclcpp::ParameterValue(180.0));

  double passing_distance = 1.0;
  double passing_cost = 10.0;
  const auto get = [&](const std::string & name, auto & value) {
      node->get_parameter(name_ + "." + name, value);
    };
  get("enabled", enabled_);
  get("topic", topic_);
  get("message_timeout", message_timeout_);
  get("norm_personal_space", params_.personal_space);
  get("passing_distance", passing_distance);
  get("passing_cost", passing_cost);
  get("person_radius", params_.person_radius);
  get("use_velocity_scaling", params_.use_velocity_scaling);
  get("walking_front_scale", params_.walking_front_scale);
  get("norm_elder_zone", params_.elder_norm);
  get("elder_space_scale", params_.elder_space_scale);
  get("elder_zone_length", params_.elder_zone_length);
  get("elder_zone_width", params_.elder_zone_width);
  get("elder_zone_cost", params_.elder_zone_cost);
  params_.sigma = personalSpaceSigma(passing_distance, passing_cost);

  sub_ = node->create_subscription<dec_interfaces::msg::TrackedPeople>(
    topic_, rclcpp::SensorDataQoS(),
    std::bind(&ProxemicLayer::peopleCallback, this, std::placeholders::_1));

  last_msg_time_ = node->now();
  current_ = true;

  RCLCPP_INFO(
    logger_, "ProxemicLayer '%s' on %s: personal space %s (cost %.0f at %.2f m apart), "
    "elder zone %s", name_.c_str(), topic_.c_str(),
    params_.personal_space ? "on" : "off", passing_cost, passing_distance,
    params_.elder_norm ? "on" : "off");
}

void ProxemicLayer::peopleCallback(const dec_interfaces::msg::TrackedPeople::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(mutex_);
  msg_ = *msg;
  auto node = node_.lock();
  last_msg_time_ = node ? node->now() : last_msg_time_;
}

std::vector<SocialPerson> ProxemicLayer::currentPeople()
{
  dec_interfaces::msg::TrackedPeople msg;
  rclcpp::Time received;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    msg = msg_;
    received = last_msg_time_;
  }
  auto node = node_.lock();
  if (!node || msg.people.empty()) {
    return {};
  }
  // Stale people are dropped, not frozen in place: a lost link must not leave
  // Pepper swerving around where someone used to be.
  if (message_timeout_ > 0.0 && (node->now() - received).seconds() > message_timeout_) {
    return {};
  }

  const std::string & costmap_frame = layered_costmap_->getGlobalFrameID();
  double tx = 0.0, ty = 0.0, yaw = 0.0;
  if (!msg.header.frame_id.empty() && msg.header.frame_id != costmap_frame) {
    try {
      const auto tf = tf_->lookupTransform(
        costmap_frame, msg.header.frame_id, tf2::TimePointZero);
      tx = tf.transform.translation.x;
      ty = tf.transform.translation.y;
      yaw = tf2::getYaw(tf.transform.rotation);
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN_THROTTLE(
        logger_, *node->get_clock(), 5000, "ProxemicLayer: no transform %s <- %s: %s",
        costmap_frame.c_str(), msg.header.frame_id.c_str(), ex.what());
      return {};
    }
  }
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);

  std::vector<SocialPerson> people;
  people.reserve(msg.people.size());
  for (const auto & p : msg.people) {
    SocialPerson sp;
    sp.x = tx + c * p.pose.x - s * p.pose.y;
    sp.y = ty + s * p.pose.x + c * p.pose.y;
    sp.vx = c * p.velocity.x - s * p.velocity.y;
    sp.vy = s * p.velocity.x + c * p.velocity.y;
    sp.facing_known = p.facing_known;
    sp.theta = p.pose.theta + yaw;
    sp.older = p.older;
    people.push_back(sp);
  }
  return people;
}

void ProxemicLayer::updateBounds(
  double /*robot_x*/, double /*robot_y*/, double /*robot_yaw*/,
  double * min_x, double * min_y, double * max_x, double * max_y)
{
  people_.clear();
  if (enabled_) {
    people_ = currentPeople();
  }

  // Nav2 recomposes the master grid only inside the bounds the layers report:
  // the area painted last cycle is included so that cost goes away when the
  // person has moved on.
  if (have_last_bounds_) {
    *min_x = std::min(*min_x, last_min_x_);
    *min_y = std::min(*min_y, last_min_y_);
    *max_x = std::max(*max_x, last_max_x_);
    *max_y = std::max(*max_y, last_max_y_);
  }
  have_last_bounds_ = false;
  if (people_.empty()) {
    return;
  }

  const double reach = socialReach(params_);
  last_min_x_ = last_min_y_ = std::numeric_limits<double>::max();
  last_max_x_ = last_max_y_ = std::numeric_limits<double>::lowest();
  for (const auto & p : people_) {
    last_min_x_ = std::min(last_min_x_, p.x - reach);
    last_min_y_ = std::min(last_min_y_, p.y - reach);
    last_max_x_ = std::max(last_max_x_, p.x + reach);
    last_max_y_ = std::max(last_max_y_, p.y + reach);
  }
  have_last_bounds_ = true;
  *min_x = std::min(*min_x, last_min_x_);
  *min_y = std::min(*min_y, last_min_y_);
  *max_x = std::max(*max_x, last_max_x_);
  *max_y = std::max(*max_y, last_max_y_);
}

void ProxemicLayer::updateCosts(
  nav2_costmap_2d::Costmap2D & master_grid,
  int min_i, int min_j, int max_i, int max_j)
{
  if (!enabled_ || people_.empty()) {
    return;
  }
  const double inscribed = layered_costmap_->getInscribedRadius();
  if (inscribed > 0.0) {
    params_.robot_radius = inscribed;
  }
  const double reach = socialReach(params_);

  for (const auto & p : people_) {
    int i0, j0, i1, j1;
    master_grid.worldToMapEnforceBounds(p.x - reach, p.y - reach, i0, j0);
    master_grid.worldToMapEnforceBounds(p.x + reach, p.y + reach, i1, j1);
    i0 = std::max(i0, min_i);
    j0 = std::max(j0, min_j);
    i1 = std::min(i1 + 1, max_i);
    j1 = std::min(j1 + 1, max_j);

    for (int j = j0; j < j1; ++j) {
      for (int i = i0; i < i1; ++i) {
        const auto mi = static_cast<unsigned int>(i);
        const auto mj = static_cast<unsigned int>(j);
        const unsigned char old_cost = master_grid.getCost(mi, mj);
        if (old_cost == nav2_costmap_2d::NO_INFORMATION) {
          continue;
        }
        double wx, wy;
        master_grid.mapToWorld(mi, mj, wx, wy);
        const double cost = socialCost(p, wx, wy, params_);
        if (cost < 1.0) {
          continue;
        }
        master_grid.setCost(
          mi, mj, std::max(old_cost, static_cast<unsigned char>(std::lround(cost))));
      }
    }
  }
}

void ProxemicLayer::reset()
{
  std::lock_guard<std::mutex> lock(mutex_);
  msg_.people.clear();
}

}  // namespace pepper_social_nav

PLUGINLIB_EXPORT_CLASS(pepper_social_nav::ProxemicLayer, nav2_costmap_2d::Layer)
