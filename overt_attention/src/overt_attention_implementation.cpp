/* overt_attention_implementation.cpp
 *
 * Implements OvertAttentionNode, the improved attention controller for
 * Pepper's overt attention system: Priority 1: Engaged Faces | Priority 2:
 * Detected Faces | Priority 3: Saliency (with cooldown + IOR). See
 * overt_attention_interface.h for the full subscriber/publisher/parameter
 * reference.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Email: yohatad123@gmail.com
 * Date: June 12, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 * This software is provided 'as-is' for research and educational purposes
 * within the DEC project.
 */

#include "overt_attention/overt_attention_interface.h"

OvertAttentionNode::OvertAttentionNode(const rclcpp::NodeOptions & options)
: LifecycleNode("overt_attention", options)
{
  try {
    topics_config_ = loadTopicsConfig("overt_attention", "data/pepper_topics.yaml");
    RCLCPP_INFO(get_logger(), "Loaded topics configuration from overt_attention package");
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "Failed to load topics configuration: %s", e.what());
    throw;
  }

  // System parameters
  declare_parameter("camera_type", std::string("pepper"));
  declare_parameter("start_enabled", true);
  declare_parameter("move_to_default_on_disable", true);
  declare_parameter("verbose_mode", false);
  declare_parameter("default_yaw", 0.0);
  declare_parameter("default_pitch", -0.2);
  declare_parameter("default_move_speed", 0.1);

  // Joint limits for saliency
  declare_parameter("saliency_yaw_lim", 1.2);
  declare_parameter("saliency_pitch_up", 0.0);
  declare_parameter("saliency_pitch_dn", -0.3);

  // Face parameters
  declare_parameter("face_timeout", 2.0);
  declare_parameter("engaged_priority_bonus", 2.0);
  declare_parameter("face_switch_cooldown", 1.0);
  declare_parameter("prefer_closer_faces", true);
  declare_parameter("max_face_distance", 5.0);

  // Distance filter (faces and persons beyond it are ignored)
  declare_parameter("max_attention_distance", 2.0);
  declare_parameter("face_width_m", 0.31);
  declare_parameter("person_width_m", 0.74);

  // Person parameters (a person in view without a detected face)
  declare_parameter("person_attention", true);
  declare_parameter("person_timeout", 1.5);
  declare_parameter("person_head_fraction", 0.12);
  declare_parameter("person_top_margin_px", 8.0);
  declare_parameter("person_lookup_step", 0.12);

  // Stability parameters (anti-jitter)
  declare_parameter("min_angular_change_deg", 2.0);
  declare_parameter("target_smoothing_alpha", 0.4);

  // Saliency parameters
  declare_parameter("saliency_min_score", 0.30);
  declare_parameter("saliency_min_cooldown", 1.5);
  declare_parameter("saliency_max_dwell", 3.0);
  declare_parameter("saliency_recenter_timeout", 4.0);
  declare_parameter("switch_score_ratio", 1.4);
  declare_parameter("same_target_threshold_deg", 5.0);

  // IOR parameters
  declare_parameter("enable_ior", true);
  declare_parameter("ior_max_suppression", 0.9);
  declare_parameter("ior_half_life", 3.0);
  declare_parameter("ior_radius_deg", 15.0);

  // Turning the body towards a visitor far to the side
  declare_parameter("base_turn_enabled", false);
  declare_parameter("base_turn_start_deg", 40.0);
  declare_parameter("base_turn_dwell", 2.5);
  declare_parameter("base_turn_stop_deg", 8.0);
  declare_parameter("base_turn_max_speed", 0.3);
  declare_parameter("base_turn_lost_timeout", 1.5);
  declare_parameter("base_turn_head_limit_deg", 60.0);
  declare_parameter("base_turn_cmd_vel_topic", std::string("/cmd_vel_raw"));
  declare_parameter("base_turn_odom_topic", std::string("/pepper_odom"));
  // Looking for visitors (/overt_attention/seek_visitors): the head looks this
  // far to each side, holds each step this long for face detection, and the
  // seek gives up after seek_timeout_s.
  declare_parameter("seek_window_deg", 60.0);
  declare_parameter("seek_step_dwell_s", 1.0);
  declare_parameter("seek_timeout_s", 10.0);
  declare_parameter(
    "base_turn_cancel_actions", std::vector<std::string>{
    "/navigate_to_pose", "/navigate_through_poses", "/follow_waypoints", "/follow_path",
    "/spin", "/backup"});
  declare_parameter(
    "base_turn_wait_actions", std::vector<std::string>{"/gesture_execution", "/animate_behavior"});
  // ior_cleanup_threshold_, ior_max_locations_ are fixed (see member
  // initializers) -- internal decay-cleanup bookkeeping, not tuning knobs.
}

OvertAttentionNode::CallbackReturn
OvertAttentionNode::on_configure(const rclcpp_lifecycle::State &)
{
  // Load topics from YAML config
  std::string camera_type = get_parameter("camera_type").as_string();
  std::string face_topic = topics_config_.face;
  std::string saliency_topic = topics_config_.saliency.peak;
  std::string camera_info_topic = selectCameraTopic(
    camera_type, topics_config_.camera_info.pepper, topics_config_.camera_info.realsense);
  std::string head_cmd_topic = topics_config_.joint_angles;
  std::string target_topic = topics_config_.target_angles;

  // Load parameters
  move_to_default_on_disable_ = get_parameter("move_to_default_on_disable").as_bool();
  verbose_mode_ = get_parameter("verbose_mode").as_bool();
  default_yaw_ = get_parameter("default_yaw").as_double();
  default_pitch_ = get_parameter("default_pitch").as_double();
  default_move_speed_ = get_parameter("default_move_speed").as_double();

  // face_yaw_lim_, face_pitch_up_, face_pitch_dn_ are fixed (see member
  // initializers) -- never adjusted from default, unlike the saliency
  // limits below which were tuned narrower for this robot.

  saliency_yaw_lim_ = get_parameter("saliency_yaw_lim").as_double();
  saliency_pitch_up_ = get_parameter("saliency_pitch_up").as_double();
  saliency_pitch_dn_ = get_parameter("saliency_pitch_dn").as_double();

  face_timeout_ = get_parameter("face_timeout").as_double();
  max_attention_distance_ = get_parameter("max_attention_distance").as_double();
  face_width_m_ = get_parameter("face_width_m").as_double();
  person_width_m_ = get_parameter("person_width_m").as_double();
  person_attention_ = get_parameter("person_attention").as_bool();
  person_timeout_ = get_parameter("person_timeout").as_double();
  person_head_fraction_ = get_parameter("person_head_fraction").as_double();
  person_top_margin_px_ = get_parameter("person_top_margin_px").as_double();
  person_lookup_step_ = get_parameter("person_lookup_step").as_double();
  engaged_bonus_ = get_parameter("engaged_priority_bonus").as_double();
  face_switch_cooldown_ = get_parameter("face_switch_cooldown").as_double();
  prefer_closer_ = get_parameter("prefer_closer_faces").as_bool();
  max_face_distance_ = get_parameter("max_face_distance").as_double();

  min_angular_change_ = get_parameter("min_angular_change_deg").as_double() * M_PI / 180.0;
  target_smoothing_alpha_ = get_parameter("target_smoothing_alpha").as_double();

  saliency_min_ = get_parameter("saliency_min_score").as_double();
  min_cooldown_ = get_parameter("saliency_min_cooldown").as_double();
  max_dwell_ = get_parameter("saliency_max_dwell").as_double();
  saliency_recenter_timeout_ = get_parameter("saliency_recenter_timeout").as_double();
  switch_ratio_ = get_parameter("switch_score_ratio").as_double();
  same_target_threshold_ = get_parameter("same_target_threshold_deg").as_double() * M_PI / 180.0;

  enable_ior_ = get_parameter("enable_ior").as_bool();
  ior_max_suppression_ = get_parameter("ior_max_suppression").as_double();
  ior_half_life_ = get_parameter("ior_half_life").as_double();
  ior_radius_ = get_parameter("ior_radius_deg").as_double() * M_PI / 180.0;

  // Enable/disable state
  attention_enabled_ = get_parameter("start_enabled").as_bool();

  // Subscriptions
  auto qos_img = getImageQoS();
  sub_faces_ = create_subscription<dec_interfaces::msg::FaceDetection>(
    face_topic, 10, std::bind(&OvertAttentionNode::onFaces, this, std::placeholders::_1));
  if (person_attention_) {
    sub_persons_ = create_subscription<dec_interfaces::msg::PersonDetection>(
      topics_config_.person, 10,
      std::bind(&OvertAttentionNode::onPersons, this, std::placeholders::_1));
  }
  sub_saliency_ = create_subscription<std_msgs::msg::Float32MultiArray>(
    saliency_topic, 10, std::bind(&OvertAttentionNode::onSaliency, this, std::placeholders::_1));
  sub_caminfo_ = create_subscription<sensor_msgs::msg::CameraInfo>(
    camera_info_topic, qos_img,
    std::bind(&OvertAttentionNode::onCamInfo, this, std::placeholders::_1));
  sub_joint_states_ = create_subscription<sensor_msgs::msg::JointState>(
    "/joint_states", 10,
    std::bind(&OvertAttentionNode::onJointStates, this, std::placeholders::_1));
  // gesture_execution's gestures that move the head (latched topic).
  head_held_ = false;
  sub_head_busy_ = create_subscription<std_msgs::msg::Bool>(
    "/gesture_execution/head_busy", rclcpp::QoS(1).transient_local(),
    [this](const std_msgs::msg::Bool::SharedPtr msg) {
      if (msg->data != head_held_ && verbose_mode_) {
        RCLCPP_INFO(
          get_logger(), "%s", msg->data ? "Head held by gesture_execution" :
          "Head back from gesture_execution");
      }
      head_held_ = msg->data;
    });

  // Publishers
  pub_head_ = create_publisher<naoqi_bridge_msgs::msg::JointAnglesWithSpeed>(head_cmd_topic, 10);
  pub_target_ = create_publisher<geometry_msgs::msg::Vector3>(target_topic, 10);

  // Services
  srv_enable_ = create_service<std_srvs::srv::SetBool>(
    "/overt_attention/set_enabled",
    std::bind(
      &OvertAttentionNode::handleSetEnabled, this, std::placeholders::_1,
      std::placeholders::_2));

  configureBaseTurn();

  std::string status = attention_enabled_ ? "ENABLED" : "DISABLED";
  std::string default_mode = move_to_default_on_disable_ ? "move to default" : "hold position";
  RCLCPP_INFO(get_logger(), "Improved attention controller ready (%s)", status.c_str());
  RCLCPP_INFO(get_logger(), "Service: /overt_attention/set_enabled (std_srvs/SetBool)");
  RCLCPP_INFO(
    get_logger(), "Disable mode: %s (yaw=%.1f\xc2\xb0, pitch=%.1f\xc2\xb0)",
    default_mode.c_str(), default_yaw_ * 180.0 / M_PI, default_pitch_ * 180.0 / M_PI);
  return CallbackReturn::SUCCESS;
}

OvertAttentionNode::CallbackReturn
OvertAttentionNode::on_activate(const rclcpp_lifecycle::State & state)
{
  // Base activates the lifecycle publishers (pub_head_, pub_target_).
  LifecycleNode::on_activate(state);
  return CallbackReturn::SUCCESS;
}

OvertAttentionNode::CallbackReturn
OvertAttentionNode::on_deactivate(const rclcpp_lifecycle::State & state)
{
  stopBase();   // while the publisher still works
  LifecycleNode::on_deactivate(state);
  return CallbackReturn::SUCCESS;
}

OvertAttentionNode::CallbackReturn
OvertAttentionNode::on_cleanup(const rclcpp_lifecycle::State &)
{
  sub_faces_.reset();
  sub_persons_.reset();
  sub_saliency_.reset();
  sub_caminfo_.reset();
  sub_joint_states_.reset();
  sub_head_busy_.reset();
  base_turn_timer_.reset();
  if (seek_goal_) {
    finishSeek(false, "overt_attention shutting down");
  }
  seek_server_.reset();
  sub_odom_.reset();
  sub_cmd_vel_.reset();
  sub_actions_.clear();
  srv_base_turn_.reset();
  pub_base_.reset();
  pub_head_.reset();
  pub_target_.reset();
  srv_enable_.reset();
  return CallbackReturn::SUCCESS;
}

void OvertAttentionNode::handleSetEnabled(
  const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
  std::shared_ptr<std_srvs::srv::SetBool::Response> response)
{
  bool old_state = attention_enabled_;
  attention_enabled_ = request->data;

  if (old_state != attention_enabled_) {
    if (attention_enabled_) {
      RCLCPP_INFO(get_logger(), "Attention system ENABLED");
      response->success = true;
      response->message = "Attention system enabled";
    } else {
      stopBase();
      // Clear all tracking state
      current_face_id_.reset();
      current_face_location_.reset();
      current_saliency_target_.reset();
      visited_locations_.clear();

      if (move_to_default_on_disable_) {
        moveHeadToDefault();
        RCLCPP_INFO(
          get_logger(),
          "Attention system DISABLED - moving to default position "
          "(yaw=%.1f\xc2\xb0, pitch=%.1f\xc2\xb0)",
          default_yaw_ * 180.0 / M_PI, default_pitch_ * 180.0 / M_PI);
        response->success = true;
        response->message =
          "Attention system disabled - moving to default position (yaw=" +
          std::to_string(default_yaw_ * 180.0 / M_PI) + "\xc2\xb0, pitch=" +
          std::to_string(default_pitch_ * 180.0 / M_PI) + "\xc2\xb0)";
      } else {
        double current_yaw = head_yaw_.value_or(0.0);
        double current_pitch = head_pitch_.value_or(0.0);
        RCLCPP_INFO(
          get_logger(),
          "Attention system DISABLED - holding current position "
          "(yaw=%.1f\xc2\xb0, pitch=%.1f\xc2\xb0)",
          current_yaw * 180.0 / M_PI, current_pitch * 180.0 / M_PI);
        response->success = true;
        response->message =
          "Attention system disabled - holding position at yaw=" +
          std::to_string(current_yaw * 180.0 / M_PI) + "\xc2\xb0, pitch=" +
          std::to_string(current_pitch * 180.0 / M_PI) + "\xc2\xb0";
      }
    }
  } else {
    std::string status = attention_enabled_ ? "enabled" : "disabled";
    response->success = true;
    response->message = "Attention system already " + status;
  }
}

void OvertAttentionNode::onCamInfo(const sensor_msgs::msg::CameraInfo::SharedPtr msg)
{
  if (!fx_.has_value()) {
    fx_ = msg->k[0];
    fy_ = msg->k[4];
    cx_ = msg->k[2];
    cy_ = msg->k[5];
    RCLCPP_INFO(get_logger(), "Camera: fx=%.1f, fy=%.1f", *fx_, *fy_);
  }
}

void OvertAttentionNode::onJointStates(const sensor_msgs::msg::JointState::SharedPtr msg)
{
  auto yaw_it = std::find(msg->name.begin(), msg->name.end(), "HeadYaw");
  auto pitch_it = std::find(msg->name.begin(), msg->name.end(), "HeadPitch");

  if (yaw_it != msg->name.end() && pitch_it != msg->name.end()) {
    size_t yaw_idx = std::distance(msg->name.begin(), yaw_it);
    size_t pitch_idx = std::distance(msg->name.begin(), pitch_it);
    if (yaw_idx < msg->position.size() && pitch_idx < msg->position.size()) {
      head_yaw_ = msg->position[yaw_idx];
      head_pitch_ = msg->position[pitch_idx];
    }
  }
}

void OvertAttentionNode::moveHeadToDefault()
{
  naoqi_bridge_msgs::msg::JointAnglesWithSpeed msg;
  msg.header.stamp = get_clock()->now();
  msg.joint_names = {"HeadYaw", "HeadPitch"};
  msg.joint_angles = {static_cast<float>(default_yaw_), static_cast<float>(default_pitch_)};
  msg.speed = static_cast<float>(default_move_speed_);
  msg.relative = 0;
  pub_head_->publish(msg);

  // Also publish to target topic for visualization (camera-relative, default is centered)
  geometry_msgs::msg::Vector3 target_msg;
  target_msg.x = 0.0;
  target_msg.y = 0.0;
  target_msg.z = 0.0;
  pub_target_->publish(target_msg);
}

double OvertAttentionNode::calculateFacePriority(
  const geometry_msgs::msg::Point & centroid,
  bool mutual_gaze, bool is_current_face)
{
  double score = 1.0;

  // Factor 1: Engagement bonus
  if (mutual_gaze) {
    score *= engaged_bonus_;
  }

  // Factor 2: Distance from center
  double dist_from_center = std::sqrt(
    std::pow(centroid.x - *cx_, 2) + std::pow(
      centroid.y - *cy_,
      2));
  double max_dist = std::sqrt(std::pow(*cx_, 2) + std::pow(*cy_, 2));
  double center_score = 1.0 - (dist_from_center / max_dist);
  score *= (0.5 + 0.5 * center_score);

  // Factor 3: Depth bonus
  if (prefer_closer_ && centroid.z > 0) {
    if (centroid.z <= max_face_distance_) {
      double depth_bonus = 1.5 - (centroid.z / max_face_distance_);
      score *= std::max(0.5, depth_bonus);
    } else {
      score *= 0.3;
    }
  }

  // Factor 4: Continuity bonus
  if (is_current_face) {
    double time_since_switch = get_clock()->now().seconds() - last_face_switch_time_;
    if (time_since_switch < face_switch_cooldown_) {
      score *= 1.5;
    } else {
      score *= 1.1;
    }
  }

  return score;
}

void OvertAttentionNode::onFaces(const dec_interfaces::msg::FaceDetection::SharedPtr msg)
{
  if (!attention_enabled_) {
    return;
  }

  if (!fx_.has_value() || !head_yaw_.has_value() || !head_pitch_.has_value()) {
    return;
  }

  if (msg->centroids.empty()) {
    if (current_face_id_.has_value()) {
      if (verbose_mode_) {
        RCLCPP_INFO(get_logger(), "Lost face: %s", current_face_id_->c_str());
      }
      current_face_id_.reset();
      current_face_location_.reset();
    }
    return;
  }

  double current_time = get_clock()->now().seconds();

  // Build candidate list with priorities
  std::vector<FaceCandidate> candidates;
  for (size_t i = 0; i < msg->centroids.size(); ++i) {
    const double width_px = i < msg->width.size() ? msg->width[i] : 0.0;
    if (!withinAttentionDistance(msg->centroids[i].z, width_px, face_width_m_)) {
      continue;  // too far away to be the robot's visitor
    }
    FaceCandidate cand;
    cand.face_id =
      (i < msg->face_label_id.size()) ? msg->face_label_id[i] : ("unknown_" + std::to_string(i));
    cand.mutual_gaze = (i < msg->mutual_gaze.size()) ? msg->mutual_gaze[i] : false;
    cand.centroid = msg->centroids[i];
    cand.is_current = current_face_id_.has_value() && (cand.face_id == *current_face_id_);
    cand.priority = calculateFacePriority(cand.centroid, cand.mutual_gaze, cand.is_current);

    auto [cam_yaw, cam_pitch] = pixelToAngles(
      cand.centroid.x, cand.centroid.y, *fx_, *fy_, *cx_,
      *cy_);
    cand.world_yaw = cam_yaw + *head_yaw_;
    cand.world_pitch = cam_pitch + *head_pitch_;

    candidates.push_back(cand);
  }

  if (candidates.empty()) {
    // Only faces beyond max_attention_distance: as if none were seen.
    if (current_face_id_.has_value()) {
      if (verbose_mode_) {
        RCLCPP_INFO(get_logger(), "Face out of range: %s", current_face_id_->c_str());
      }
      current_face_id_.reset();
      current_face_location_.reset();
    }
    return;
  }

  // Select best face
  const FaceCandidate * best_face = &candidates[0];
  for (const auto & c : candidates) {
    if (c.priority > best_face->priority) {
      best_face = &c;
    }
  }

  // Check if we should switch faces
  bool should_switch = false;
  std::string switch_reason;

  if (!current_face_id_.has_value()) {
    should_switch = true;
    switch_reason = "initial";
  } else if (best_face->is_current) {
    should_switch = true;
    switch_reason = "refresh";
  } else {
    double time_since_switch = current_time - last_face_switch_time_;
    const FaceCandidate * current_face = nullptr;
    for (const auto & c : candidates) {
      if (c.is_current) {
        current_face = &c;
        break;
      }
    }

    if (current_face == nullptr) {
      should_switch = true;
      switch_reason = "lost_current";
    } else if (time_since_switch < face_switch_cooldown_) {
      if (best_face->priority > current_face->priority * 1.5) {
        should_switch = true;
        switch_reason = "much_better";
      }
    } else {
      if (best_face->priority > current_face->priority * 1.1) {
        should_switch = true;
        switch_reason = "better";
      }
    }
  }

  if (!should_switch) {
    last_face_time_ = current_time;
    return;
  }

  // Update state
  bool is_new_face = !current_face_id_.has_value() || (best_face->face_id != *current_face_id_);

  if (is_new_face) {
    last_face_switch_time_ = current_time;
    // Reset smoothed target so we jump immediately to the new face
    target_yaw_.reset();
    target_pitch_.reset();
    if (verbose_mode_) {
      RCLCPP_INFO(
        get_logger(), "Switching to face: %s (engaged=%s, depth=%.2fm, priority=%.2f, reason=%s)",
        best_face->face_id.c_str(), best_face->mutual_gaze ? "True" : "False",
        best_face->centroid.z, best_face->priority, switch_reason.c_str());
    }
  }

  current_face_id_ = best_face->face_id;
  current_face_location_ = std::make_pair(best_face->world_yaw, best_face->world_pitch);
  last_face_time_ = current_time;

  base_turn_.sawFace(best_face->world_yaw, current_time);
  if (seek_goal_ && !seek_turning_ && current_time - other_driver_time_ > 2.0) {
    seekFound(best_face->world_yaw, current_time);
  }

  // Clamp and publish
  double yaw = clamp(best_face->world_yaw, -faceYawLimit(), faceYawLimit());
  double pitch = clamp(best_face->world_pitch, face_pitch_dn_, face_pitch_up_);

  std::string source = "face[" + best_face->face_id + "]";
  if (best_face->mutual_gaze) {
    source += "_engaged";
  }
  if (!switch_reason.empty()) {
    source += "(" + switch_reason + ")";
  }

  publishHead(yaw, pitch, best_face->priority, source);
}

double OvertAttentionNode::calculateIorSuppression(double age_seconds)
{
  double decay = std::log(2.0) / ior_half_life_;
  return ior_max_suppression_ * std::exp(-decay * age_seconds);
}

double OvertAttentionNode::applyIorFilter(double world_yaw, double world_pitch, double score)
{
  if (!enable_ior_ || visited_locations_.empty()) {
    return score;
  }

  double current_time = get_clock()->now().seconds();
  double max_suppression = 0.0;

  for (const auto & loc : visited_locations_) {
    double age = current_time - loc.timestamp;
    double dist =
      std::sqrt(std::pow(world_yaw - loc.yaw, 2) + std::pow(world_pitch - loc.pitch, 2));

    if (dist < ior_radius_) {
      double time_supp = calculateIorSuppression(age);
      double space_decay = 1.0 - (dist / ior_radius_);
      max_suppression = std::max(max_suppression, time_supp * space_decay);
    }
  }

  return score * (1.0 - max_suppression);
}

void OvertAttentionNode::cleanupWeakIor()
{
  if (!enable_ior_) {
    return;
  }

  double current_time = get_clock()->now().seconds();
  std::vector<VisitedLocation> kept;
  for (const auto & loc : visited_locations_) {
    if (calculateIorSuppression(current_time - loc.timestamp) >= ior_cleanup_threshold_) {
      kept.push_back(loc);
    }
    if (static_cast<int>(kept.size()) >= ior_max_locations_) {
      break;
    }
  }
  visited_locations_ = std::move(kept);
}

double OvertAttentionNode::estimateDistance(
  double depth, double width_px, double real_width_m) const
{
  if (depth > 0.0) {
    return depth;
  }
  if (width_px > 0.0 && fx_.has_value()) {
    return *fx_ * real_width_m / width_px;
  }
  return 0.0;
}

bool OvertAttentionNode::withinAttentionDistance(
  double depth, double width_px, double real_width_m) const
{
  if (max_attention_distance_ <= 0.0) {
    return true;
  }
  const double distance = estimateDistance(depth, width_px, real_width_m);
  return distance <= 0.0 || distance <= max_attention_distance_;  // unknown: keep
}

// A person is in view but no face is detected: often the visitor is close and,
// Pepper being short, their face is above the frame or too steep for the face
// detector. Aim where their head should be (near the top of the person box),
// or, when the box reaches the top edge, tilt up step by step, until a face is
// detected and onFaces takes over. Faces always win; saliency waits until no
// person has been seen for person_timeout.
void OvertAttentionNode::onPersons(const dec_interfaces::msg::PersonDetection::SharedPtr msg)
{
  if (!attention_enabled_ || !fx_.has_value() || !head_yaw_.has_value() ||
    !head_pitch_.has_value())
  {
    return;
  }
  const double now = get_clock()->now().seconds();

  // The largest box: the nearest person.
  int best = -1;
  double best_area = 0.0;
  for (size_t i = 0; i < msg->centroids.size(); ++i) {
    if (i >= msg->width.size() || i >= msg->height.size()) {
      break;
    }
    if (!withinAttentionDistance(msg->centroids[i].z, msg->width[i], person_width_m_)) {
      continue;
    }
    const double area = static_cast<double>(msg->width[i]) * msg->height[i];
    if (area > best_area) {
      best_area = area;
      best = static_cast<int>(i);
    }
  }
  if (best < 0) {
    return;
  }

  const auto & centroid = msg->centroids[best];
  const bool face_tracked = now - last_face_time_ < face_timeout_;
  base_turn_.sawPerson(
    pixelToAngles(centroid.x, *cy_, *fx_, *fy_, *cx_, *cy_).first + *head_yaw_, now,
    !face_tracked);
  if (face_tracked) {
    return;  // the face aims the head
  }

  const double box_h = msg->height[best];
  const double top = centroid.y - box_h / 2.0;

  double yaw;
  double pitch;
  std::string source;
  if (top <= person_top_margin_px_) {
    // The head is cut off above the frame: keep tilting up.
    yaw = pixelToAngles(centroid.x, *cy_, *fx_, *fy_, *cx_, *cy_).first + *head_yaw_;
    pitch = *head_pitch_ - person_lookup_step_;
    source = "person_lookup";
  } else {
    auto [cam_yaw, cam_pitch] = pixelToAngles(
      centroid.x, top + person_head_fraction_ * box_h, *fx_, *fy_, *cx_, *cy_);
    yaw = cam_yaw + *head_yaw_;
    pitch = cam_pitch + *head_pitch_;
    source = "person_head";
  }

  if (current_saliency_target_.has_value() || current_face_id_.has_value()) {
    current_saliency_target_.reset();   // saliency starts afresh afterwards
    target_yaw_.reset();                // and the EMA does not drag toward it
    target_pitch_.reset();
  }
  last_person_time_ = now;

  if (verbose_mode_ && source == "person_lookup") {
    RCLCPP_INFO(get_logger(), "Person without a face, head above the frame: looking up");
  }
  publishHead(
    clamp(yaw, -faceYawLimit(), faceYawLimit()), clamp(pitch, face_pitch_dn_, face_pitch_up_),
    0.0, source);
}

void OvertAttentionNode::onSaliency(const std_msgs::msg::Float32MultiArray::SharedPtr msg)
{
  if (seek_goal_) {
    return;   // a seek moves the head: to its steps, then with the body turn
  }
  if (!attention_enabled_) {
    return;
  }

  if (!fx_.has_value() || !head_yaw_.has_value()) {
    return;
  }

  if (base_turn_.turning()) {
    return;  // the body is turning to a visitor
  }
  if (get_clock()->now().seconds() - last_face_time_ < face_timeout_) {
    return;
  }
  // A person in view without a face: onPersons is looking for their face.
  if (get_clock()->now().seconds() - last_person_time_ < person_timeout_) {
    return;
  }

  if (current_face_id_.has_value()) {
    if (verbose_mode_) {
      RCLCPP_INFO(
        get_logger(), "No recent faces, switching to saliency (was tracking: %s)",
        current_face_id_->c_str());
    }
    current_face_id_.reset();
    current_face_location_.reset();

    // Reset smoothed target so the face position doesn't bias saliency EMA
    target_yaw_.reset();
    target_pitch_.reset();
  }

  // Peaks are judged in world angles from the current head pose, so with the
  // head outside the saliency limits almost every peak lands outside them too
  // and is rejected, and the head never moves again. It gets there not only
  // from face tracking but also when a restart finds it where face tracking
  // left it, or another node moved it. Bring it back in before choosing a
  // target, at most once per kReenterInterval so the move can finish.
  constexpr double kReenterTolerance = 0.03;  // rad, joint tracking error
  constexpr double kReenterInterval = 2.0;    // s
  const double head_yaw_val = *head_yaw_;
  const double head_pitch_val = head_pitch_.value_or(0.0);
  const double clamped_yaw = clamp(head_yaw_val, -saliency_yaw_lim_, saliency_yaw_lim_);
  const double clamped_pitch = clamp(head_pitch_val, saliency_pitch_dn_, saliency_pitch_up_);
  if (std::abs(clamped_yaw - head_yaw_val) > kReenterTolerance ||
    std::abs(clamped_pitch - head_pitch_val) > kReenterTolerance)
  {
    const double now = get_clock()->now().seconds();
    if (now - last_reenter_time_ >= kReenterInterval) {
      last_reenter_time_ = now;
      if (verbose_mode_) {
        RCLCPP_INFO(
          get_logger(),
          "Head outside saliency limits (yaw=%.1f\xc2\xb0, pitch=%.1f\xc2\xb0) "
          "\xe2\x86\x92 returning to (yaw=%.1f\xc2\xb0, pitch=%.1f\xc2\xb0)",
          head_yaw_val * 180.0 / M_PI, head_pitch_val * 180.0 / M_PI,
          clamped_yaw * 180.0 / M_PI, clamped_pitch * 180.0 / M_PI);
      }
      publishHead(clamped_yaw, clamped_pitch, 0.0, "saliency_reenter", true);
    }
    return;
  }

  if (msg->data.size() < 3) {
    return;
  }

  cleanupWeakIor();

  // Convert all candidates to world angles with IOR
  std::vector<std::tuple<double, double, double>> candidates;
  for (size_t i = 0; i + 2 < msg->data.size(); i += 3) {
    double u = msg->data[i];
    double v = msg->data[i + 1];
    double score = msg->data[i + 2];

    if (score < saliency_min_) {
      continue;
    }

    auto [cam_yaw, cam_pitch] = pixelToAngles(u, v, *fx_, *fy_, *cx_, *cy_);
    double world_yaw = cam_yaw + *head_yaw_;
    double world_pitch = cam_pitch + *head_pitch_;

    // Skip candidates outside saliency joint limits so the head never
    // gets commanded to (and stuck at) a boundary
    if (world_yaw < -saliency_yaw_lim_ || world_yaw > saliency_yaw_lim_ ||
      world_pitch < saliency_pitch_dn_ || world_pitch > saliency_pitch_up_)
    {
      continue;
    }

    score = applyIorFilter(world_yaw, world_pitch, score);

    if (score >= saliency_min_) {
      candidates.emplace_back(world_yaw, world_pitch, score);
    }
  }

  if (candidates.empty()) {
    // Every peak is outside the limits (or inhibited): the strongest spots
    // lie beyond the edge the head is turned toward, so it would never move
    // again. After saliency_recenter_timeout without a target, go back to the
    // default pose, where the peaks fall inside the limits again.
    const double now = get_clock()->now().seconds();
    const double home_yaw = clamp(default_yaw_, -saliency_yaw_lim_, saliency_yaw_lim_);
    const double home_pitch = clamp(default_pitch_, saliency_pitch_dn_, saliency_pitch_up_);
    const bool away_from_home = std::abs(head_yaw_val - home_yaw) > kReenterTolerance ||
      std::abs(head_pitch_val - home_pitch) > kReenterTolerance;
    if (away_from_home && now - last_saliency_cmd_time_ >= saliency_recenter_timeout_ &&
      now - last_reenter_time_ >= kReenterInterval)
    {
      last_reenter_time_ = now;
      last_saliency_cmd_time_ = now;
      current_saliency_target_.reset();
      if (verbose_mode_) {
        RCLCPP_INFO(
          get_logger(),
          "No saliency target within the limits for %.1f s \xe2\x86\x92 recentering "
          "(yaw=%.1f\xc2\xb0, pitch=%.1f\xc2\xb0)",
          saliency_recenter_timeout_, home_yaw * 180.0 / M_PI, home_pitch * 180.0 / M_PI);
      }
      publishHead(home_yaw, home_pitch, 0.0, "saliency_recenter", true);
    }
    return;
  }

  auto best = *std::max_element(
    candidates.begin(), candidates.end(),
    [](const auto & a, const auto & b) {return std::get<2>(a) < std::get<2>(b);});
  double best_yaw = std::get<0>(best);
  double best_pitch = std::get<1>(best);
  double best_score = std::get<2>(best);

  // Check if same target as current
  bool is_same = false;
  if (current_saliency_target_.has_value()) {
    double curr_yaw = current_saliency_target_->first;
    double curr_pitch = current_saliency_target_->second;
    double dist =
      std::sqrt(std::pow(best_yaw - curr_yaw, 2) + std::pow(best_pitch - curr_pitch, 2));
    is_same = dist < same_target_threshold_;
  }

  // Cooldown logic
  double time_on_target = get_clock()->now().seconds() - last_saliency_cmd_time_;

  bool should_switch = false;
  std::string reason;

  if (!current_saliency_target_.has_value()) {
    should_switch = true;
    reason = "initial";
  } else if (is_same) {
    should_switch = true;
    reason = "refresh";
  } else if (time_on_target < min_cooldown_) {
    should_switch = best_score > current_saliency_score_ * switch_ratio_;
    if (should_switch) {reason = "early";}
  } else if (time_on_target > max_dwell_) {
    should_switch = !is_same;
    if (should_switch) {reason = "max_dwell";}
  } else {
    should_switch = best_score > current_saliency_score_ * 1.15;
    if (should_switch) {reason = "better";}
  }

  if (!should_switch) {
    return;
  }

  // Update state
  current_saliency_target_ = std::make_pair(best_yaw, best_pitch);
  current_saliency_score_ = best_score;
  last_saliency_cmd_time_ = get_clock()->now().seconds();

  if (enable_ior_) {
    VisitedLocation loc;
    loc.yaw = best_yaw;
    loc.pitch = best_pitch;
    loc.timestamp = get_clock()->now().seconds();
    visited_locations_.push_back(loc);
  }

  // Clamp and publish
  double yaw = clamp(best_yaw, -saliency_yaw_lim_, saliency_yaw_lim_);
  double pitch = clamp(best_pitch, saliency_pitch_dn_, saliency_pitch_up_);
  publishHead(yaw, pitch, best_score, "saliency(" + reason + ")");
}

void OvertAttentionNode::publishHead(
  double yaw, double pitch, double score,
  const std::string & source, bool force)
{
  if (head_held_) {
    // gesture_execution is moving the head (a nod around the gaze, a
    // pointing gesture ...). Tracking keeps its state and aims again once it
    // is done; meanwhile the camera moves with the head, so what is seen
    // does not update the target either.
    return;
  }
  if (base_turn_.turning()) {
    // baseTurnTick keeps the head's yaw on the visitor; only the pitch is
    // taken from what is seen.
    target_pitch_ = target_pitch_.has_value() ?
      target_smoothing_alpha_ * pitch + (1.0 - target_smoothing_alpha_) * (*target_pitch_) : pitch;
    return;
  }
  if (force) {
    // Immediate move: reset smoothed target to destination and skip dead-zone
    target_yaw_ = yaw;
    target_pitch_ = pitch;
  } else {
    // Apply exponential moving average smoothing to reduce noise
    if (!target_yaw_.has_value()) {
      target_yaw_ = yaw;
      target_pitch_ = pitch;
    } else {
      double alpha = target_smoothing_alpha_;
      target_yaw_ = alpha * yaw + (1.0 - alpha) * (*target_yaw_);
      target_pitch_ = alpha * pitch + (1.0 - alpha) * (*target_pitch_);
    }

    yaw = *target_yaw_;
    pitch = *target_pitch_;

    // Dead-zone: skip command if head is already close enough to the smoothed target
    if (head_yaw_.has_value() && head_pitch_.has_value()) {
      if (std::abs(yaw - *head_yaw_) < min_angular_change_ &&
        std::abs(pitch - *head_pitch_) < min_angular_change_)
      {
        return;
      }
    }
  }

  publishHeadCommand(yaw, pitch);

  // Publish target for visualization
  double cam_relative_yaw, cam_relative_pitch;
  if (head_yaw_.has_value() && head_pitch_.has_value()) {
    cam_relative_yaw = yaw - *head_yaw_;
    cam_relative_pitch = pitch - *head_pitch_;
  } else {
    cam_relative_yaw = yaw;
    cam_relative_pitch = pitch;
  }

  geometry_msgs::msg::Vector3 target_msg;
  target_msg.x = cam_relative_yaw;
  target_msg.y = cam_relative_pitch;
  target_msg.z = score;
  pub_target_->publish(target_msg);

  if (verbose_mode_) {
    RCLCPP_INFO(
      get_logger(), "[%s] \xe2\x86\x92 yaw=%.1f\xc2\xb0, pitch=%.1f\xc2\xb0, score=%.2f",
      source.c_str(), yaw * 180.0 / M_PI, pitch * 180.0 / M_PI, score);
  }
}

void OvertAttentionNode::publishHeadCommand(double yaw, double pitch)
{
  naoqi_bridge_msgs::msg::JointAnglesWithSpeed msg;
  msg.header.stamp = get_clock()->now();
  msg.joint_names = {"HeadYaw", "HeadPitch"};
  msg.joint_angles = {static_cast<float>(yaw), static_cast<float>(pitch)};
  msg.speed = 0.1f;
  msg.relative = 0;
  pub_head_->publish(msg);
}

//=============================================================================
// Turning the body towards a visitor far to the side (base_turn.h)
//=============================================================================

double OvertAttentionNode::faceYawLimit() const
{
  // The body does the rest; without it the head has to reach the visitor.
  return base_turn_enabled_ ? std::min(base_turn_head_limit_, face_yaw_lim_) : face_yaw_lim_;
}

void OvertAttentionNode::configureBaseTurn()
{
  constexpr double kDeg = M_PI / 180.0;
  overt_attention::BaseTurnConfig config;
  config.start = get_parameter("base_turn_start_deg").as_double() * kDeg;
  config.dwell = get_parameter("base_turn_dwell").as_double();
  config.stop = get_parameter("base_turn_stop_deg").as_double() * kDeg;
  config.max_speed = get_parameter("base_turn_max_speed").as_double();
  config.lost_timeout = get_parameter("base_turn_lost_timeout").as_double();
  base_turn_ = overt_attention::BaseTurn();
  base_turn_.configure(config);
  base_turn_enabled_ = get_parameter("base_turn_enabled").as_bool();
  base_turn_head_limit_ = get_parameter("base_turn_head_limit_deg").as_double() * kDeg;

  const std::string topic = get_parameter("base_turn_cmd_vel_topic").as_string();
  pub_base_ = create_publisher<geometry_msgs::msg::Twist>(topic, 10);

  sub_odom_ = create_subscription<nav_msgs::msg::Odometry>(
    get_parameter("base_turn_odom_topic").as_string(), rclcpp::SensorDataQoS(),
    [this](const nav_msgs::msg::Odometry::SharedPtr msg) {
      const auto & q = msg->pose.pose.orientation;
      base_turn_.odometry(
        std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)),
        get_clock()->now().seconds());
    });

  // Somebody else driving (Nav2, a joystick): any translation, and any
  // rotation while we are not turning. The velocity Pepper gets is watched,
  // where our own also shows, hence not our rotation.
  sub_cmd_vel_ = create_subscription<geometry_msgs::msg::Twist>(
    "/cmd_vel", 10, [this](const geometry_msgs::msg::Twist::SharedPtr msg) {
      const bool translation = std::abs(msg->linear.x) + std::abs(msg->linear.y) > 1e-3;
      const bool ours = base_turn_.turning() || stop_commands_ > 0;
      if (translation || (std::abs(msg->angular.z) > 1e-3 && !ours)) {
        other_driver_time_ = get_clock()->now().seconds();
      }
    });

  sub_actions_.clear();
  cancel_actions_.clear();
  wait_actions_.clear();
  auto watch = [this](const std::string & parameter, auto * actions) {
      // A copy: as_string_array() refers into the temporary Parameter.
      const std::vector<std::string> names = get_parameter(parameter).as_string_array();
      for (const auto & action : names) {
        (*actions)[action] = false;
        sub_actions_.push_back(
          create_subscription<action_msgs::msg::GoalStatusArray>(
            action + "/_action/status", rclcpp::QoS(1).transient_local(),
            [actions, action](const action_msgs::msg::GoalStatusArray::SharedPtr msg) {
              using Status = action_msgs::msg::GoalStatus;
              (*actions)[action] = std::any_of(
                msg->status_list.begin(), msg->status_list.end(), [](const Status & s) {
                  return s.status == Status::STATUS_ACCEPTED ||
                  s.status == Status::STATUS_EXECUTING ||
                  s.status == Status::STATUS_CANCELING;
                });
            }));
      }
    };
  watch("base_turn_cancel_actions", &cancel_actions_);
  watch("base_turn_wait_actions", &wait_actions_);

  srv_base_turn_ = create_service<std_srvs::srv::SetBool>(
    "/overt_attention/set_base_turn_enabled",
    [this](
      const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
      std::shared_ptr<std_srvs::srv::SetBool::Response> response) {
      base_turn_enabled_ = request->data;
      if (!base_turn_enabled_) {
        stopBase();
      }
      response->success = true;
      response->message = std::string("turning the body ") + (base_turn_enabled_ ? "on" : "off");
      RCLCPP_INFO(get_logger(), "%s", response->message.c_str());
    });

  base_turn_timer_ = create_wall_timer(
    std::chrono::milliseconds(50), std::bind(&OvertAttentionNode::baseTurnTick, this));

  configureSeek();

  RCLCPP_INFO(
    get_logger(), "Turning the body: %s, velocity on %s", base_turn_enabled_ ? "on" : "off",
    pub_base_->get_topic_name());
}

void OvertAttentionNode::stopBase()
{
  if (!base_turn_.turning()) {
    return;
  }
  base_turn_.abort(get_clock()->now().seconds());
  if (pub_base_ && pub_base_->is_activated()) {
    pub_base_->publish(geometry_msgs::msg::Twist());
  }
  stop_commands_ = 5;
}

void OvertAttentionNode::baseTurnTick()
{
  if (!pub_base_->is_activated()) {
    return;
  }
  auto active = [](const std::unordered_map<std::string, bool> & actions) {
      return std::any_of(actions.begin(), actions.end(), [](const auto & a) {return a.second;});
    };
  const double now = get_clock()->now().seconds();
  const bool allowed = (base_turn_enabled_ || seek_turning_) && attention_enabled_ &&
    !active(cancel_actions_) && now - other_driver_time_ > 2.0;
  const bool paused = head_held_ || active(wait_actions_);

  seekTick(now);
  const bool was_turning = base_turn_.turning();
  const double speed = base_turn_.step(now, allowed, paused);
  const double gaze = base_turn_.gaze();

  if (base_turn_.turning()) {
    if (!was_turning) {
      RCLCPP_INFO(
        get_logger(), "Turning the body %.0f\xc2\xb0 to face the visitor", gaze * 180.0 / M_PI);
    }
    geometry_msgs::msg::Twist twist;
    twist.angular.z = speed;
    pub_base_->publish(twist);

    // The head turns back as the body turns, so the gaze stays put.
    const double yaw = clamp(gaze, -faceYawLimit(), faceYawLimit());
    const double pitch = target_pitch_.value_or(head_pitch_.value_or(default_pitch_));
    target_yaw_ = yaw;
    if (!head_held_ && (std::abs(yaw - head_yaw_.value_or(0.0)) > min_angular_change_ ||
      std::abs(pitch - head_pitch_.value_or(0.0)) > min_angular_change_))
    {
      publishHeadCommand(yaw, pitch);
    }
    return;
  }

  if (was_turning) {
    RCLCPP_INFO(
      get_logger(), "Body turn ended%s, visitor at %.0f\xc2\xb0",
      allowed ? "" : " (the base is needed or turning is off)", gaze * 180.0 / M_PI);
    // Places remembered relative to the body mean nothing any more.
    visited_locations_.clear();
    current_saliency_target_.reset();
    stop_commands_ = 5;
  }
  if (stop_commands_ > 0) {
    // Not over somebody else's command: they have the base now.
    if (now - other_driver_time_ > 0.5) {
      pub_base_->publish(geometry_msgs::msg::Twist());
    }
    --stop_commands_;
  }
}

//=============================================================================
// Looking for visitors around where Pepper faces (SeekVisitors)
//=============================================================================

void OvertAttentionNode::configureSeek()
{
  constexpr double kDeg = M_PI / 180.0;
  seek_window_ = get_parameter("seek_window_deg").as_double() * kDeg;
  seek_dwell_ = get_parameter("seek_step_dwell_s").as_double();
  seek_timeout_ = get_parameter("seek_timeout_s").as_double();

  using GoalHandle = rclcpp_action::ServerGoalHandle<SeekVisitors>;
  seek_server_ = rclcpp_action::create_server<SeekVisitors>(
    this, "/overt_attention/seek_visitors",
    [this](const rclcpp_action::GoalUUID &, std::shared_ptr<const SeekVisitors::Goal>) {
      return attention_enabled_ ? rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE :
      rclcpp_action::GoalResponse::REJECT;
    },
    [](const std::shared_ptr<GoalHandle>) {return rclcpp_action::CancelResponse::ACCEPT;},
    [this](const std::shared_ptr<GoalHandle> goal_handle) {
      if (seek_goal_) {
        finishSeek(false, "a new seek replaced it");
      }
      constexpr double kDegree = M_PI / 180.0;
      const auto & goal = *goal_handle->get_goal();
      const double window = std::min(
        goal.window_deg > 0.0f ? goal.window_deg * kDegree : seek_window_, face_yaw_lim_);
      const double now = get_clock()->now().seconds();
      seek_goal_ = goal_handle;
      seek_turning_ = false;
      // Straight ahead first, then each side: halfway and the whole window
      seek_steps_ = {0.0, window / 2.0, window, -window / 2.0, -window};
      seek_step_ = 0;
      seek_step_since_ = now;
      seek_reached_.reset();
      seek_deadline_ = now + (goal.timeout_s > 0.0f ? goal.timeout_s : seek_timeout_);
      seek_start_yaw_ = base_turn_.yaw().value_or(0.0);
      current_face_id_.reset();   // a face seen before the seek is looked for again
      RCLCPP_INFO(
        get_logger(), "Looking for visitors within %.0f\xc2\xb0 to each side",
        window / kDegree);
    });
}

void OvertAttentionNode::finishSeek(bool found, const std::string & message)
{
  if (!seek_goal_) {
    return;
  }
  auto result = std::make_shared<SeekVisitors::Result>();
  result->found = found;
  const auto yaw = base_turn_.yaw();
  result->turned_deg = static_cast<float>(
    yaw ? overt_attention::BaseTurn::wrap(*yaw - seek_start_yaw_) * 180.0 / M_PI : 0.0);
  result->message = message;
  if (seek_goal_->is_canceling()) {
    seek_goal_->canceled(result);
  } else if (seek_goal_->is_executing()) {
    seek_goal_->succeed(result);
  }
  RCLCPP_INFO(
    get_logger(), "Looking for visitors: %s (body turned %.0f\xc2\xb0)", message.c_str(),
    result->turned_deg);
  seek_goal_.reset();
  seek_turning_ = false;
}

void OvertAttentionNode::seekFound(double bearing, double now)
{
  if (base_turn_.turnTo(bearing, now)) {
    seek_turning_ = true;
    RCLCPP_INFO(
      get_logger(), "Visitor found at %.0f\xc2\xb0: turning to face them", bearing * 180.0 / M_PI);
  } else {
    finishSeek(true, "visitor found, already facing them");
  }
}

void OvertAttentionNode::seekTick(double now)
{
  if (!seek_goal_) {
    return;
  }
  if (seek_goal_->is_canceling()) {
    if (seek_turning_) {
      stopBase();
    }
    finishSeek(false, "cancelled");
    return;
  }
  if (!attention_enabled_) {
    if (seek_turning_) {
      stopBase();
    }
    finishSeek(false, "attention switched off");
    return;
  }
  if (seek_turning_) {
    // The turn is base_turn_'s (baseTurnTick); done when it has stopped.
    if (!base_turn_.turning()) {
      finishSeek(true, "visitor found, facing them");
    }
    return;
  }
  if (now > seek_deadline_) {
    finishSeek(false, "nobody found");
    moveHeadToDefault();
    return;
  }
  if (now - other_driver_time_ <= 2.0) {
    // Nav2 has only just stopped driving: the base is not ours yet (no turn
    // would start), so wait before looking around.
    seek_step_since_ = now;
    return;
  }
  if (head_held_) {
    seek_step_since_ = now;   // a gesture moves the head: start this step again
    seek_reached_.reset();
    return;
  }
  // Sweep: send the head to the step, hold it there for face detection, next
  const double yaw = seek_steps_[seek_step_];
  const bool there = head_yaw_ && std::abs(*head_yaw_ - yaw) < 3.0 * M_PI / 180.0;
  if (!there && now - seek_step_since_ < 3.0) {
    if (!seek_reached_ && head_yaw_) {
      publishHeadCommand(yaw, default_pitch_);
    }
    return;
  }
  if (!seek_reached_) {
    seek_reached_ = now;
    auto feedback = std::make_shared<SeekVisitors::Feedback>();
    feedback->head_yaw_deg = static_cast<float>(yaw * 180.0 / M_PI);
    feedback->face_seen = false;
    seek_goal_->publish_feedback(feedback);
  }
  if (now - *seek_reached_ >= seek_dwell_) {
    seek_step_ = (seek_step_ + 1) % seek_steps_.size();
    seek_step_since_ = now;
    seek_reached_.reset();
    publishHeadCommand(seek_steps_[seek_step_], default_pitch_);
  }
}
