/* gesture_execution_implementation.cpp
 *
 * Implements GestureExecutionNode: loads gesture descriptors and topic
 * mappings from YAML, runs the /gesture_execution action server, and
 * computes/publishes the joint trajectories for deictic, iconic, bow, nod
 * and head_shake gestures. See gesture_execution_interface.h for the full
 * subscriber/publisher/action/parameter reference and the lifecycle
 * state-machine diagram.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Email: yohatad123@gmail.com
 * Date: July 5, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 * This software is provided 'as-is' for research and educational purposes
 * within the DEC project.
 */

#include "gesture_execution/gesture_execution_interface.h"

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <chrono>
#include <cmath>
#include <thread>

#include <ament_index_cpp/get_package_share_directory.hpp>

namespace
{
double nowSeconds()
{
  return std::chrono::duration<double>(
    std::chrono::system_clock::now().time_since_epoch()).count();
}

std::vector<std::string> armJointNames(const std::string & arm_name)
{
  if (arm_name == "RArm") {
    return {"RShoulderPitch", "RShoulderRoll", "RElbowYaw", "RElbowRoll", "RWristYaw"};
  }
  if (arm_name == "LArm") {
    return {"LShoulderPitch", "LShoulderRoll", "LElbowYaw", "LElbowRoll", "LWristYaw"};
  }
  if (arm_name == "RHand" || arm_name == "LHand") {
    return {arm_name};
  }
  if (arm_name == "Leg") {
    return {"HipPitch", "HipRoll", "KneePitch"};
  }
  return {};
}
}  // namespace

std::unordered_map<std::string, GestureDescriptor> loadGestureDescriptors(
  const std::string & yaml_path)
{
  std::unordered_map<std::string, GestureDescriptor> result;
  YAML::Node root;
  try {
    root = YAML::LoadFile(yaml_path);
  } catch (const std::exception &) {
    return result;
  }
  if (!root["gestures"]) {return result;}

  for (const auto & item : root["gestures"]) {
    std::string name = item.first.as<std::string>();
    YAML::Node data = item.second;

    GestureDescriptor desc;
    if (data["joints"]) {
      for (const auto & j : data["joints"]) {
        desc.arms.push_back(j.as<std::string>());
      }
    }

    YAML::Node joint_angles = data["joint_angles"];
    YAML::Node times = data["times"];
    for (const auto & arm_name : desc.arms) {
      if (!joint_angles || !joint_angles[arm_name]) {continue;}

      ArmWaypoints aw;
      aw.joint_names = armJointNames(arm_name);
      for (const auto & wp : joint_angles[arm_name]) {
        std::vector<double> row;
        for (const auto & v : wp) {
          row.push_back(v.as<double>());
        }
        aw.waypoints.push_back(row);
      }
      if (times && times[arm_name]) {
        for (const auto & t : times[arm_name]) {
          aw.times.push_back(t.as<double>());
        }
      }
      desc.per_arm[arm_name] = aw;
    }
    result[name] = desc;
  }
  return result;
}

RobotTopics loadRobotTopics(const std::string & yaml_path)
{
  RobotTopics topics;
  try {
    YAML::Node root = YAML::LoadFile(yaml_path);
    if (root["topics"]) {
      YAML::Node t = root["topics"];
      if (t["joint_states"]) {topics.joint_states = t["joint_states"].as<std::string>();}
      if (t["robot_pose"]) {topics.robot_pose = t["robot_pose"].as<std::string>();}
    }
  } catch (const std::exception &) {
    // Keep defaults, mirroring the Python ConfigManager's best-effort load.
  }
  return topics;
}

// ─────────────────────────────────────────────────────────────────────────────
// GestureExecutionNode — constructor
// ─────────────────────────────────────────────────────────────────────────────

GestureExecutionNode::GestureExecutionNode()
: rclcpp_lifecycle::LifecycleNode("gesture_action_server")
{
  // Declared here so the values are available to `ros2 param` and to
  // --params-file / launch overrides before the first configure transition.
  declare_parameter<bool>("verbose_mode", false);
  declare_parameter<double>("deictic_hold_s", 3.0);
}

// ─────────────────────────────────────────────────────────────────────────────
// on_configure — load YAML configs, init kinematics/state, create publishers
// and the action server
// ─────────────────────────────────────────────────────────────────────────────

GestureExecutionNode::CallbackReturn GestureExecutionNode::on_configure(
  const rclcpp_lifecycle::State &)
{
  std::string package_path;
  try {
    package_path = ament_index_cpp::get_package_share_directory("gesture_execution");
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "Configuration failed: %s", e.what());
    return CallbackReturn::FAILURE;
  }

  // Read the parameter fresh on every configure so a cleanup/configure cycle
  // picks up values changed via `ros2 param set` while unconfigured.
  verbose_mode_ = get_parameter("verbose_mode").as_bool();

  // Gesture and topic data always load from these fixed paths.

  gestures_ = loadGestureDescriptors(package_path + "/data/gesture.yaml");
  topics_ = loadRobotTopics(package_path + "/data/pepper_topics.yaml");
  home_positions_ = HomePositions();

  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    robot_pose_ = RobotPose();
    robot_pose_received_ = false;
    joint_states_.clear();
  }
  // The listener spins on its own thread. The launch file remaps /tf to
  // /tf_nav (the navigation edges only, as Nav2 reads them).
  tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_, this, true);
  executing_ = false;
  feedback_stop_ = false;
  lifecycle_active_ = false;

  initJointStates();

  // Managed publishers
  joint_traj_pub_ = create_publisher<naoqi_bridge_msgs::msg::JointAnglesTrajectory>(
    "/joint_angles_trajectory", 10);
  marker_pub_ = create_publisher<visualization_msgs::msg::Marker>(
    "/gesture_execution/visualization", 10);
  // Latched, so overt_attention started later still learns the state.
  head_busy_pub_ = create_publisher<std_msgs::msg::Bool>(
    "/gesture_execution/head_busy", rclcpp::QoS(1).transient_local());

  // Action server — handleGoal guards against inactive state
  action_server_ = rclcpp_action::create_server<GestureAction>(
    this,
    "/gesture_execution",
    std::bind(
      &GestureExecutionNode::handleGoal, this, std::placeholders::_1,
      std::placeholders::_2),
    std::bind(&GestureExecutionNode::handleCancel, this, std::placeholders::_1),
    std::bind(&GestureExecutionNode::handleAccepted, this, std::placeholders::_1));

  RCLCPP_INFO(
    get_logger(), "GestureExecutionNode configured (verbose_mode: %s)",
    verbose_mode_ ? "true" : "false");
  return CallbackReturn::SUCCESS;
}

// ─────────────────────────────────────────────────────────────────────────────
// on_activate — activate publishers, subscribe to joint_states and robot_pose
// ─────────────────────────────────────────────────────────────────────────────

GestureExecutionNode::CallbackReturn GestureExecutionNode::on_activate(
  const rclcpp_lifecycle::State & state)
{
  LifecycleNode::on_activate(state);
  lifecycle_active_ = true;

  sensor_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  rclcpp::SubscriptionOptions sensor_options;
  sensor_options.callback_group = sensor_callback_group_;
  joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(
    topics_.joint_states, 10,
    std::bind(&GestureExecutionNode::jointStatesCallback, this, std::placeholders::_1),
    sensor_options);
  pose_sub_ = create_subscription<nav_msgs::msg::Odometry>(
    topics_.robot_pose, 10,
    std::bind(&GestureExecutionNode::robotPoseCallback, this, std::placeholders::_1),
    sensor_options);

  RCLCPP_INFO(
    get_logger(),
    "GestureExecutionNode activated — ready for goals on /gesture_execution");
  return CallbackReturn::SUCCESS;
}

// ─────────────────────────────────────────────────────────────────────────────
// on_deactivate — destroy the joint_states/robot_pose subscriptions
// ─────────────────────────────────────────────────────────────────────────────

GestureExecutionNode::CallbackReturn GestureExecutionNode::on_deactivate(
  const rclcpp_lifecycle::State & state)
{
  lifecycle_active_ = false;
  joint_sub_.reset();
  pose_sub_.reset();
  LifecycleNode::on_deactivate(state);
  RCLCPP_INFO(get_logger(), "GestureExecutionNode deactivated");
  return CallbackReturn::SUCCESS;
}

// ─────────────────────────────────────────────────────────────────────────────
// on_cleanup — destroy the lifecycle publishers and the action server
// ─────────────────────────────────────────────────────────────────────────────

GestureExecutionNode::CallbackReturn GestureExecutionNode::on_cleanup(
  const rclcpp_lifecycle::State &)
{
  joint_traj_pub_.reset();
  marker_pub_.reset();
  head_busy_pub_.reset();
  action_server_.reset();
  tf_listener_.reset();
  tf_buffer_.reset();
  RCLCPP_INFO(get_logger(), "GestureExecutionNode cleaned up");
  return CallbackReturn::SUCCESS;
}

// ─────────────────────────────────────────────────────────────────────────────
// on_shutdown — log the shutdown transition
// ─────────────────────────────────────────────────────────────────────────────

GestureExecutionNode::CallbackReturn GestureExecutionNode::on_shutdown(
  const rclcpp_lifecycle::State &)
{
  RCLCPP_INFO(get_logger(), "GestureExecutionNode shutting down");
  return CallbackReturn::SUCCESS;
}

// ── Internal helpers ──────────────────────────────────────────────────────

void GestureExecutionNode::initJointStates()
{
  joint_states_["HeadPitch"] = DEFAULT_HEAD_PITCH;
  joint_states_["HeadYaw"] = DEFAULT_HEAD_YAW;
  joint_states_["RShoulderPitch"] = home_positions_.r_arm[0];
  joint_states_["RShoulderRoll"] = home_positions_.r_arm[1];
  joint_states_["RElbowYaw"] = home_positions_.r_arm[2];
  joint_states_["RElbowRoll"] = home_positions_.r_arm[3];
  joint_states_["RWristYaw"] = home_positions_.r_arm[4];
  joint_states_["LShoulderPitch"] = home_positions_.l_arm[0];
  joint_states_["LShoulderRoll"] = home_positions_.l_arm[1];
  joint_states_["LElbowYaw"] = home_positions_.l_arm[2];
  joint_states_["LElbowRoll"] = home_positions_.l_arm[3];
  joint_states_["LWristYaw"] = home_positions_.l_arm[4];
  joint_states_["RHand"] = 0.67;
  joint_states_["LHand"] = 0.67;
  joint_states_["HipPitch"] = home_positions_.leg[0];
  joint_states_["HipRoll"] = home_positions_.leg[1];
  joint_states_["KneePitch"] = home_positions_.leg[2];
}

// ── Subscription callbacks ─────────────────────────────────────────────────

void GestureExecutionNode::jointStatesCallback(const sensor_msgs::msg::JointState::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(state_mutex_);
  for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
    auto it = joint_states_.find(msg->name[i]);
    if (it != joint_states_.end()) {
      it->second = msg->position[i];
    }
  }
}

void GestureExecutionNode::robotPoseCallback(const nav_msgs::msg::Odometry::SharedPtr msg)
{
  const auto & p = msg->pose.pose;
  std::lock_guard<std::mutex> lock(state_mutex_);
  robot_pose_received_ = true;
  robot_pose_stamp_ = rclcpp::Time(msg->header.stamp, RCL_ROS_TIME);
  robot_pose_.x = p.position.x;
  robot_pose_.y = p.position.y;
  // Yaw from quaternion (roll/pitch are ~0 for a ground robot).
  const auto & q = p.orientation;
  robot_pose_.theta =
    std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

// ── Action server callbacks ────────────────────────────────────────────────

rclcpp_action::GoalResponse GestureExecutionNode::handleGoal(
  const rclcpp_action::GoalUUID &, std::shared_ptr<const GestureAction::Goal> goal)
{
  if (!lifecycle_active_) {
    RCLCPP_WARN(get_logger(), "Rejecting goal — node is not active");
    return rclcpp_action::GoalResponse::REJECT;
  }
  if (executing_) {
    RCLCPP_WARN(get_logger(), "Gesture in progress — rejecting new goal");
    return rclcpp_action::GoalResponse::REJECT;
  }
  RCLCPP_INFO(
    get_logger(), "Accepting goal: type='%s' name='%s'",
    goal->gesture_type.c_str(), goal->gesture_name.c_str());
  return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
}

rclcpp_action::CancelResponse GestureExecutionNode::handleCancel(
  const std::shared_ptr<GoalHandleGesture>)
{
  RCLCPP_INFO(get_logger(), "Cancel requested (NAOqi motion cannot be stopped mid-way)");
  return rclcpp_action::CancelResponse::ACCEPT;
}

void GestureExecutionNode::handleAccepted(const std::shared_ptr<GoalHandleGesture> goal_handle)
{
  // Executed synchronously (single-threaded spin in main()) — mirrors the
  // reference implementation, where execute_callback blocks the executor
  // for the duration of the gesture while a background thread streams
  // feedback.
  execute(goal_handle);
}

void GestureExecutionNode::execute(const std::shared_ptr<GoalHandleGesture> goal_handle)
{
  executing_ = true;
  feedback_stop_ = false;

  auto goal = goal_handle->get_goal();
  auto result = std::make_shared<GestureAction::Result>();

  std::string gesture_type = goal->gesture_type;
  // Trim whitespace and lowercase, matching Python's `.strip().lower()`.
  gesture_type.erase(
    gesture_type.begin(), std::find_if(
      gesture_type.begin(), gesture_type.end(),
      [](unsigned char c) {return !std::isspace(c);}));
  gesture_type.erase(
    std::find_if(
      gesture_type.rbegin(), gesture_type.rend(),
      [](unsigned char c) {return !std::isspace(c);}).base(), gesture_type.end());
  std::transform(
    gesture_type.begin(), gesture_type.end(), gesture_type.begin(),
    [](unsigned char c) {return std::tolower(c);});

  double start_time = nowSeconds();

  if (verbose_mode_) {
    RCLCPP_INFO(
      get_logger(), "Executing gesture — type='%s', name='%s', duration=%" PRId64 "ms",
      gesture_type.c_str(), goal->gesture_name.c_str(),
      static_cast<int64_t>(goal->gesture_duration));
  }

  std::thread feedback_thread(&GestureExecutionNode::publishElapsedFeedback, this, goal_handle,
    start_time);

  // overt_attention leaves the head alone while a gesture moves it.
  std::vector<std::string> iconic_parts;
  {
    auto it = gestures_.find(goal->gesture_name.empty() ? gesture_type : goal->gesture_name);
    if (it != gestures_.end()) {iconic_parts = it->second.arms;}
  }
  const bool moves_head = head_motion::movesHead(gesture_type, iconic_parts);
  if (moves_head) {publishHeadBusy(true);}

  bool success = false;
  std::string error_message;
  try {
    success = executeGesture(
      gesture_type, goal->gesture_name, goal->gesture_duration,
      goal->bow_nod_angle, goal->location_x, goal->location_y, goal->location_z);
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "Gesture failed: %s", e.what());
    error_message = e.what();
  }

  feedback_stop_ = true;
  if (feedback_thread.joinable()) {feedback_thread.join();}
  if (moves_head) {publishHeadBusy(false);}

  result->success = success;
  result->actual_duration_seconds = static_cast<float>(nowSeconds() - start_time);
  result->message = success ? "completed" : (error_message.empty() ? "failed" : error_message);

  // A gesture outlives a Ctrl-C given during it. The action server is invalid by
  // then and throws on a result, which nobody is left to receive.
  try {
    if (success) {
      RCLCPP_INFO(get_logger(), "Gesture completed in %.2fs", result->actual_duration_seconds);
      goal_handle->succeed(result);
    } else {
      RCLCPP_ERROR(get_logger(), "Gesture execution failed");
      goal_handle->abort(result);
    }
  } catch (const std::exception & e) {
    if (rclcpp::ok()) {
      RCLCPP_ERROR(get_logger(), "Could not report the gesture's result: %s", e.what());
    }
  }
  executing_ = false;
}

void GestureExecutionNode::publishElapsedFeedback(
  const std::shared_ptr<GoalHandleGesture> goal_handle, double start_time)
{
  while (!feedback_stop_) {
    auto feedback = std::make_shared<GestureAction::Feedback>();
    feedback->elapsed_seconds = static_cast<float>(nowSeconds() - start_time);
    try {
      goal_handle->publish_feedback(feedback);
    } catch (const std::exception &) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

// ── Gesture execution ────────────────────────────────────────────────────

bool GestureExecutionNode::executeGesture(
  const std::string & gesture_type, const std::string & gesture_name,
  int64_t gesture_duration_ms, int64_t bow_nod_angle,
  double location_x, double location_y, double location_z)
{
  // The total time of the gesture; 0 = its default (gesture_timing.h).
  gesture_duration_ms = gesture_timing::requestedDurationMs(gesture_duration_ms);

  if (gesture_type == "deictic") {
    return executeDeicticGesture(location_x, location_y, location_z, gesture_duration_ms);
  } else if (gesture_type == "iconic") {
    return executeIconicGesture(gesture_name, gesture_duration_ms);
  } else if (gesture_type == "symbolic") {
    RCLCPP_WARN(get_logger(), "Symbolic gestures not implemented yet");
    return false;
  } else if (gesture_type == "bow") {
    return executeBowingGesture(bow_nod_angle, gesture_duration_ms);
  } else if (gesture_type == "nod") {
    return executeNoddingGesture(bow_nod_angle, gesture_duration_ms);
  } else if (gesture_type == "head_shake") {
    return executeShakingGesture(bow_nod_angle, gesture_duration_ms);
  } else {
    return executeIconicGesture(gesture_type, gesture_duration_ms);
  }
}

bool GestureExecutionNode::currentRobotPose(RobotPose & pose, std::string & source)
{
  try {
    const auto t = tf_buffer_->lookupTransform(
      "map", "base_footprint", tf2::TimePointZero, tf2::durationFromSec(0.2));
    // The latest transform can be any age: one that stopped coming (no
    // localization any more) is not the robot's pose now.
    const double age = (now() - rclcpp::Time(t.header.stamp, RCL_ROS_TIME)).seconds();
    if (age > 1.0) {
      throw tf2::TransformException("map -> base_footprint is " + std::to_string(age) + " s old");
    }
    const auto & q = t.transform.rotation;
    pose.x = t.transform.translation.x;
    pose.y = t.transform.translation.y;
    pose.theta = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
    source = "TF map->base_footprint";
    return true;
  } catch (const tf2::TransformException &) {
    // No map frame (e.g. navigation not running): fall back to the topic.
  }
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (!robot_pose_received_) {
    return false;
  }
  pose = robot_pose_;
  const double age = (now() - robot_pose_stamp_).seconds();
  source = topics_.robot_pose + " (" + std::to_string(age).substr(0, 4) + " s old)";
  return true;
}

bool GestureExecutionNode::executeDeicticGesture(
  double point_x, double point_y, double point_z,
  int64_t duration_ms)
{
  try {
    // Read the pose now, when the goal is executed: Nav2's own TF first, so
    // pointing agrees with where navigation says the robot is. A wrong
    // heading once made a target in front look behind the robot (test tour,
    // 2026-11-29); the pose and its source are logged for every gesture.
    RobotPose robot;
    std::string source;
    if (!currentRobotPose(robot, source)) {
      RCLCPP_WARN(
        get_logger(), "No robot pose (TF map->base_footprint or %s); "
        "pointing as if the robot were at the map origin", topics_.robot_pose.c_str());
      source = "none";
    }
    RCLCPP_INFO(
      get_logger(),
      "Deictic: robot at (%.2f, %.2f) facing %.0f deg [%s], target (%.2f, %.2f, %.2f)",
      robot.x, robot.y, robot.theta * 180.0 / M_PI, source.c_str(), point_x, point_y, point_z);
    double robot_x = robot.x * 1000.0;
    double robot_y = robot.y * 1000.0;
    double robot_theta = robot.theta;

    double relative_x = (point_x * 1000.0) - robot_x;
    double relative_y = (point_y * 1000.0) - robot_y;
    double pointing_x = relative_x * std::cos(-robot_theta) - relative_y * std::sin(-robot_theta);
    double pointing_y = relative_y * std::cos(-robot_theta) + relative_x * std::sin(-robot_theta);
    double pointing_z = point_z * 1000.0;

    if (verbose_mode_) {
      RCLCPP_INFO(
        get_logger(), "Pointing coordinates: (%.1f, %.1f, %.1f)", pointing_x, pointing_y,
        pointing_z);
    }

    if (pointing_x < 0.0) {
      RCLCPP_ERROR(get_logger(), "Target behind robot: x=%.1fmm", pointing_x);
      return false;
    }

    int pointing_arm =
      (pointing_y <= 0.0) ? pepper_kinematics::RIGHT_ARM : pepper_kinematics::LEFT_ARM;
    double shoulder_x = SHOULDER_OFFSET_X;
    double shoulder_y =
      (pointing_arm == pepper_kinematics::LEFT_ARM) ? SHOULDER_OFFSET_Y : -SHOULDER_OFFSET_Y;
    double shoulder_z = SHOULDER_OFFSET_Z + TORSO_HEIGHT;

    double distance = std::sqrt(
      std::pow(pointing_x - shoulder_x, 2) + std::pow(pointing_y - shoulder_y, 2) +
      std::pow(pointing_z - shoulder_z, 2));
    double l_2 = distance - UPPER_ARM_LENGTH;

    double elbow_x = ((UPPER_ARM_LENGTH * pointing_x) + (l_2 * shoulder_x)) / distance;
    double elbow_y = ((UPPER_ARM_LENGTH * pointing_y) + (l_2 * shoulder_y)) / distance;
    double elbow_z = ((UPPER_ARM_LENGTH * pointing_z) + (l_2 * shoulder_z)) / distance;
    elbow_z -= TORSO_HEIGHT;

    auto angles = pepper_kinematics::getArmShoulderAngles(pointing_arm, elbow_x, elbow_y, elbow_z);
    double shoulder_pitch = angles[0];
    double shoulder_roll = angles[1];

    if (std::isnan(shoulder_pitch) || std::isnan(shoulder_roll)) {
      RCLCPP_ERROR(get_logger(), "Invalid joint angles (unreachable target)");
      return false;
    }

    if (!checkJointLimits(pointing_arm, shoulder_pitch, shoulder_roll)) {
      return false;
    }

    publishDeicticVisualization(
      pointing_x, pointing_y, pointing_z, shoulder_x, shoulder_y,
      shoulder_z, pointing_arm);

    return executePointingMotion(
      pointing_arm, shoulder_pitch, shoulder_roll, duration_ms,
      pointing_x, pointing_y, pointing_z);
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "Deictic gesture failed: %s", e.what());
    return false;
  }
}

bool GestureExecutionNode::checkJointLimits(int arm, double shoulder_pitch, double shoulder_roll)
{
  if (arm == pepper_kinematics::RIGHT_ARM) {
    if (shoulder_pitch < MIN_RSHOULDER_PITCH || shoulder_pitch > MAX_RSHOULDER_PITCH ||
      shoulder_roll < MIN_RSHOULDER_ROLL || shoulder_roll > MAX_RSHOULDER_ROLL)
    {
      RCLCPP_ERROR(
        get_logger(), "Right arm limits exceeded: pitch=%.1f deg, roll=%.1f deg",
        pepper_kinematics::radiansToDegrees(shoulder_pitch),
        pepper_kinematics::radiansToDegrees(shoulder_roll));
      return false;
    }
  } else {
    if (shoulder_pitch < MIN_LSHOULDER_PITCH || shoulder_pitch > MAX_LSHOULDER_PITCH ||
      shoulder_roll < MIN_LSHOULDER_ROLL || shoulder_roll > MAX_LSHOULDER_ROLL)
    {
      RCLCPP_ERROR(
        get_logger(), "Left arm limits exceeded: pitch=%.1f deg, roll=%.1f deg",
        pepper_kinematics::radiansToDegrees(shoulder_pitch),
        pepper_kinematics::radiansToDegrees(shoulder_roll));
      return false;
    }
  }
  return true;
}

bool GestureExecutionNode::executePointingMotion(
  int arm, double shoulder_pitch, double shoulder_roll,
  int64_t duration_ms, double pointing_x, double pointing_y,
  double pointing_z)
{
  try {
    // Out, hold and back in the total gesture_duration (0 = the default). The
    // hold is read for every gesture, so it can be changed while running.
    double duration_sec = gesture_timing::motionDurationS(duration_ms);
    const double move_sec = gesture_timing::deicticMoveS(
      duration_sec, get_parameter("deictic_hold_s").as_double());
    auto head_angles = calculateHeadAnglesToTarget(pointing_x, pointing_y, pointing_z);
    double head_pitch = head_angles[0];
    double head_yaw = head_angles[1];

    std::vector<std::string> arm_joint_names;
    std::vector<double> pointing_angles;
    std::vector<double> home_position;
    std::string hand_joint_name;

    if (arm == pepper_kinematics::RIGHT_ARM) {
      arm_joint_names = {"RShoulderPitch", "RShoulderRoll", "RElbowYaw", "RElbowRoll", "RWristYaw"};
      pointing_angles = {shoulder_pitch, shoulder_roll, 2.0857, 0.0, -1.0};
      home_position = home_positions_.r_arm;
      hand_joint_name = "RHand";
    } else {
      arm_joint_names = {"LShoulderPitch", "LShoulderRoll", "LElbowYaw", "LElbowRoll", "LWristYaw"};
      pointing_angles = {shoulder_pitch, shoulder_roll, -1.5620, -0.0, -1.0};
      home_position = home_positions_.l_arm;
      hand_joint_name = "LHand";
    }

    std::vector<std::string> head_joint_names = {"HeadPitch", "HeadYaw"};
    std::vector<double> head_home = home_positions_.head;
    std::vector<double> head_pointing = {head_pitch, head_yaw};
    std::vector<double> hand_home_position = {0.67};
    std::vector<double> hand_open_position = {1.0};

    std::vector<std::string> joint_names = arm_joint_names;
    joint_names.insert(joint_names.end(), head_joint_names.begin(), head_joint_names.end());
    joint_names.push_back(hand_joint_name);

    auto concatRow = [](std::vector<double> a, const std::vector<double> & b,
        const std::vector<double> & c) {
        a.insert(a.end(), b.begin(), b.end());
        a.insert(a.end(), c.begin(), c.end());
        return a;
      };
    std::vector<double> point_waypoint = concatRow(
      pointing_angles, head_pointing,
      hand_open_position);
    std::vector<double> return_waypoint = concatRow(home_position, head_home, hand_home_position);

    moveJointsBezier(
      joint_names, {point_waypoint, point_waypoint, return_waypoint},
      std::vector<double>{move_sec, duration_sec - move_sec, duration_sec}, true);
    std::this_thread::sleep_for(std::chrono::duration<double>(duration_sec));
    return true;
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "Pointing motion failed: %s", e.what());
    return false;
  }
}

std::array<double, 2> GestureExecutionNode::calculateHeadAnglesToTarget(
  double target_x, double target_y, double target_z)
{
  double distance_xy = std::sqrt(target_x * target_x + target_y * target_y);
  double head_yaw = std::atan2(target_y, target_x);
  const double HEAD_HEIGHT = 300.0;
  double head_pitch = -std::atan2(target_z - HEAD_HEIGHT, distance_xy);
  head_yaw = std::max(HEAD_YAW_MIN, std::min(head_yaw, HEAD_YAW_MAX));
  head_pitch = std::max(HEAD_PITCH_MIN, std::min(head_pitch, HEAD_PITCH_MAX));
  return {head_pitch, head_yaw};
}

bool GestureExecutionNode::executeIconicGesture(
  const std::string & gesture_name,
  int64_t duration_ms)
{
  try {
    auto it = gestures_.find(gesture_name);
    if (it == gestures_.end()) {
      RCLCPP_ERROR(get_logger(), "Gesture '%s' not found", gesture_name.c_str());
      return false;
    }
    const GestureDescriptor & gesture = it->second;
    if (gesture.arms.empty() || gesture.per_arm.empty()) {
      RCLCPP_ERROR(get_logger(), "Invalid gesture data");
      return false;
    }

    std::vector<std::string> all_joint_names;
    std::vector<float> all_joint_angles;
    std::vector<float> all_times;
    double max_duration = 0.0;

    for (const auto & arm_name : gesture.arms) {
      auto arm_it = gesture.per_arm.find(arm_name);
      if (arm_it == gesture.per_arm.end()) {continue;}
      const ArmWaypoints & aw = arm_it->second;

      std::vector<double> arm_times = aw.times;
      double arm_duration;
      if (!arm_times.empty()) {
        arm_duration = arm_times.back();
      } else {
        // No times in gesture.yaml: spread the waypoints evenly.
        arm_duration = static_cast<double>(
          duration_ms > 0 ? duration_ms : gesture_timing::DEFAULT_ICONIC_DURATION_MS) / 1000.0;
        size_t num_waypoints = aw.waypoints.size();
        arm_times.resize(num_waypoints);
        for (size_t i = 0; i < num_waypoints; ++i) {
          arm_times[i] = arm_duration * static_cast<double>(i + 1) /
            static_cast<double>(num_waypoints);
        }
      }

      max_duration = std::max(max_duration, arm_duration);
      all_joint_names.insert(all_joint_names.end(), aw.joint_names.begin(), aw.joint_names.end());

      size_t num_joints = aw.joint_names.size();
      size_t num_waypoints = aw.waypoints.size();
      for (size_t joint_idx = 0; joint_idx < num_joints; ++joint_idx) {
        for (size_t wp_idx = 0; wp_idx < num_waypoints; ++wp_idx) {
          all_joint_angles.push_back(static_cast<float>(aw.waypoints[wp_idx][joint_idx]));
          all_times.push_back(static_cast<float>(arm_times[wp_idx]));
        }
      }
    }

    if (all_joint_names.empty()) {
      RCLCPP_ERROR(get_logger(), "No valid joints to execute");
      return false;
    }

    // gesture_duration is the total time: scale the whole gesture to it,
    // keeping its rhythm, but never faster than MAX_ICONIC_SPEEDUP x.
    const double scale = gesture_timing::iconicTimeScale(max_duration, duration_ms);
    if (duration_ms > 0 && scale * max_duration > duration_ms / 1000.0 + 1e-6) {
      RCLCPP_WARN(
        get_logger(), "'%s': %.1f s requested; played in %.1f s, the fastest safe (%.1fx its "
        "own %.1f s)", gesture_name.c_str(), duration_ms / 1000.0, scale * max_duration,
        gesture_timing::MAX_ICONIC_SPEEDUP, max_duration);
    }
    for (auto & t : all_times) {
      t = static_cast<float>(t * scale);
    }
    max_duration *= scale;

    publishJointTrajectory(all_joint_names, all_joint_angles, all_times, true);
    std::this_thread::sleep_for(std::chrono::duration<double>(max_duration));
    return true;
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "Iconic gesture failed: %s", e.what());
    return false;
  }
}

bool GestureExecutionNode::executeBowingGesture(int64_t bow_angle, int64_t duration_ms)
{
  try {
    // Out and back in the total gesture_duration (0 = the default).
    double duration_sec = gesture_timing::motionDurationS(duration_ms);
    double bow_angle_clamped =
      std::max(MIN_BOW_ANGLE, std::min(static_cast<double>(bow_angle), MAX_BOW_ANGLE));
    double bow_angle_rad = -pepper_kinematics::degreesToRadians(bow_angle_clamped);
    std::vector<std::string> joint_names = {"HipPitch", "HipRoll", "KneePitch"};
    std::vector<double> home_position = home_positions_.leg;
    std::vector<double> bow_position = {bow_angle_rad, -0.00766, 0.03221};
    moveJointsBezier(
      joint_names, {home_position, bow_position, home_position}, duration_sec,
      true);
    std::this_thread::sleep_for(std::chrono::duration<double>(duration_sec));
    return true;
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "Bowing gesture failed: %s", e.what());
    return false;
  }
}

bool GestureExecutionNode::executeNoddingGesture(int64_t nod_angle, int64_t duration_ms)
{
  try {
    // Down and up, once or twice, and back in the total gesture_duration (0 = the default), from
    // where the head is looking (head_motion.h), not from straight ahead.
    double duration_sec = gesture_timing::motionDurationS(duration_ms);
    double nod_angle_clamped =
      std::max(MIN_NOD_ANGLE, std::min(static_cast<double>(nod_angle), MAX_NOD_ANGLE));
    double nod_angle_rad = pepper_kinematics::degreesToRadians(nod_angle_clamped);
    const auto [pitch, yaw] = settledHead();
    moveJointsBezier(
      {"HeadPitch", "HeadYaw"}, head_motion::nodWaypoints(
        pitch, yaw, nod_angle_rad, head_motion::nodCount(duration_sec)),
      duration_sec, true);
    std::this_thread::sleep_for(std::chrono::duration<double>(duration_sec));
    return true;
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "Nodding gesture failed: %s", e.what());
    return false;
  }
}

bool GestureExecutionNode::executeShakingGesture(int64_t shake_angle, int64_t duration_ms)
{
  try {
    // Side to side and back in the total gesture_duration, around where the
    // head is looking; bow_nod_angle is the first swing.
    double duration_sec = gesture_timing::motionDurationS(duration_ms);
    double angle_clamped =
      std::max(MIN_NOD_ANGLE, std::min(static_cast<double>(shake_angle), MAX_NOD_ANGLE));
    double angle_rad = pepper_kinematics::degreesToRadians(angle_clamped);
    const auto [pitch, yaw] = settledHead();
    moveJointsBezier(
      {"HeadPitch", "HeadYaw"}, head_motion::shakeWaypoints(pitch, yaw, angle_rad),
      duration_sec, true);
    std::this_thread::sleep_for(std::chrono::duration<double>(duration_sec));
    return true;
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "Shaking gesture failed: %s", e.what());
    return false;
  }
}

std::pair<double, double> GestureExecutionNode::settledHead()
{
  // overt_attention stops commanding once head_busy is out, but NAOqi still
  // finishes its last command: a gesture around a head on its way somewhere
  // would end off the visitor. Wait until it has stood still for 150 ms
  // (joint states arrive on the other executor thread), 0.8 s at most.
  auto read = [this]() {
      std::lock_guard<std::mutex> lock(state_mutex_);
      return std::make_pair(joint_states_["HeadPitch"], joint_states_["HeadYaw"]);
    };
  auto head = read();
  int still = 0;
  for (int i = 0; i < 16 && still < 3; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto now = read();
    const bool moved = std::abs(now.first - head.first) > 0.005 ||
      std::abs(now.second - head.second) > 0.005;
    still = moved ? 0 : still + 1;
    head = now;
  }
  return head;
}

void GestureExecutionNode::publishHeadBusy(bool busy)
{
  if (!head_busy_pub_) {return;}
  std_msgs::msg::Bool msg;
  msg.data = busy;
  head_busy_pub_->publish(msg);
}

void GestureExecutionNode::moveJointsBezier(
  const std::vector<std::string> & joint_names,
  const std::vector<std::vector<double>> & waypoints,
  double total_duration, bool use_bezier)
{
  std::vector<double> times(waypoints.size());
  for (size_t i = 0; i < times.size(); ++i) {
    times[i] = total_duration * static_cast<double>(i + 1) / static_cast<double>(times.size());
  }
  moveJointsBezier(joint_names, waypoints, times, use_bezier);
}

void GestureExecutionNode::moveJointsBezier(
  const std::vector<std::string> & joint_names,
  const std::vector<std::vector<double>> & waypoints,
  const std::vector<double> & times, bool use_bezier)
{
  size_t num_joints = joint_names.size();
  size_t num_waypoints = waypoints.size();
  for (const auto & wp : waypoints) {
    if (wp.size() != num_joints) {
      RCLCPP_ERROR(get_logger(), "Waypoint dimension mismatch");
      return;
    }
  }

  if (times.size() != num_waypoints) {
    RCLCPP_ERROR(get_logger(), "%zu times for %zu waypoints", times.size(), num_waypoints);
    return;
  }

  std::vector<float> msg_joint_angles;
  std::vector<float> msg_times;
  for (size_t joint_idx = 0; joint_idx < num_joints; ++joint_idx) {
    for (size_t wp_idx = 0; wp_idx < num_waypoints; ++wp_idx) {
      msg_joint_angles.push_back(static_cast<float>(waypoints[wp_idx][joint_idx]));
      msg_times.push_back(static_cast<float>(times[wp_idx]));
    }
  }

  publishJointTrajectory(joint_names, msg_joint_angles, msg_times, use_bezier);
}

void GestureExecutionNode::publishJointTrajectory(
  const std::vector<std::string> & joint_names,
  const std::vector<float> & joint_angles,
  const std::vector<float> & times, bool use_bezier)
{
  naoqi_bridge_msgs::msg::JointAnglesTrajectory msg;
  msg.header.stamp = get_clock()->now();
  msg.joint_names = joint_names;
  msg.relative = 0;
  msg.use_bezier = use_bezier;
  msg.joint_angles = joint_angles;
  msg.times = times;
  joint_traj_pub_->publish(msg);

  if (verbose_mode_) {
    size_t num_joints = joint_names.size();
    size_t num_wp = num_joints > 0 ? joint_angles.size() / num_joints : 0;
    double total_time = times.empty() ? 0.0 : times.back();
    RCLCPP_INFO(
      get_logger(), "Trajectory: %zu joints, %zu waypoints over %.2fs",
      num_joints, num_wp, total_time);
  }
}

void GestureExecutionNode::publishDeicticVisualization(
  double target_x, double target_y, double target_z,
  double shoulder_x, double shoulder_y, double shoulder_z,
  int arm)
{
  try {
    auto stamp = get_clock()->now();

    auto makeMarker = [&](const std::string & ns, int mid, int32_t mtype) {
        visualization_msgs::msg::Marker m;
        m.header.stamp = stamp;
        m.header.frame_id = "base_link";
        m.ns = ns;
        m.id = mid;
        m.type = mtype;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.orientation.w = 1.0;
        m.lifetime.sec = 10;
        m.color.a = 1.0;
        return m;
      };

    // Target sphere
    auto tm = makeMarker("deictic_target", 0, visualization_msgs::msg::Marker::SPHERE);
    tm.pose.position.x = target_x / 1000.0;
    tm.pose.position.y = target_y / 1000.0;
    tm.pose.position.z = target_z / 1000.0;
    tm.scale.x = tm.scale.y = tm.scale.z = 0.1;
    tm.color.r = 1.0;
    marker_pub_->publish(tm);

    // Shoulder sphere
    auto sm = makeMarker("deictic_shoulder", 1, visualization_msgs::msg::Marker::SPHERE);
    sm.pose.position.x = shoulder_x / 1000.0;
    sm.pose.position.y = shoulder_y / 1000.0;
    sm.pose.position.z = shoulder_z / 1000.0;
    sm.scale.x = sm.scale.y = sm.scale.z = 0.06;
    if (arm == pepper_kinematics::LEFT_ARM) {sm.color.g = 1.0;} else {sm.color.b = 1.0;}
    marker_pub_->publish(sm);

    // Arrow
    auto lm = makeMarker("deictic_line", 2, visualization_msgs::msg::Marker::ARROW);
    lm.color.a = 0.8;
    lm.scale.x = 0.03;
    lm.scale.y = 0.06;
    lm.scale.z = 0.12;
    geometry_msgs::msg::Point start;
    start.x = shoulder_x / 1000.0;
    start.y = shoulder_y / 1000.0;
    start.z = shoulder_z / 1000.0;
    geometry_msgs::msg::Point end;
    end.x = target_x / 1000.0;
    end.y = target_y / 1000.0;
    end.z = target_z / 1000.0;
    lm.points = {start, end};
    if (arm == pepper_kinematics::LEFT_ARM) {lm.color.g = 1.0;} else {lm.color.b = 1.0;}
    marker_pub_->publish(lm);
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "Visualization failed: %s", e.what());
  }
}
