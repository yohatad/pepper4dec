/* behavior_controller_implementation.cpp
 *
 * Implements the custom BehaviorTree.CPP node types used by the
 * behavior_controller's tour-guide trees: ROS action/service wrappers,
 * stateful perception/speech conditions, the exhibit-queue tour-loop nodes,
 * and blackboard/logging utilities. Also defines initializeTree(), which
 * registers all of them and loads the scenario's behavior tree XML.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Email: yohatad123@gmail.com
 * Date: February 9, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 * This software is provided 'as-is' for research and educational purposes
 * within the DEC project.
 */

#include <cstdio>
#include <ctime>
#include <filesystem>
#include <limits>

#include "behavior_controller/behavior_controller_interface.h"

#include <behaviortree_ros2/bt_service_node.hpp>
#include <behaviortree_ros2/bt_action_node.hpp>
#include <behaviortree_ros2/ros_node_params.hpp>
#include <behaviortree_ros2/plugins.hpp>


//=============================================================================
// AnimateBehaviorNode
// Action: dec_interfaces::action::AnimateBehavior
//
// Goal fields:
//   string  behavior_type     – "All", "body", "hands", "rotation"
//   float32 selected_range    – 0.0 to 1.0
//   int32   duration_seconds  – 0 = run until cancelled
//
// Result fields:
//   bool    success
//   string  message
//   float32 total_duration
//
// Feedback fields:
//   string  current_limb
//   int32   gestures_completed
//   float32 elapsed_time
//   bool    is_running
//=============================================================================

BT::PortsList AnimateBehaviorNode::providedPorts()
{
  return {
    BT::InputPort<std::string>("action_name", "/animate_behavior", "Action server name"),
    BT::InputPort<std::string>("behavior_type", "All", "all | body | hands | rotation"),
    BT::InputPort<float>("selected_range", 0.5f, "Movement range [0.0, 1.0]"),
    BT::InputPort<int>("duration_seconds", 0, "Duration in seconds (0 = indefinite)"),
    BT::OutputPort<std::string>("message", "Result message from action server"),
    BT::OutputPort<std::string>("current_limb", "Feedback: limb currently animating"),
    BT::OutputPort<int>("gestures_completed", "Feedback: number of gestures completed"),
    BT::OutputPort<float>("elapsed_time", "Feedback: elapsed time in seconds"),
    BT::OutputPort<bool>("is_running", "Feedback: whether animation is active"),
  };
}

bool AnimateBehaviorNode::setGoal(Goal & goal)
{
  auto behavior_type = getInput<std::string>("behavior_type");
  auto selected_range = getInput<float>("selected_range");
  auto duration_seconds = getInput<int>("duration_seconds");

  if (!behavior_type || !selected_range || !duration_seconds) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "[AnimateBehaviorNode] Missing required input port(s)");
    return false;
  }

  goal.behavior_type = behavior_type.value();
  goal.selected_range = selected_range.value();
  goal.duration_seconds = duration_seconds.value();

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[AnimateBehaviorNode] Goal → type=%s range=%.2f duration=%ds",
      goal.behavior_type.c_str(), goal.selected_range, goal.duration_seconds);
  }
  return true;
}

BT::NodeStatus AnimateBehaviorNode::onFeedback(const std::shared_ptr<const Feedback> feedback)
{
  setOutput("current_limb", feedback->current_limb);
  setOutput("gestures_completed", feedback->gestures_completed);
  setOutput("elapsed_time", feedback->elapsed_time);
  setOutput("is_running", feedback->is_running);

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[AnimateBehaviorNode] Feedback: limb=%s completed=%d elapsed=%.2fs running=%s",
      feedback->current_limb.c_str(), feedback->gestures_completed,
      feedback->elapsed_time, feedback->is_running ? "true" : "false");
  }
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus AnimateBehaviorNode::onResultReceived(const WrappedResult & result)
{
  setOutput("message", result.result->message);

  if (!result.result->success) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[AnimateBehaviorNode] Action failed: %s", result.result->message.c_str());
    return BT::NodeStatus::FAILURE;
  }

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[AnimateBehaviorNode] Succeeded in %.2fs: %s",
      result.result->total_duration, result.result->message.c_str());
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus AnimateBehaviorNode::onFailure(BT::ActionNodeErrorCode error)
{
  RCLCPP_ERROR(
    rclcpp::get_logger("behavior_controller"),
    "[AnimateBehaviorNode] Action error: %s", toStr(error));
  return BT::NodeStatus::FAILURE;
}

//=============================================================================
// SeekVisitors
// Action: /overt_attention/seek_visitors  (dec_interfaces::action::SeekVisitors)
//
// At a stop the pose's heading is only an estimate of where the visitors
// stand: overt_attention looks around it and turns the body to the first face.
//=============================================================================

BT::PortsList SeekVisitorsNode::providedPorts()
{
  return {
    BT::InputPort<std::string>(
      "action_name", "/overt_attention/seek_visitors",
      "Action server name"),
    BT::InputPort<float>("window_deg", 0.0f, "How far to each side to look (0 = its default)"),
    BT::InputPort<float>("timeout_s", 0.0f, "Give up after this long (0 = its default)"),
    BT::OutputPort<float>("turned_deg", "How far the body turned, left positive"),
  };
}

bool SeekVisitorsNode::setGoal(Goal & goal)
{
  goal.window_deg = getInput<float>("window_deg").value_or(0.0f);
  goal.timeout_s = getInput<float>("timeout_s").value_or(0.0f);
  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[SeekVisitors] Goal → window=%.0f deg timeout=%.0f s", goal.window_deg, goal.timeout_s);
  }
  return true;
}

BT::NodeStatus SeekVisitorsNode::onResultReceived(const WrappedResult & result)
{
  setOutput("turned_deg", result.result->turned_deg);
  RCLCPP_INFO(
    rclcpp::get_logger("behavior_controller"),
    "[SeekVisitors] %s (turned %.0f deg)", result.result->message.c_str(),
    result.result->turned_deg);
  return result.result->found ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

BT::NodeStatus SeekVisitorsNode::onFailure(BT::ActionNodeErrorCode error)
{
  RCLCPP_WARN(
    rclcpp::get_logger("behavior_controller"),
    "[SeekVisitors] Action error: %s", toStr(error));
  return BT::NodeStatus::FAILURE;
}

//=============================================================================
// StopAnimateBehavior
// Service: /animate_behavior/stop  (std_srvs::srv::Trigger)
//
// Calls the stop service on the animate_behavior node to immediately halt any
// ongoing animation. Returns SUCCESS if the service confirms the stop, FAILURE
// if the service reports an error or is unavailable.
//=============================================================================

BT::PortsList StopAnimateBehavior::providedPorts()
{
  return {
    BT::InputPort<std::string>("service_name", "/animate_behavior/stop", "Service name"),
    BT::OutputPort<std::string>("message", "Response message from the stop service"),
  };
}

bool StopAnimateBehavior::setRequest(Request::SharedPtr & /*request*/)
{
  // std_srvs::srv::Trigger has an empty request — nothing to set
  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[StopAnimateBehavior] Sending stop request to /animate_behavior/stop");
  }
  return true;
}

BT::NodeStatus StopAnimateBehavior::onResponseReceived(const Response::SharedPtr & response)
{
  setOutput("message", response->message);

  if (!response->success) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[StopAnimateBehavior] Service returned failure: %s", response->message.c_str());
    return BT::NodeStatus::FAILURE;
  }

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[StopAnimateBehavior] Animation stopped: %s", response->message.c_str());
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus StopAnimateBehavior::onFailure(BT::ServiceNodeErrorCode error)
{
  RCLCPP_ERROR(
    rclcpp::get_logger("behavior_controller"),
    "[StopAnimateBehavior] Service error: %s", toStr(error));
  return BT::NodeStatus::FAILURE;
}

//=============================================================================
// GestureNode
// Action: dec_interfaces::action::Gesture
//
// Goal fields:
//   string  gesture_type
//   string  gesture_name
//   int64   gesture_duration
//   int64   bow_nod_angle
//   float64 location_x / y / z
//
// Result fields:
//   bool    success
//   string  message
//   float32 actual_duration_seconds
//
// Feedback fields:
//   float32 elapsed_seconds
//=============================================================================

BT::PortsList GestureNode::providedPorts()
{
  return {
    BT::InputPort<std::string>("action_name", "/gesture_execution", "Action server name"),
    BT::InputPort<std::string>("gesture_type", "", "Gesture type (e.g. iconic, deictic, bow, nod)"),
    BT::InputPort<std::string>("gesture_name", "", "Gesture name (e.g. welcome, wave, shake)"),
    BT::InputPort<int64_t>(
      "gesture_duration", 0, "Total duration in ms (0 = the gesture's default)"),
    BT::InputPort<int64_t>("bow_nod_angle", 0, "Bow/nod angle in degrees"),
    BT::InputPort<double>("location_x", 0.0, "Target x (metres)"),
    BT::InputPort<double>("location_y", 0.0, "Target y (metres)"),
    BT::InputPort<double>("location_z", 0.0, "Target z (metres)"),
    BT::OutputPort<std::string>("message", "Result message from action server"),
    BT::OutputPort<float>("elapsed_seconds", "Feedback: elapsed time in seconds"),
  };
}

bool GestureNode::setGoal(Goal & goal)
{
  auto gesture_type = getInput<std::string>("gesture_type");
  auto gesture_name = getInput<std::string>("gesture_name");
  auto gesture_duration = getInput<int64_t>("gesture_duration");
  auto bow_nod_angle = getInput<int64_t>("bow_nod_angle");
  auto location_x = getInput<double>("location_x");
  auto location_y = getInput<double>("location_y");
  auto location_z = getInput<double>("location_z");

  if (!gesture_type) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "[GestureNode] Missing required input port 'gesture_type'");
    return false;
  }

  goal.gesture_type = gesture_type.value();
  goal.gesture_name = gesture_name ? gesture_name.value() : "";
  goal.gesture_duration = gesture_duration ? gesture_duration.value() : 0;
  goal.bow_nod_angle = bow_nod_angle ? bow_nod_angle.value() : 0;
  goal.location_x = location_x ? location_x.value() : 0.0;
  goal.location_y = location_y ? location_y.value() : 0.0;
  goal.location_z = location_z ? location_z.value() : 0.0;

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[GestureNode] Goal → type=%s name=%s duration=%ldms target=(%.2f,%.2f,%.2f)",
      goal.gesture_type.c_str(), goal.gesture_name.c_str(), goal.gesture_duration,
      goal.location_x, goal.location_y, goal.location_z);
  }
  return true;
}

BT::NodeStatus GestureNode::onFeedback(const std::shared_ptr<const Feedback> feedback)
{
  setOutput("elapsed_seconds", feedback->elapsed_seconds);

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[GestureNode] Feedback: elapsed=%.2fs", feedback->elapsed_seconds);
  }
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus GestureNode::onResultReceived(const WrappedResult & result)
{
  setOutput("message", result.result->message);

  if (!result.result->success) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[GestureNode] Action failed: %s", result.result->message.c_str());
    return BT::NodeStatus::FAILURE;
  }

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[GestureNode] Succeeded in %.2fs: %s",
      result.result->actual_duration_seconds, result.result->message.c_str());
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus GestureNode::onFailure(BT::ActionNodeErrorCode error)
{
  RCLCPP_ERROR(
    rclcpp::get_logger("behavior_controller"),
    "[GestureNode] Action error: %s", toStr(error));
  return BT::NodeStatus::FAILURE;
}

//=============================================================================
// Navigate
// Action: nav2_msgs::action::NavigateToPose  →  server: /navigate_to_pose
//
// Goal fields:
//   geometry_msgs/PoseStamped pose  – constructed from goal_x, goal_y, goal_theta
//   string                behavior_tree  – leave empty for Nav2 default BT
//
// Result fields:
//   (empty – success/failure determined by result.code)
//
// Feedback fields:
//   geometry_msgs/PoseStamped current_pose
//   float32                   distance_remaining
//   int16                     number_of_recoveries
//=============================================================================

BT::PortsList Navigate::providedPorts()
{
  return {
    BT::InputPort<std::string>("action_name", "/navigate_to_pose", "Action server name"),
    BT::InputPort<double>("goal_x", "Goal x position (metres)"),
    BT::InputPort<double>("goal_y", "Goal y position (metres)"),
    BT::InputPort<double>("goal_theta", 0.0, "Goal heading (radians)"),
    BT::InputPort<std::string>("frame_id", "map", "Coordinate frame for the goal pose"),
    BT::OutputPort<float>("distance_remaining", "Feedback: metres remaining to goal"),
    BT::OutputPort<int>("recoveries", "Feedback: number of recovery attempts"),
    BT::InputPort<std::string>(
      "drive_speech", "", "Said once a few seconds into a longer drive (empty: nothing)"),
    BT::InputPort<std::string>(
      "recovery_speech", "", "Said when Nav2 starts a recovery (empty: nothing)"),
    BT::InputPort<std::string>(
      "blocked_speech", "", "Said when Pepper has not moved for a while (empty: nothing)"),
  };
}

bool Navigate::setGoal(Goal & goal)
{
  auto goal_x = getInput<double>("goal_x");
  auto goal_y = getInput<double>("goal_y");
  auto goal_theta = getInput<double>("goal_theta");
  auto frame_id = getInput<std::string>("frame_id");

  if (!goal_x || !goal_y) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "[Navigate] Missing required input port(s): goal_x, goal_y");
    return false;
  }

  const double x = goal_x.value();
  const double y = goal_y.value();
  const double theta = goal_theta ? goal_theta.value() : 0.0;

  goal.pose.header.frame_id = frame_id ? frame_id.value() : "map";
  goal.pose.header.stamp = rclcpp::Clock().now();
  goal.pose.pose.position.x = x;
  goal.pose.pose.position.y = y;
  goal.pose.pose.position.z = 0.0;

  // Yaw (radians) → quaternion: roll=0, pitch=0
  goal.pose.pose.orientation.x = 0.0;
  goal.pose.pose.orientation.y = 0.0;
  goal.pose.pose.orientation.z = std::sin(theta / 2.0);
  goal.pose.pose.orientation.w = std::cos(theta / 2.0);

  // Empty string → Nav2 uses its default navigation BT
  goal.behavior_tree = "";

  // A new drive for the lines said on the way. The speech client is made
  // now, so it has found text_to_speech by the time the first line is due.
  commentary_.reset();
  driveStart_ = std::chrono::steady_clock::now();
  const bool talks = !getInput<std::string>("drive_speech").value_or("").empty() ||
    !getInput<std::string>("recovery_speech").value_or("").empty() ||
    !getInput<std::string>("blocked_speech").value_or("").empty();
  if (talks && !ttsClient_) {
    if (auto node = node_.lock()) {
      ttsClient_ = rclcpp_action::create_client<dec_interfaces::action::TTS>(
        node, "/text_to_speech");
    }
  }

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[Navigate] Goal → frame=%s x=%.3f y=%.3f theta=%.3f rad",
      goal.pose.header.frame_id.c_str(), x, y, theta);
  }
  return true;
}

BT::NodeStatus Navigate::onFeedback(const std::shared_ptr<const Feedback> feedback)
{
  setOutput("distance_remaining", feedback->distance_remaining);
  setOutput("recoveries", static_cast<int>(feedback->number_of_recoveries));

  const auto & pose = feedback->current_pose.pose;
  const auto & q = pose.orientation;
  const std::string line = commentary_.update(
    std::chrono::duration<double>(std::chrono::steady_clock::now() - driveStart_).count(),
    feedback->distance_remaining, feedback->number_of_recoveries, pose.position.x,
    pose.position.y,
    std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)));
  if (line == "on_the_way") {
    say(getInput<std::string>("drive_speech").value_or(""));
  } else if (line == "recovery") {
    say(getInput<std::string>("recovery_speech").value_or(""));
  } else if (line == "blocked") {
    say(getInput<std::string>("blocked_speech").value_or(""));
  }

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[Navigate] Feedback: %.2fm remaining, %d recoveries",
      feedback->distance_remaining, feedback->number_of_recoveries);
  }
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus Navigate::onResultReceived(const WrappedResult & result)
{
  if (result.code != rclcpp_action::ResultCode::SUCCEEDED) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[Navigate] Navigation did not succeed (code=%d)",
      static_cast<int>(result.code));
    return BT::NodeStatus::FAILURE;
  }

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[Navigate] Navigation succeeded");
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus Navigate::onFailure(BT::ActionNodeErrorCode error)
{
  RCLCPP_ERROR(
    rclcpp::get_logger("behavior_controller"),
    "[Navigate] Action error: %s", toStr(error));
  return BT::NodeStatus::FAILURE;
}

void Navigate::say(const std::string & text)
{
  if (text.empty() || !ttsClient_) {
    return;
  }
  // Found by now at drive start, but not when a line is due at once.
  if (!ttsClient_->action_server_is_ready() &&
    !ttsClient_->wait_for_action_server(std::chrono::milliseconds(200)))
  {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[Navigate] text_to_speech is not there: not saying \"%s\"", text.c_str());
    return;
  }
  // As the TTS node says it: the visitor's title, volume and age group
  // (GetVisitorProfile).
  std::string title, age_group;
  double volume = 1.0;
  try {
    config().blackboard->get("visitor_title", title);
    config().blackboard->get("visitor_volume_scale", volume);
    config().blackboard->get("visitor_age_group", age_group);
  } catch (const std::exception &) {
    // Not set, or not of that type: neutral, the configured volume and voice.
  }
  dec_interfaces::action::TTS::Goal goal;
  goal.text = behavior_controller::fillTitle(behavior_controller::nextVariant(text), title);
  goal.volume_scale = static_cast<float>(volume);
  goal.age_group = age_group;
  RCLCPP_INFO(
    rclcpp::get_logger("behavior_controller"), "[Navigate] Saying \"%s\" on the way",
    goal.text.c_str());
  ttsClient_->async_send_goal(goal);
}

namespace behavior_controller
{
std::string DriveCommentary::update(
  double time, double distance, int recoveries, double x, double y, double yaw)
{
  if (!started_) {
    started_ = true;
    saidOnTheWay_ = false;
    start_ = time;
    lastProgress_ = time;
    lastSaid_ = time - minGap;
    bestDistance_ = distance;
    recoveries_ = 0;   // a drive starts without recoveries
    x_ = x;
    y_ = y;
    yaw_ = yaw;
  }
  // Coming 15 cm closer, or moving 10 cm or 10 degrees, is progress.
  constexpr double kCloser = 0.15;
  constexpr double kMoved = 0.10;
  constexpr double kTurned = 10.0 * M_PI / 180.0;
  const bool quiet = time - lastSaid_ >= minGap;

  if (recoveries > recoveries_) {
    recoveries_ = recoveries;
    lastProgress_ = time;   // the recovery is Nav2 at work, not Pepper stuck
    if (quiet) {
      lastSaid_ = time;
      return "recovery";
    }
  }
  if (distance > 0.0 && (bestDistance_ <= 0.0 || distance < bestDistance_ - kCloser)) {
    bestDistance_ = distance;
    lastProgress_ = time;
  }
  if (std::hypot(x - x_, y - y_) >= kMoved ||
    std::abs(std::remainder(yaw - yaw_, 2.0 * M_PI)) >= kTurned)
  {
    x_ = x;
    y_ = y;
    yaw_ = yaw;
    lastProgress_ = time;
  }
  if (time - lastProgress_ >= blockedAfter && quiet) {
    lastProgress_ = time;
    lastSaid_ = time;
    return "blocked";
  }
  if (!saidOnTheWay_ && time - start_ >= onTheWayAfter && distance >= onTheWayMinDistance &&
    quiet)
  {
    saidOnTheWay_ = true;
    lastSaid_ = time;
    return "on_the_way";
  }
  return "";
}
}  // namespace behavior_controller

//=============================================================================
// TurnTo
// Action: nav2_msgs::action::Spin
//
// Goal fields:
//   float32                     target_yaw      – relative, radians
//   builtin_interfaces/Duration time_allowance
//
// Result fields:
//   builtin_interfaces/Duration total_elapsed_time
//
// Feedback fields:
//   float32 angular_distance_traveled
//=============================================================================

double turnNeeded(double heading, double bearing, double within, bool rightSide)
{
  // Not worth a goal: less than the localization and Nav2's own precision.
  constexpr double kSmallestTurn = 3.0 * M_PI / 180.0;
  const double off = std::remainder(bearing - heading, 2.0 * M_PI);
  if (rightSide) {
    // The right arm reaches from just right of straight ahead to its side.
    constexpr double kNearest = 10.0 * M_PI / 180.0;
    constexpr double kInside = 5.0 * M_PI / 180.0;
    const double farthest = std::max(within, kNearest + 2.0 * kInside);
    if (off <= -kNearest && off >= -farthest) {
      return 0.0;
    }
    const double aim = off > -kNearest ? -kNearest - kInside : -farthest + kInside;
    const double turn = std::remainder(off - aim, 2.0 * M_PI);
    return std::abs(turn) < kSmallestTurn ? 0.0 : turn;
  }
  const double turn = std::abs(off) - std::max(0.0, within);
  return turn < kSmallestTurn ? 0.0 : std::copysign(turn, off);
}

BT::PortsList TurnTo::providedPorts()
{
  return {
    BT::InputPort<std::string>("action_name", "/spin", "Action server name"),
    BT::InputPort<double>("heading", "Heading to turn to, in the map (radians)"),
    BT::InputPort<double>("target_x", "Turn towards this point instead: map x (metres)"),
    BT::InputPort<double>("target_y", "Turn towards this point instead: map y (metres)"),
    BT::InputPort<double>(
      "within_deg", 0.0,
      "Stop turning once the direction is this far to the side of Pepper's heading (degrees)"),
    BT::InputPort<double>(
      "turn_deg", "Turn by this much instead, counter-clockwise positive (degrees)"),
    BT::InputPort<bool>(
      "right_side", false,
      "With within_deg: until the direction is on the right, 10 to within_deg degrees, for "
      "the right hand to point"),
  };
}

bool TurnTo::setGoal(Goal & goal)
{
  const auto logger = rclcpp::get_logger("behavior_controller");
  no_turn_needed_ = false;

  if (const auto by = getInput<double>("turn_deg")) {
    // 180 stays 180 (std::remainder would give -180: the same turn).
    double turn = std::fmod(by.value(), 360.0);
    if (turn > 180.0) {
      turn -= 360.0;
    } else if (turn < -180.0) {
      turn += 360.0;
    }
    turn *= M_PI / 180.0;
    if (std::abs(turn) < 3.0 * M_PI / 180.0) {
      no_turn_needed_ = true;
      return false;
    }
    goal.target_yaw = static_cast<float>(turn);
    goal.time_allowance = rclcpp::Duration::from_seconds(5.0 + std::abs(turn) / 0.075);
    RCLCPP_INFO(logger, "[TurnTo] Turning %+.0f deg", turn * 180.0 / M_PI);
    return true;
  }

  const auto heading = getInput<double>("heading");
  const auto target_x = getInput<double>("target_x");
  const auto target_y = getInput<double>("target_y");
  if (!heading && !(target_x && target_y)) {
    RCLCPP_ERROR(
      logger, "[TurnTo] Missing input port(s): heading, target_x and target_y, or turn_deg");
    return false;
  }

  geometry_msgs::msg::Transform pose;
  try {
    pose = tf_buffer_->lookupTransform("map", "base_footprint", tf2::TimePointZero).transform;
  } catch (const tf2::TransformException & e) {
    RCLCPP_ERROR(logger, "[TurnTo] Robot pose unknown: %s", e.what());
    return false;
  }
  const auto & q = pose.rotation;
  const double yaw =
    std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
  const double bearing = target_x && target_y ?
    std::atan2(
    target_y.value() - pose.translation.y, target_x.value() - pose.translation.x) :
    heading.value();
  const double within = getInput<double>("within_deg").value_or(0.0) * M_PI / 180.0;

  const double turn = turnNeeded(
    yaw, bearing, within, getInput<bool>("right_side").value_or(false));
  if (turn == 0.0) {
    no_turn_needed_ = true;
    return false;
  }
  goal.target_yaw = static_cast<float>(turn);
  // Enough at half of Nav2's slowest rotation (0.15 rad/s, nav2_params_*.yaml).
  goal.time_allowance = rclcpp::Duration::from_seconds(5.0 + std::abs(turn) / 0.075);

  RCLCPP_INFO(logger, "[TurnTo] Turning %+.0f deg", turn * 180.0 / M_PI);
  return true;
}

BT::NodeStatus TurnTo::onResultReceived(const WrappedResult & result)
{
  // RosActionNode sends aborted and cancelled goals to onFailure().
  return result.code == rclcpp_action::ResultCode::SUCCEEDED ?
         BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

BT::NodeStatus TurnTo::onFailure(BT::ActionNodeErrorCode error)
{
  if (error == BT::ActionNodeErrorCode::INVALID_GOAL && no_turn_needed_) {
    return BT::NodeStatus::SUCCESS;
  }
  RCLCPP_WARN(
    rclcpp::get_logger("behavior_controller"), "[TurnTo] Did not turn: %s", toStr(error));
  return BT::NodeStatus::FAILURE;
}

//=============================================================================
// SpeechRecognitionNode
// Action: dec_interfaces::action::SpeechRecognition
//
// Goal fields:
//   float32 wait          – seconds to wait for speech input
//
// Result fields:
//   string  transcription – recognised text
//
// Feedback fields:
//   string status – "waiting" | "speech" | "transcribing"
//=============================================================================

BT::PortsList SpeechRecognitionNode::providedPorts()
{
  return {
    BT::InputPort<std::string>("action_name", "/speech_recognition", "Action server name"),
    BT::InputPort<float>("wait", 2.0f, "Seconds to wait for speech input"),
    BT::OutputPort<std::string>("transcription", "Recognised speech text"),
    BT::OutputPort<std::string>(
      "status",
      "Feedback update from action server (waiting/speech/transcribing)"),
  };
}

bool SpeechRecognitionNode::setGoal(Goal & goal)
{
  auto wait = getInput<float>("wait");

  if (!wait) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "[SpeechRecognitionNode] Missing required input port 'wait'");
    return false;
  }

  goal.wait = wait.value();

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[SpeechRecognitionNode] Goal → wait=%.1fs", goal.wait);
  }
  return true;
}

BT::NodeStatus SpeechRecognitionNode::onFeedback(const std::shared_ptr<const Feedback> feedback)
{
  setOutput("status", feedback->status);

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[SpeechRecognitionNode] Feedback: %s", feedback->status.c_str());
  }
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus SpeechRecognitionNode::onResultReceived(const WrappedResult & result)
{
  if (result.result->transcription.empty()) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[SpeechRecognitionNode] Empty transcription received");
    return BT::NodeStatus::FAILURE;
  }

  setOutput("transcription", result.result->transcription);

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[SpeechRecognitionNode] Transcription: \"%s\"",
      result.result->transcription.c_str());
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus SpeechRecognitionNode::onFailure(BT::ActionNodeErrorCode error)
{
  RCLCPP_ERROR(
    rclcpp::get_logger("behavior_controller"),
    "[SpeechRecognitionNode] Action error: %s", toStr(error));
  return BT::NodeStatus::FAILURE;
}

//=============================================================================
// ConversationManagerNode
// Action: dec_interfaces::action::ConversationManager
//
// Goal fields:
//   string prompt    – natural-language input to the conversation manager
//
// Result fields:
//   bool   success
//   string response  – the generated reply
//
// Feedback fields:
//   string status    – "searching" | "generating"
//=============================================================================

BT::PortsList ConversationManagerNode::providedPorts()
{
  return {
    BT::InputPort<std::string>("action_name", "/conversation_manager", "Action server name"),
    BT::InputPort<std::string>("prompt", "", "Natural-language prompt to send"),
    BT::InputPort<int>(
      "visitor_count", "{visitor_count}", "Visitors Pepper is talking to (0 or none: unknown)"),
    BT::OutputPort<std::string>("response", "Full answer text from the LLM"),
    BT::OutputPort<std::string>(
      "intent",
      "Classified intent (ASK_EXHIBIT_QUESTION | NAVIGATION_REQUEST | STOP | …)"),
    BT::OutputPort<double>("confidence", "LLM confidence in the intent (0.0 – 1.0)"),
    BT::OutputPort<std::string>("status", "Feedback: searching | generating"),
  };
}

bool ConversationManagerNode::setGoal(Goal & goal)
{
  auto prompt = getInput<std::string>("prompt");

  if (!prompt || prompt.value().empty()) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "[ConversationManagerNode] Missing or empty 'prompt' input port");
    return false;
  }

  goal.prompt = prompt.value();
  goal.visitor_count = getInput<int>("visitor_count").value_or(0);

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[ConversationManagerNode] Goal → prompt=\"%s\"", goal.prompt.c_str());
  }
  return true;
}

BT::NodeStatus ConversationManagerNode::onFeedback(const std::shared_ptr<const Feedback> feedback)
{
  setOutput("status", feedback->status);

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[ConversationManagerNode] Feedback: %s", feedback->status.c_str());
  }
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus ConversationManagerNode::onResultReceived(const WrappedResult & result)
{
  setOutput("response", result.result->response);
  setOutput("intent", result.result->intent);
  setOutput("confidence", static_cast<double>(result.result->confidence));

  if (!result.result->success) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[ConversationManagerNode] Action failed");
    return BT::NodeStatus::FAILURE;
  }

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[ConversationManagerNode] Response=\"%s\" intent=%s confidence=%.2f",
      result.result->response.c_str(),
      result.result->intent.c_str(),
      result.result->confidence);
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus ConversationManagerNode::onFailure(BT::ActionNodeErrorCode error)
{
  RCLCPP_ERROR(
    rclcpp::get_logger("behavior_controller"),
    "[ConversationManagerNode] Action error: %s", toStr(error));
  return BT::NodeStatus::FAILURE;
}

//=============================================================================
// SpeechWithFeedbackNode
// Action: naoqi_bridge_msgs::action::SpeechWithFeedback
//
// Goal fields:
//   string say          – text to speak (supports \mrk=N\ bookmark syntax)
//
// Result fields:
//   bool success
//
// Feedback fields:
//   bool   started       – true once speech begins
//   int32  bookmark      – current bookmark ID (-1 if none)
//   string current_word  – word currently being spoken
//=============================================================================

BT::PortsList SpeechWithFeedbackNode::providedPorts()
{
  return {
    BT::InputPort<std::string>(
      "action_name", "/naoqi_driver/speech_with_feedback",
      "Action server name"),
    BT::InputPort<std::string>("say", "", "Text to speak (supports \\mrk=N\\ bookmarks)"),
    BT::InputPort<std::string>(
      "body_language_mode", "contextual",
      "contextual | random | disabled"),
    BT::OutputPort<bool>("started", "Feedback: true once speech begins"),
    BT::OutputPort<int>("bookmark", "Feedback: current bookmark ID (-1 if none)"),
    BT::OutputPort<std::string>("current_word", "Feedback: word currently being spoken"),
  };
}

bool SpeechWithFeedbackNode::setGoal(Goal & goal)
{
  auto say = getInput<std::string>("say");

  if (!say || say.value().empty()) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "[SpeechWithFeedbackNode] Missing or empty 'say' input port");
    return false;
  }

  goal.say = behavior_controller::nextVariant(say.value());

  auto mode = getInput<std::string>("body_language_mode");
  goal.body_language_mode = (mode && !mode.value().empty()) ? mode.value() : "contextual";

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[SpeechWithFeedbackNode] Goal → say=\"%s\" body_language_mode=\"%s\"",
      goal.say.c_str(), goal.body_language_mode.c_str());
  }
  return true;
}

BT::NodeStatus SpeechWithFeedbackNode::onFeedback(const std::shared_ptr<const Feedback> feedback)
{
  setOutput("started", feedback->started);
  setOutput("bookmark", static_cast<int>(feedback->bookmark));
  setOutput("current_word", feedback->current_word);

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[SpeechWithFeedbackNode] Feedback: started=%s bookmark=%d word=\"%s\"",
      feedback->started ? "true" : "false",
      feedback->bookmark,
      feedback->current_word.c_str());
  }
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus SpeechWithFeedbackNode::onResultReceived(const WrappedResult & result)
{
  if (!result.result->success) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[SpeechWithFeedbackNode] Speech action reported failure");
    return BT::NodeStatus::FAILURE;
  }

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[SpeechWithFeedbackNode] Speech completed successfully");
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus SpeechWithFeedbackNode::onFailure(BT::ActionNodeErrorCode error)
{
  RCLCPP_ERROR(
    rclcpp::get_logger("behavior_controller"),
    "[SpeechWithFeedbackNode] Action error: %s", toStr(error));
  return BT::NodeStatus::FAILURE;
}

//=============================================================================
// TTSNode
// Action: dec_interfaces::action::TTS
//
// Goal fields:
//   string text    – text to synthesise and speak
//
// Result fields:
//   bool   success
//   string message – "OK" on success, error description otherwise
//
// Feedback fields:
//   string status  – "queuing" | "speaking"
//=============================================================================

BT::PortsList TTSNode::providedPorts()
{
  return {
    BT::InputPort<std::string>("action_name", "/text_to_speech", "TTS action server name"),
    BT::InputPort<std::string>("text", "", "Text to synthesise and speak"),
    BT::InputPort<std::string>(
      "title", "{visitor_title}",
      "Said where the text has {title}; empty leaves it out (GetVisitorProfile)"),
    BT::InputPort<double>(
      "volume_scale", "{visitor_volume_scale}",
      "Volume relative to the configured one, 0 < scale <= 1 (GetVisitorProfile)"),
    BT::InputPort<std::string>(
      "age_group", "{visitor_age_group}",
      "child | adult | older: text_to_speech's voice settings for that age (GetVisitorProfile)"),
    BT::InputPort<std::string>(
      "language", "", "\"\" English, \"rw\" Kinyarwanda (Kokoro skips it)"),
    BT::OutputPort<std::string>("status", "Feedback: queuing | speaking"),
    BT::OutputPort<std::string>("message", "Result message from TTS server"),
  };
}

bool TTSNode::setGoal(Goal & goal)
{
  auto text = getInput<std::string>("text");

  if (!text || text.value().empty()) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "[TTSNode] Missing or empty 'text' input port");
    return false;
  }

  // Without a GetVisitorProfile (or its blackboard entries): no title, the
  // configured volume.
  goal.text = behavior_controller::fillTitle(
    behavior_controller::nextVariant(text.value()),
    getInput<std::string>("title").value_or(""));
  goal.volume_scale = static_cast<float>(getInput<double>("volume_scale").value_or(1.0));
  goal.age_group = getInput<std::string>("age_group").value_or("");
  goal.language = getInput<std::string>("language").value_or("");

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[TTSNode] Goal → text=\"%s\" volume_scale=%.2f age_group=\"%s\" language=\"%s\"",
      goal.text.c_str(), goal.volume_scale, goal.age_group.c_str(), goal.language.c_str());
  }
  return true;
}

BT::NodeStatus TTSNode::onFeedback(const std::shared_ptr<const Feedback> feedback)
{
  setOutput("status", feedback->status);

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[TTSNode] Feedback: %s", feedback->status.c_str());
  }
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus TTSNode::onResultReceived(const WrappedResult & result)
{
  setOutput("message", result.result->message);

  if (!result.result->success) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[TTSNode] TTS action failed: %s", result.result->message.c_str());
    return BT::NodeStatus::FAILURE;
  }

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[TTSNode] Speech complete");
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus TTSNode::onFailure(BT::ActionNodeErrorCode error)
{
  RCLCPP_ERROR(
    rclcpp::get_logger("behavior_controller"),
    "[TTSNode] Action error: %s", toStr(error));
  return BT::NodeStatus::FAILURE;
}

//=============================================================================
// SetOvertAttention
// Service: /overt_attention/set_enabled  (std_srvs::srv::SetBool)
//
// Enables or disables the overt attention system.
//   enabled = true  → attention system starts tracking faces / saliency
//   enabled = false → attention system stops and returns head to default pose
//=============================================================================

BT::PortsList SetOvertAttention::providedPorts()
{
  return {
    BT::InputPort<std::string>("service_name", "/overt_attention/set_enabled", "Service name"),
    BT::InputPort<bool>("enabled", true, "true = enable attention, false = disable"),
    BT::OutputPort<std::string>("message", "Response message from the service"),
  };
}

bool SetOvertAttention::setRequest(Request::SharedPtr & request)
{
  auto enabled = getInput<bool>("enabled");

  if (!enabled) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "[%s] Missing required input port 'enabled'", registrationName().c_str());
    return false;
  }

  request->data = enabled.value();

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[%s] Request → enabled=%s", registrationName().c_str(),
      request->data ? "true" : "false");
  }
  return true;
}

BT::NodeStatus SetOvertAttention::onResponseReceived(const Response::SharedPtr & response)
{
  setOutput("message", response->message);

  if (!response->success) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[%s] Service returned failure: %s", registrationName().c_str(),
      response->message.c_str());
    return BT::NodeStatus::FAILURE;
  }

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[%s] %s", registrationName().c_str(), response->message.c_str());
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus SetOvertAttention::onFailure(BT::ServiceNodeErrorCode error)
{
  RCLCPP_ERROR(
    rclcpp::get_logger("behavior_controller"),
    "[%s] Service error: %s", registrationName().c_str(), toStr(error));
  return BT::NodeStatus::FAILURE;
}

//=============================================================================
// SetBodyTurn
// Service: /overt_attention/set_base_turn_enabled  (std_srvs::srv::SetBool)
//
// Whether Pepper may turn its body to a visitor far to one side.
//=============================================================================

BT::PortsList SetBodyTurn::providedPorts()
{
  return {
    BT::InputPort<std::string>(
      "service_name", "/overt_attention/set_base_turn_enabled", "Service name"),
    BT::InputPort<bool>("enabled", true, "true = may turn the body, false = may not"),
    BT::OutputPort<std::string>("message", "Response message from the service"),
  };
}

//=============================================================================
// CheckFaceDetected
// Topic: /face_detection/data  (dec_interfaces::msg::FaceDetection)
//
// Blocks (returns RUNNING) until the face-detection condition is met, then
// returns SUCCESS. Runs indefinitely — never times out.
//
// Input ports:
//   bool require_mutual_gaze  – if true, succeed only when mutual gaze detected
//
// Output ports:
//   int    face_count   – number of faces in the latest message
//   bool   mutual_gaze  – true if any detected face has mutual gaze
//   string face_id      – label ID of the first detected face
//   double face_x       – centroid x of first face (pixels)
//   double face_y       – centroid y of first face (pixels)
//   double face_depth   – depth of first face (metres)
//=============================================================================

CheckFaceDetected::CheckFaceDetected(
  const std::string & name,
  const BT::NodeConfig & config,
  std::shared_ptr<rclcpp::Node> node)
: BT::StatefulActionNode(name, config), node_(node)
{
  sub_ = node_->create_subscription<dec_interfaces::msg::FaceDetection>(
    "/face_detection/data", 10, callbacks_.wrap<dec_interfaces::msg::FaceDetection>(
      [this](const dec_interfaces::msg::FaceDetection::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        latestMsg_ = msg;
      }));
}

BT::PortsList CheckFaceDetected::providedPorts()
{
  return {
    BT::InputPort<bool>("require_mutual_gaze", true, "Succeed only when mutual gaze is detected"),
    BT::OutputPort<int>("face_count", "Number of faces in the latest message"),
    BT::OutputPort<bool>("mutual_gaze", "True if any face has mutual gaze"),
    BT::OutputPort<std::string>("face_id", "Label ID of the first detected face"),
    BT::OutputPort<double>("face_x", "Centroid x of first face (pixels)"),
    BT::OutputPort<double>("face_y", "Centroid y of first face (pixels)"),
    BT::OutputPort<double>("face_depth", "Depth of first face (metres)"),
  };
}

// Shared evaluation logic used by both onStart and onRunning.
// Returns SUCCESS when conditions are met, RUNNING while still waiting.
BT::NodeStatus CheckFaceDetected::checkLatestMessage()
{
  dec_interfaces::msg::FaceDetection::SharedPtr msg;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    msg = latestMsg_;
  }

  if (!msg) {
    return BT::NodeStatus::RUNNING;
  }

  const int faceCount = static_cast<int>(msg->face_label_id.size());
  bool anyMutualGaze = false;
  for (bool g : msg->mutual_gaze) {
    anyMutualGaze = anyMutualGaze || g;
  }

  setOutput("face_count", faceCount);
  setOutput("mutual_gaze", anyMutualGaze);

  if (faceCount > 0) {
    setOutput("face_id", msg->face_label_id[0]);
    setOutput("face_x", static_cast<double>(msg->centroids[0].x));
    setOutput("face_y", static_cast<double>(msg->centroids[0].y));
    setOutput("face_depth", static_cast<double>(msg->centroids[0].z));
  }

  if (faceCount == 0) {
    return BT::NodeStatus::RUNNING;
  }

  const bool requireGaze = getInput<bool>("require_mutual_gaze").value_or(false);
  if (requireGaze && !anyMutualGaze) {
    if (ConfigManager::instance().isVerbose()) {
      RCLCPP_INFO(
        rclcpp::get_logger("behavior_controller"),
        "[CheckFaceDetected] %d face(s) detected, waiting for mutual gaze...", faceCount);
    }
    return BT::NodeStatus::RUNNING;
  }

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[CheckFaceDetected] SUCCESS – %d face(s), mutual_gaze=%s, id=%s depth=%.2fm",
      faceCount, anyMutualGaze ? "true" : "false",
      msg->face_label_id[0].c_str(),
      static_cast<double>(msg->centroids[0].z));
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus CheckFaceDetected::onStart()
{
  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[CheckFaceDetected] Started – waiting for face detection data...");
  }
  return checkLatestMessage();
}

BT::NodeStatus CheckFaceDetected::onRunning()
{
  return checkLatestMessage();
}

void CheckFaceDetected::onHalted()
{
  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[CheckFaceDetected] Halted");
  }
}

//=============================================================================
// ListenForSpeech
// Topic: /speech_event/text  (std_msgs::msg::String)
//
// Blocks (RUNNING) until a new transcription arrives AFTER this node started.
// Stale messages published before onStart() are ignored via the newTextAvailable_
// flag, which is cleared on each start.
//
// Output ports:
//   string transcription  – the recognised speech text
//=============================================================================

ListenForSpeech::ListenForSpeech(
  const std::string & name,
  const BT::NodeConfig & config,
  std::shared_ptr<rclcpp::Node> node)
: BT::StatefulActionNode(name, config), node_(node)
{
  sub_ = node_->create_subscription<std_msgs::msg::String>(
    "/speech_event/text", 10, callbacks_.wrap<std_msgs::msg::String>(
      [this](const std_msgs::msg::String::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        latestText_ = msg->data;
        newTextAvailable_ = true;
      }));
}

BT::PortsList ListenForSpeech::providedPorts()
{
  return {
    BT::OutputPort<std::string>("transcription", "Recognised speech text from /speech_event/text"),
  };
}

BT::NodeStatus ListenForSpeech::onStart()
{
  // Clear the flag so we only accept messages that arrive after this tick.
  std::lock_guard<std::mutex> lock(mutex_);
  newTextAvailable_ = false;

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[ListenForSpeech] Started – waiting for speech on /speech_event/text");
  }
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus ListenForSpeech::onRunning()
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (!newTextAvailable_) {
    return BT::NodeStatus::RUNNING;
  }

  setOutput("transcription", latestText_);
  newTextAvailable_ = false;

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[ListenForSpeech] Transcription received: \"%s\"", latestText_.c_str());
  }
  return BT::NodeStatus::SUCCESS;
}

void ListenForSpeech::onHalted()
{
  std::lock_guard<std::mutex> lock(mutex_);
  newTextAvailable_ = false;

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[ListenForSpeech] Halted");
  }
}

//=============================================================================
// IsVisitorDiscovered
// Topics: /face_detection/data      (dec_interfaces::msg::FaceDetection)
//         /person_detection/data    (dec_interfaces::msg::PersonDetection)
//
// Blocks (RUNNING) until someone is there: a face, within max_distance when
// that is set, or with include_persons also a person. FAILURE when the
// "timeout" port (seconds) expires first.
//=============================================================================

namespace
{
// A detection older than this shows nobody: its detector has stopped.
constexpr std::chrono::seconds kDetectionMaxAge{1};
}  // namespace

IsVisitorDiscovered::IsVisitorDiscovered(
  const std::string & name,
  const BT::NodeConfig & config,
  std::shared_ptr<rclcpp::Node> node)
: BT::StatefulActionNode(name, config), node_(node)
{
  sub_ = node_->create_subscription<dec_interfaces::msg::FaceDetection>(
    "/face_detection/data", 10, callbacks_.wrap<dec_interfaces::msg::FaceDetection>(
      [this](const dec_interfaces::msg::FaceDetection::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        latestMsg_ = msg;
        faceTime_ = std::chrono::steady_clock::now();
      }));
  personSub_ = node_->create_subscription<dec_interfaces::msg::PersonDetection>(
    "/person_detection/data", 10, callbacks_.wrap<dec_interfaces::msg::PersonDetection>(
      [this](const dec_interfaces::msg::PersonDetection::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        latestPersons_ = msg;
        personTime_ = std::chrono::steady_clock::now();
      }));
}

BT::PortsList IsVisitorDiscovered::providedPorts()
{
  return {
    BT::InputPort<double>("timeout", 30.0, "Discovery timeout in seconds"),
    BT::InputPort<double>(
      "max_distance", 0.0,
      "Only someone this close counts (m); 0 = no limit. A face without depth is "
      "measured by its box width"),
    BT::InputPort<bool>(
      "include_persons", false,
      "A person from person_detection counts too (with max_distance: by depth, else by box "
      "height)"),
    BT::InputPort<double>(
      "focal_length_px", 525.0, "Camera focal length in pixels, for the size estimate"),
    BT::InputPort<double>(
      "face_width_m", 0.31,
      "Face box width at focal_length_px (calibrated on Pepper: 82 px at 2 m)"),
    BT::InputPort<double>(
      "image_height_px", 480.0, "Height of person_detection's images (Pepper's front camera)"),
    BT::InputPort<double>(
      "close_body_height", 0.73,
      "With max_distance, a person without depth counts when its box is this share of the "
      "image height (0.73: about 1.5 m on Pepper's front camera)"),
  };
}

BT::NodeStatus IsVisitorDiscovered::onStart()
{
  const double timeout = getInput<double>("timeout").value_or(30.0);
  deadline_ = node_->now() + rclcpp::Duration::from_seconds(timeout);

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[IsVisitorDiscovered] Started – timeout=%.1fs, max_distance=%.1fm", timeout,
      getInput<double>("max_distance").value_or(0.0));
  }
  return onRunning();
}

bool IsVisitorDiscovered::someoneThere()
{
  const double maxDistance = getInput<double>("max_distance").value_or(0.0);
  const bool persons = getInput<bool>("include_persons").value_or(false);
  const double focal = getInput<double>("focal_length_px").value_or(525.0);
  const double faceWidth = getInput<double>("face_width_m").value_or(0.31);
  const double imageHeight = getInput<double>("image_height_px").value_or(480.0);
  const double closeHeight = getInput<double>("close_body_height").value_or(0.73);
  auto close = [maxDistance](double distance) {
      return maxDistance <= 0.0 || (distance > 0.0 && distance <= maxDistance);
    };

  std::lock_guard<std::mutex> lock(mutex_);
  const auto now = std::chrono::steady_clock::now();
  if (latestMsg_ && now - faceTime_ <= kDetectionMaxAge) {
    for (size_t i = 0; i < latestMsg_->face_label_id.size(); ++i) {
      if (close(behavior_controller::faceDistance(*latestMsg_, i, focal, faceWidth))) {
        return true;
      }
    }
  }
  if (persons && latestPersons_ && now - personTime_ <= kDetectionMaxAge) {
    for (size_t i = 0; i < latestPersons_->person_label_id.size(); ++i) {
      if (behavior_controller::personIsClose(
          *latestPersons_, i, maxDistance, imageHeight, closeHeight))
      {
        return true;
      }
    }
  }
  return false;
}

BT::NodeStatus IsVisitorDiscovered::onRunning()
{
  if (someoneThere()) {
    if (ConfigManager::instance().isVerbose()) {
      RCLCPP_INFO(rclcpp::get_logger("behavior_controller"), "[IsVisitorDiscovered] SUCCESS");
    }
    return BT::NodeStatus::SUCCESS;
  }
  if (node_->now() > deadline_) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[IsVisitorDiscovered] Timeout – no visitor detected");
    return BT::NodeStatus::FAILURE;
  }
  return BT::NodeStatus::RUNNING;
}

void IsVisitorDiscovered::onHalted()
{
  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[IsVisitorDiscovered] Halted");
  }
}

namespace behavior_controller
{
bool personIsClose(
  const dec_interfaces::msg::PersonDetection & persons, size_t i, double maxDistance,
  double imageHeightPx, double closeHeight)
{
  if (maxDistance <= 0.0) {
    return true;
  }
  const double depth = i < persons.centroids.size() ? persons.centroids[i].z : 0.0;
  if (depth > 0.0) {
    return depth <= maxDistance;
  }
  const double height = i < persons.height.size() ? persons.height[i] : 0.0;
  return imageHeightPx > 0.0 && height >= closeHeight * imageHeightPx;
}

double faceDistance(
  const dec_interfaces::msg::FaceDetection & faces, size_t i, double focalLengthPx,
  double faceWidthM)
{
  double distance = i < faces.centroids.size() ? faces.centroids[i].z : 0.0;
  if (distance <= 0.0 && i < faces.width.size() && faces.width[i] > 0.0f) {
    distance = focalLengthPx * faceWidthM / faces.width[i];
  }
  return std::max(0.0, distance);
}
}  // namespace behavior_controller

//=============================================================================
// IsMutualGazeDiscovered
// Topic: /face_detection/data  (dec_interfaces::msg::FaceDetection)
//
// Blocks (RUNNING) until mutual gaze is detected. Returns FAILURE on timeout.
//=============================================================================

IsMutualGazeDiscovered::IsMutualGazeDiscovered(
  const std::string & name,
  const BT::NodeConfig & config,
  std::shared_ptr<rclcpp::Node> node)
: BT::StatefulActionNode(name, config), node_(node)
{
  sub_ = node_->create_subscription<dec_interfaces::msg::FaceDetection>(
    "/face_detection/data", 10, callbacks_.wrap<dec_interfaces::msg::FaceDetection>(
      [this](const dec_interfaces::msg::FaceDetection::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        latestMsg_ = msg;
      }));
}

BT::PortsList IsMutualGazeDiscovered::providedPorts()
{
  return {
    BT::InputPort<double>("timeout", 10.0, "Overall timeout in seconds"),
    BT::InputPort<double>("min_duration", 0.5, "Seconds of continuous gaze required to succeed"),
    BT::InputPort<double>(
      "max_distance", 0.0,
      "Ignore faces farther than this (m); 0 = no limit. Without depth (Pepper's camera) "
      "the distance is estimated from the face box width"),
    BT::InputPort<double>(
      "focal_length_px", 525.0, "Camera focal length in pixels, for the size estimate"),
    BT::InputPort<double>(
      "face_width_m", 0.31,
      "Face box width at focal_length_px (calibrated on Pepper: 82 px at 2 m)"),
  };
}

BT::NodeStatus IsMutualGazeDiscovered::onStart()
{
  const double timeout = getInput<double>("timeout").value_or(10.0);
  deadline_ = node_->now() + rclcpp::Duration::from_seconds(timeout);
  gazeStart_ = rclcpp::Time(0, 0, RCL_ROS_TIME);    // zero = not currently gazing

  if (ConfigManager::instance().isVerbose()) {
    const double minDur = getInput<double>("min_duration").value_or(0.5);
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[IsMutualGazeDiscovered] Started – timeout=%.1fs, min_duration=%.2fs",
      timeout, minDur);
  }
  return onRunning();
}

BT::NodeStatus IsMutualGazeDiscovered::onRunning()
{
  if (node_->now() > deadline_) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[IsMutualGazeDiscovered] Timeout – sustained mutual gaze not established");
    return BT::NodeStatus::FAILURE;
  }

  dec_interfaces::msg::FaceDetection::SharedPtr msg;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    msg = latestMsg_;
  }

  if (!msg) {
    gazeStart_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
    return BT::NodeStatus::RUNNING;
  }

  const double maxDistance = getInput<double>("max_distance").value_or(0.0);
  const double focal = getInput<double>("focal_length_px").value_or(525.0);
  const double faceWidth = getInput<double>("face_width_m").value_or(0.31);
  bool anyMutualGaze = false;
  for (size_t i = 0; i < msg->mutual_gaze.size(); ++i) {
    if (!msg->mutual_gaze[i]) {
      continue;
    }
    // Depth when known, else focal * real width / box width; unknown (0): keep.
    if (maxDistance > 0.0 &&
      behavior_controller::faceDistance(*msg, i, focal, faceWidth) > maxDistance)
    {
      continue;  // eye contact from too far away to be the visitor
    }
    anyMutualGaze = true;
    break;
  }

  if (!anyMutualGaze) {
    // Gaze broke — reset the sustain timer
    gazeStart_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
    return BT::NodeStatus::RUNNING;
  }

  // Gaze is present — start timer if not already running
  const rclcpp::Time zero(0, 0, RCL_ROS_TIME);
  if (gazeStart_ == zero) {
    gazeStart_ = node_->now();
  }

  const double minDur = getInput<double>("min_duration").value_or(0.5);
  const double sustained = (node_->now() - gazeStart_).seconds();

  if (sustained >= minDur) {
    if (ConfigManager::instance().isVerbose()) {
      RCLCPP_INFO(
        rclcpp::get_logger("behavior_controller"),
        "[IsMutualGazeDiscovered] SUCCESS – mutual gaze sustained for %.2fs",
        sustained);
    }
    return BT::NodeStatus::SUCCESS;
  }

  return BT::NodeStatus::RUNNING;
}

void IsMutualGazeDiscovered::onHalted()
{
  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[IsMutualGazeDiscovered] Halted");
  }
}

//=============================================================================
// GetVisitorProfile
// Topics: /face_detection/data (dec_interfaces::msg::FaceDetection)
//         /face_detection/age_gender_results (dec_interfaces::msg::AgeGender)
//
// Sets {visitor_age_group}, {visitor_title} and {visitor_volume_scale} and
// the utility phrases' age variants on the root blackboard. Always SUCCESS.
//=============================================================================

namespace
{
const char kAgeGenderTopic[] = "/face_detection/age_gender_results";
}  // namespace

GetVisitorProfile::GetVisitorProfile(
  const std::string & name,
  const BT::NodeConfig & config,
  std::shared_ptr<rclcpp::Node> node)
: BT::StatefulActionNode(name, config), node_(node)
{
  faceSub_ = node_->create_subscription<dec_interfaces::msg::FaceDetection>(
    "/face_detection/data", 10, callbacks_.wrap<dec_interfaces::msg::FaceDetection>(
      [this](const dec_interfaces::msg::FaceDetection::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        latestFaces_ = msg;
      }));
  estimateSub_ = node_->create_subscription<dec_interfaces::msg::AgeGender>(
    kAgeGenderTopic, 10, callbacks_.wrap<dec_interfaces::msg::AgeGender>(
      [this](const dec_interfaces::msg::AgeGender::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        estimates_[msg->person_label_id] = *msg;
      }));
}

BT::PortsList GetVisitorProfile::providedPorts()
{
  return {
    BT::InputPort<double>(
      "timeout", 2.0, "Seconds to wait for the visitor's estimate before going on without"),
  };
}

BT::NodeStatus GetVisitorProfile::onStart()
{
  const double timeout = getInput<double>("timeout").value_or(2.0);
  deadline_ = node_->now() + rclcpp::Duration::from_seconds(timeout);
  // Nothing estimates (age_gender:=false): no waiting.
  if (node_->count_publishers(kAgeGenderTopic) == 0) {
    return finish();
  }
  return onRunning();
}

BT::NodeStatus GetVisitorProfile::onRunning()
{
  const auto & rules = ConfigManager::instance().getVisitorAdaptation();
  const uint32_t needed = rules.genderedAddress ?
    static_cast<uint32_t>(std::max(1, rules.titleMinEstimates)) : 1u;
  const auto estimate = visitorEstimate();
  if ((estimate && estimate->estimation_count >= needed) || node_->now() > deadline_) {
    return finish();
  }
  return BT::NodeStatus::RUNNING;
}

std::optional<dec_interfaces::msg::AgeGender> GetVisitorProfile::visitorEstimate()
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (!latestFaces_) {
    return std::nullopt;
  }
  const auto & faces = *latestFaces_;
  // Nearest by depth; without depth (Pepper's camera) the widest face box.
  auto distance = [&faces](size_t i) {
      const double depth = i < faces.centroids.size() ? faces.centroids[i].z : 0.0;
      if (depth > 0.0) {
        return depth;
      }
      const double width = i < faces.width.size() ? faces.width[i] : 0.0;
      return width > 0.0 ? 1000.0 / width : std::numeric_limits<double>::max();
    };
  std::optional<size_t> best;
  bool bestGaze = false;
  for (size_t i = 0; i < faces.face_label_id.size(); ++i) {
    const bool gaze = i < faces.mutual_gaze.size() && faces.mutual_gaze[i];
    if (!best || (gaze && !bestGaze) || (gaze == bestGaze && distance(i) < distance(*best))) {
      best = i;
      bestGaze = gaze;
    }
  }
  if (!best) {
    return std::nullopt;
  }
  auto it = estimates_.find(faces.face_label_id[*best]);
  if (it == estimates_.end()) {
    return std::nullopt;
  }
  return it->second;
}

BT::NodeStatus GetVisitorProfile::finish()
{
  const auto estimate = visitorEstimate();
  std::unordered_map<std::string, std::string> phrases;
  try {
    phrases = KnowledgeManager::instance().getUtilityPhrases();
    // The culture knowledge base's phrases (phrase_preamble_english, ...)
    // take age variants too.
    for (const auto & [key, value] : KnowledgeManager::instance().getCultureValues()) {
      if (key.rfind("phrase_", 0) == 0) {
        phrases.emplace(key, value);
      }
    }
  } catch (const std::exception &) {
    // No knowledge base (unit tests): no titles, no variants.
  }
  // The culture knowledge base's titles; English ones if it has none.
  auto phrase = [&phrases](const std::string & id, const std::string & fallback) {
      auto it = phrases.find(id);
      return it != phrases.end() && !it->second.empty() ? it->second : fallback;
    };
  const auto profile = behavior_controller::visitorProfile(
    estimate, ConfigManager::instance().getVisitorAdaptation(), phrase("title_male", "sir"),
    phrase("title_female", "madam"));

  // The visitors in front of Pepper, within 3 m: one, or a group.
  constexpr double kGroupDistance = 3.0;
  int count = 1;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (latestFaces_) {
      count = std::max(1, behavior_controller::visitorCount(*latestFaces_, kGroupDistance));
    }
  }
  const std::string title = behavior_controller::addressTitle(
    profile.title, profile.ageGroup, count,
    ConfigManager::instance().getCulturalNorms().formalTitle, phrase("title_neutral", ""),
    phrase("title_neutral_group", ""));

  auto root = config().blackboard->rootBlackboard();
  root->set<std::string>("visitor_age_group", profile.ageGroup);
  root->set<std::string>("visitor_title", title);
  root->set<double>("visitor_volume_scale", profile.volumeScale);
  root->set<int>("visitor_count", count);
  // A group hears a phrase's _group variant, one visitor its age group's.
  for (const auto & [id, text] : phrases) {
    const bool variant = std::regex_search(id, std::regex("_(child|adult|older|group)$"));
    if (variant) {
      continue;
    }
    auto group = phrases.find(id + "_group");
    root->set<std::string>(
      id, count > 1 && group != phrases.end() ? group->second :
      behavior_controller::phraseForAgeGroup(phrases, id, profile.ageGroup));
  }

  RCLCPP_INFO(
    rclcpp::get_logger("behavior_controller"),
    "[GetVisitorProfile] %s: age group '%s', %d visitor(s), title '%s', volume %.2f",
    estimate ? ("person " + estimate->person_label_id + ", " +
    std::to_string(estimate->estimation_count) + " estimate(s)").c_str() : "no estimate",
    profile.ageGroup.c_str(), count, title.c_str(), profile.volumeScale);
  return BT::NodeStatus::SUCCESS;
}

//=============================================================================
// GetVisitorResponse
// Topic: /speech_event/text  (std_msgs::msg::String)
//
// Blocks (RUNNING) until a new transcription arrives after this node started.
// Returns FAILURE when the "timeout" port (seconds) expires without speech.
// Writes the recognised text to the "visitor_response" output port.
//=============================================================================

GetVisitorResponse::GetVisitorResponse(
  const std::string & name,
  const BT::NodeConfig & config,
  std::shared_ptr<rclcpp::Node> node)
: BT::StatefulActionNode(name, config), node_(node)
{
  sub_ = node_->create_subscription<std_msgs::msg::String>(
    "/speech_event/text", 10, callbacks_.wrap<std_msgs::msg::String>(
      [this](const std_msgs::msg::String::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        latestText_ = msg->data;
        newTextAvailable_ = true;
      }));
}

BT::PortsList GetVisitorResponse::providedPorts()
{
  return {
    BT::InputPort<double>("timeout", 10.0, "Response timeout in seconds"),
    BT::OutputPort<std::string>("visitor_response", "Recognised visitor utterance"),
  };
}

BT::NodeStatus GetVisitorResponse::onStart()
{
  const double timeout = getInput<double>("timeout").value_or(10.0);
  deadline_ = node_->now() + rclcpp::Duration::from_seconds(timeout);

  {
    std::lock_guard<std::mutex> lock(mutex_);
    newTextAvailable_ = false;
  }

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[GetVisitorResponse] Started – timeout=%.1fs", timeout);
  }
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus GetVisitorResponse::onRunning()
{
  if (node_->now() > deadline_) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[GetVisitorResponse] Timeout – no speech received");
    return BT::NodeStatus::FAILURE;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  if (!newTextAvailable_) {
    return BT::NodeStatus::RUNNING;
  }

  setOutput("visitor_response", latestText_);
  newTextAvailable_ = false;

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[GetVisitorResponse] Received: \"%s\"", latestText_.c_str());
  }
  return BT::NodeStatus::SUCCESS;
}

void GetVisitorResponse::onHalted()
{
  std::lock_guard<std::mutex> lock(mutex_);
  newTextAvailable_ = false;

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[GetVisitorResponse] Halted");
  }
}

//=============================================================================
// SetSpeechListening
// Service: /speech_event/set_enabled  (std_srvs::srv::SetBool)
//
// Enables or disables the speech recognition mic.
//   enabled = true  → mic active, transcription resumes
//   enabled = false → mic muted, no transcription during TTS
//=============================================================================

BT::PortsList SetSpeechListening::providedPorts()
{
  return {
    BT::InputPort<std::string>("service_name", "/speech_event/set_enabled", "Service name"),
    BT::InputPort<bool>("enabled", true, "true = listen, false = mute"),
    BT::OutputPort<std::string>("message", "Response message from the service"),
  };
}

bool SetSpeechListening::setRequest(Request::SharedPtr & request)
{
  auto enabled = getInput<bool>("enabled");

  if (!enabled) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "[SetSpeechListening] Missing required input port 'enabled'");
    return false;
  }

  request->data = enabled.value();

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[SetSpeechListening] Request → enabled=%s",
      request->data ? "true" : "false");
  }
  return true;
}

BT::NodeStatus SetSpeechListening::onResponseReceived(const Response::SharedPtr & response)
{
  setOutput("message", response->message);

  if (!response->success) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[SetSpeechListening] Service returned failure: %s", response->message.c_str());
    return BT::NodeStatus::FAILURE;
  }

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[SetSpeechListening] %s", response->message.c_str());
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus SetSpeechListening::onFailure(BT::ServiceNodeErrorCode error)
{
  RCLCPP_ERROR(
    rclcpp::get_logger("behavior_controller"),
    "[SetSpeechListening] Service error: %s", toStr(error));
  return BT::NodeStatus::FAILURE;
}

//=============================================================================
// RetrieveListOfExhibits
// SyncActionNode — reads KnowledgeManager tour spec, writes location ID queue
// to the blackboard via the "exhibit_list" output port.
//=============================================================================

BT::PortsList RetrieveListOfExhibits::providedPorts()
{
  return {
    BT::OutputPort<std::vector<std::string>>(
      "exhibit_list",
      "Ordered list of location IDs from KnowledgeManager"),
  };
}

BT::NodeStatus RetrieveListOfExhibits::tick()
{
  TourSpec spec = KnowledgeManager::instance().getTourSpecification();

  if (spec.locationIds.empty()) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "[RetrieveListOfExhibits] Tour specification has no locations");
    return BT::NodeStatus::FAILURE;
  }

  setOutput("exhibit_list", spec.locationIds);

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[RetrieveListOfExhibits] Loaded %zu exhibit(s): %s",
      spec.locationIds.size(), spec.locationIds.front().c_str());
  }
  return BT::NodeStatus::SUCCESS;
}

//=============================================================================
// IsListWithExhibit
// Condition — returns SUCCESS if exhibit_queue is non-empty, FAILURE if empty.
//=============================================================================

BT::PortsList IsListWithExhibit::providedPorts()
{
  return {
    BT::InputPort<std::vector<std::string>>(
      "exhibit_list", "{exhibit_queue}",
      "Queue of remaining location IDs"),
    BT::InputPort<unsigned>("min_count", 1, "SUCCESS only with at least this many left"),
  };
}

BT::NodeStatus IsListWithExhibit::tick()
{
  auto queue = getInput<std::vector<std::string>>("exhibit_list");
  const unsigned minCount = std::max(1u, getInput<unsigned>("min_count").value_or(1));
  if (!queue || queue->size() < minCount) {
    return BT::NodeStatus::FAILURE;
  }
  return BT::NodeStatus::SUCCESS;
}

//=============================================================================
// SelectExhibit
// SyncActionNode — reads the front location ID from exhibit_queue, looks up
// its LocationInfo, and writes 8 blackboard keys for navigation and presentation.
//=============================================================================

BT::PortsList SelectExhibit::providedPorts()
{
  return {
    BT::InputPort<std::vector<std::string>>(
      "exhibit_list", "{exhibit_queue}",
      "Queue of remaining location IDs"),
    BT::InputPort<std::string>(
      "age_group", "{visitor_age_group}",
      "child | older: the stop's messages for that age, when it has them (GetVisitorProfile)"),
    BT::OutputPort<std::string>("exhibit_speech", "Gesture message (gesture_message_english)"),
    BT::OutputPort<std::string>(
      "exhibit_closing_speech",
      "Said after pointing, facing the visitor (closing_message_english; empty when absent)"),
    BT::OutputPort<double>("exhibit_goal_x", "Navigation goal x (metres)"),
    BT::OutputPort<double>("exhibit_goal_y", "Navigation goal y (metres)"),
    BT::OutputPort<double>("exhibit_goal_theta", "Navigation goal heading (radians)"),
    BT::OutputPort<double>("exhibit_location_x", "Gesture target x (metres)"),
    BT::OutputPort<double>("exhibit_location_y", "Gesture target y (metres)"),
    BT::OutputPort<double>("exhibit_location_z", "Gesture target z (metres)"),
    BT::OutputPort<bool>(
      "exhibit_bow_respect",
      "The stop's cultural_knowledge has BowExtentRespect: bow to show respect"),
    BT::OutputPort<std::string>(
      "exhibit_name", "The stop's robot_location_description, for the tablet"),
    BT::OutputPort<std::string>(
      "exhibit_image", "The stop's image for the tablet (empty when it has none)"),
    BT::OutputPort<std::string>(
      "exhibit_second_speech",
      "Said after the closing message, about the stop's second project "
      "(second_message_english; empty when absent)"),
    BT::OutputPort<std::string>(
      "exhibit_second_image",
      "The tablet's picture while the second part is said (second_image; empty when absent)"),
    BT::OutputPort<std::string>(
      "exhibit_bridge_speech",
      "Said while driving to the stop (bridge_message_english; empty when absent)"),
    BT::OutputPort<bool>(
      "exhibit_point",
      "Turn to the exhibit and point at it (point_at_exhibit; true when absent)"),
  };
}

BT::NodeStatus SelectExhibit::tick()
{
  auto queue = getInput<std::vector<std::string>>("exhibit_list");
  if (!queue || queue->empty()) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "[SelectExhibit] exhibit_queue is empty");
    return BT::NodeStatus::FAILURE;
  }

  const std::string locationId = queue->front();
  LocationInfo info = KnowledgeManager::instance().getLocationInfo(locationId);

  // A child or an older visitor hears the stop's messages for their age,
  // where it has them.
  const std::string age = getInput<std::string>("age_group").value_or("");
  auto forAge = [&age](const std::map<std::string, std::string> & byAge,
      const std::string & message) {
      auto it = byAge.find(age);
      return it != byAge.end() ? it->second : message;
    };
  setOutput("exhibit_speech", forAge(info.gestureMessageByAge, info.gestureMessage));
  setOutput("exhibit_closing_speech", forAge(info.closingMessageByAge, info.closingMessage));
  setOutput("exhibit_name", info.description);
  setOutput("exhibit_image", info.image);
  setOutput("exhibit_second_speech", forAge(info.secondMessageByAge, info.secondMessage));
  setOutput("exhibit_second_image", info.secondImage);
  setOutput("exhibit_bridge_speech", forAge(info.bridgeMessageByAge, info.bridgeMessage));
  setOutput("exhibit_point", info.pointAtExhibit);
  setOutput("exhibit_goal_x", info.robotPose.x);
  setOutput("exhibit_goal_y", info.robotPose.y);
  // The knowledge base gives the heading in degrees; Navigate takes radians.
  setOutput("exhibit_goal_theta", info.robotPose.theta * M_PI / 180.0);
  setOutput("exhibit_location_x", info.gestureTarget.x);
  setOutput("exhibit_location_y", info.gestureTarget.y);
  setOutput("exhibit_location_z", info.gestureTarget.z);
  setOutput(
    "exhibit_bow_respect",
    std::find(
      info.culturalKnowledge.begin(), info.culturalKnowledge.end(),
      "BowExtentRespect") != info.culturalKnowledge.end());

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[SelectExhibit] Selected '%s' → goal=(%.2f, %.2f, %.2f) "
      "target=(%.2f, %.2f, %.2f)",
      locationId.c_str(),
      info.robotPose.x, info.robotPose.y, info.robotPose.theta,
      info.gestureTarget.x, info.gestureTarget.y, info.gestureTarget.z);
  }
  return BT::NodeStatus::SUCCESS;
}

//=============================================================================
// PopExhibitFromList
// SyncActionNode — removes the front entry from exhibit_queue. Always SUCCESS.
//=============================================================================

BT::PortsList PopExhibitFromList::providedPorts()
{
  return {
    BT::InputPort<std::vector<std::string>>(
      "exhibit_list", "{exhibit_queue}",
      "Queue to pop from"),
    BT::OutputPort<int>("remaining_count", "Number of exhibits remaining after pop"),
  };
}

BT::NodeStatus PopExhibitFromList::tick()
{
  auto queue = getInput<std::vector<std::string>>("exhibit_list");
  if (!queue || queue->empty()) {
    setOutput("remaining_count", 0);
    return BT::NodeStatus::SUCCESS;
  }

  // Resolve the actual blackboard key from the port mapping so we write
  // back to the same key regardless of what the XML binds exhibit_list to.
  std::string bb_key = config().input_ports.at("exhibit_list");
  if (bb_key.size() >= 2 && bb_key.front() == '{' && bb_key.back() == '}') {
    bb_key = bb_key.substr(1, bb_key.size() - 2);
  }

  const std::string popped = queue->front();
  queue->erase(queue->begin());
  config().blackboard->set(bb_key, *queue);
  setOutput("remaining_count", static_cast<int>(queue->size()));

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[PopExhibitFromList] Popped '%s', %zu exhibit(s) remaining",
      popped.c_str(), queue->size());
  }
  return BT::NodeStatus::SUCCESS;
}

//=============================================================================
// LogEvent
// SyncActionNode — logs a message at the requested level. Always SUCCESS.
//=============================================================================

BT::PortsList LogEvent::providedPorts()
{
  return {
    BT::InputPort<std::string>("level", "info", "Log level: debug | info | warn | error"),
    BT::InputPort<std::string>("message", "Message to log"),
  };
}

BT::NodeStatus LogEvent::tick()
{
  auto level = getInput<std::string>("level");
  auto message = getInput<std::string>("message");

  const std::string msg = message ? message.value() : "(no message)";
  const std::string lvl = level ? level.value() : "info";

  auto logger = rclcpp::get_logger("behavior_controller");
  if (lvl == "debug") {
    RCLCPP_DEBUG(logger, "[LogEvent] %s", msg.c_str());
  } else if (lvl == "warn") {
    RCLCPP_WARN(logger, "[LogEvent] %s", msg.c_str());
  } else if (lvl == "error") {RCLCPP_ERROR(logger, "[LogEvent] %s", msg.c_str());} else {
    RCLCPP_INFO(logger, "[LogEvent] %s", msg.c_str());
  }

  return BT::NodeStatus::SUCCESS;
}

//=============================================================================
// SetBlackboardValue
// SyncActionNode — writes a string value to an arbitrary blackboard key.
//=============================================================================

BT::PortsList SetBlackboardValue::providedPorts()
{
  return {
    BT::InputPort<std::string>("key", "Blackboard key to write"),
    BT::InputPort<std::string>("value", "Value to store"),
  };
}

BT::NodeStatus SetBlackboardValue::tick()
{
  auto key = getInput<std::string>("key");
  auto value = getInput<std::string>("value");

  if (!key) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "[SetBlackboardValue] Missing required port 'key'");
    return BT::NodeStatus::FAILURE;
  }

  config().blackboard->set(key.value(), value ? value.value() : std::string{});

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[SetBlackboardValue] %s = \"%s\"",
      key.value().c_str(), value ? value.value().c_str() : "");
  }
  return BT::NodeStatus::SUCCESS;
}

//=============================================================================
// CheckBlackboard
// Condition — compares a blackboard string value to an expected string.
//=============================================================================

BT::PortsList CheckBlackboard::providedPorts()
{
  return {
    BT::InputPort<std::string>("key", "Blackboard key to read"),
    BT::InputPort<std::string>("expected", "Expected value"),
  };
}

BT::NodeStatus CheckBlackboard::tick()
{
  auto key = getInput<std::string>("key");
  auto expected = getInput<std::string>("expected");

  if (!key || !expected) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "[CheckBlackboard] Missing required port(s)");
    return BT::NodeStatus::FAILURE;
  }

  std::string actual;
  if (!config().blackboard->get(key.value(), actual)) {
    return BT::NodeStatus::FAILURE;
  }
  return (actual == expected.value()) ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

//=============================================================================
// IsVisitorResponseYes
// Action: dec_interfaces::action::ConversationManager
//
// Sends the raw ASR utterance as the prompt. The system prompt classifies
// AFFIRMATIVE utterances with answer="yes" and NEGATIVE with answer="no".
// generate_response() returns parsed["answer"], so we check response == "yes".
//=============================================================================

BT::PortsList IsVisitorResponseYes::providedPorts()
{
  return {
    BT::InputPort<std::string>("action_name", "/conversation_manager", "Action server name"),
    BT::InputPort<std::string>(
      "visitor_response", "{visitor_response}",
      "Raw ASR utterance written by GetVisitorResponse"),
    BT::OutputPort<std::string>(
      "answer", "{visitor_answer}",
      "The classified answer, lowercase: yes, no, anything else (unclear), or empty"),
  };
}

namespace behavior_controller
{
std::string classifyVisitorAnswer(const std::string & intent, const std::string & response)
{
  if (intent == "AFFIRMATIVE") {
    return "yes";
  }
  if (intent == "NEGATIVE") {
    return "no";
  }
  if (intent.empty() || intent == "UNKNOWN") {
    std::string reply = TextUtils::toLowerCase(response);
    reply.erase(0, reply.find_first_not_of(" \t\n.!"));
    reply.erase(reply.find_last_not_of(" \t\n.!") + 1);
    if (reply == "yes" || reply == "no") {
      return reply;
    }
  }
  return "unclear";
}

std::string plainVisitorAnswer(const std::string & utterance)
{
  // " lower case words ", with punctuation gone and apostrophes dropped.
  std::string text = TextUtils::toLowerCase(utterance);
  for (size_t at; (at = text.find("\u2019")) != std::string::npos; ) {
    text.erase(at, std::string("\u2019").size());
  }
  std::string words = " ";
  for (const unsigned char c : text) {
    if (std::isalnum(c)) {
      words += static_cast<char>(c);
    } else if (c != '\'' && words.back() != ' ') {
      words += ' ';
    }
  }
  if (words.back() != ' ') {
    words += ' ';
  }
  auto has = [&words](const std::string & phrase) {
      return words.find(" " + phrase + " ") != std::string::npos;
    };
  auto has_any = [&has](const std::vector<std::string> & phrases) {
      return std::any_of(phrases.begin(), phrases.end(), has);
    };

  // Overheard talk, or neither a yes nor a no.
  constexpr int kMaxWords = 8;
  if (std::count(words.begin(), words.end(), ' ') - 1 > kMaxWords ||
    has_any({"dont know", "not sure", "no idea", "no problem", "dont mind"}))
  {
    return "unclear";
  }
  if (words == " why not ") {
    return "yes";
  }
  const bool no = has_any(
    {"no", "nope", "nah", "not", "never", "dont", "wont", "maybe later", "another time",
      "some other time"});

  for (bool filler = true; filler; ) {
    filler = false;
    for (const std::string word : {" um ", " uh ", " oh ", " ah ", " hmm ", " well ", " so "}) {
      if (words.rfind(word, 0) == 0) {
        words.erase(0, word.size() - 1);
        filler = true;
      }
    }
  }
  bool yes = false;
  for (const std::string start : {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "of course",
      "absolutely", "definitely", "certainly", "please", "lets go", "id love", "id like",
      "i would love", "i would like", "sounds good"})
  {
    yes = yes || words.rfind(" " + start + " ", 0) == 0;
  }
  if (yes == no) {
    return "unclear";
  }
  return yes ? "yes" : "no";
}

VisitorProfile visitorProfile(
  const std::optional<dec_interfaces::msg::AgeGender> & estimate,
  const VisitorAdaptation & rules, const std::string & titleMale,
  const std::string & titleFemale)
{
  VisitorProfile profile;
  if (!estimate || estimate->estimation_count == 0) {
    return profile;
  }
  if (estimate->age < rules.childMaxAge) {
    profile.ageGroup = "child";
  } else if (estimate->age >= rules.olderMinAge) {
    profile.ageGroup = "older";
  } else {
    profile.ageGroup = "adult";
  }
  if (profile.ageGroup == "older") {
    profile.volumeScale = rules.olderVolumeScale;
  }
  const bool sure = estimate->estimation_count >=
    static_cast<uint32_t>(std::max(1, rules.titleMinEstimates)) &&
    estimate->gender_confidence >= rules.titleMinConfidence;
  if (rules.genderedAddress && profile.ageGroup != "child" && sure) {
    if (estimate->gender == "male") {
      profile.title = titleMale;
    } else if (estimate->gender == "female") {
      profile.title = titleFemale;
    }
  }
  return profile;
}

std::vector<std::string> phraseVariants(const std::string & text)
{
  std::vector<std::string> out;
  const std::string separator = kVariantSeparator;
  size_t start = 0;
  while (true) {
    const size_t at = text.find(separator, start);
    const std::string part = TextUtils::trim(
      text.substr(start, at == std::string::npos ? std::string::npos : at - start));
    if (!part.empty()) {
      out.push_back(part);
    }
    if (at == std::string::npos) {
      break;
    }
    start = at + separator.size();
  }
  if (out.empty()) {
    out.push_back(text);
  }
  return out;
}

namespace
{
std::mutex variantMutex;
std::map<std::string, size_t> variantNext;   // phrase -> its next wording
}  // namespace

std::string nextVariant(const std::string & text)
{
  if (text.find(kVariantSeparator) == std::string::npos) {
    return text;
  }
  const std::vector<std::string> variants = phraseVariants(text);
  std::lock_guard<std::mutex> lock(variantMutex);
  size_t & next = variantNext[text];
  const std::string out = variants[next % variants.size()];
  ++next;
  return out;
}

void resetVariants()
{
  std::lock_guard<std::mutex> lock(variantMutex);
  variantNext.clear();
}

std::string fillTitle(const std::string & text, const std::string & title)
{
  static const std::string kPlaceholder = "{title}";
  std::string out = text;
  for (size_t at = out.find(kPlaceholder); at != std::string::npos;
    at = out.find(kPlaceholder, at))
  {
    if (!title.empty()) {
      out.replace(at, kPlaceholder.size(), title);
      at += title.size();
      continue;
    }
    size_t start = at;
    if (start >= 2 && out.compare(start - 2, 2, ", ") == 0) {
      start -= 2;
    } else if (start >= 1 && out[start - 1] == ' ') {
      start -= 1;
    }
    out.erase(start, at + kPlaceholder.size() - start);
    at = start;
  }
  return out;
}

int visitorCount(const dec_interfaces::msg::FaceDetection & faces, double maxDistance)
{
  int count = 0;
  for (size_t i = 0; i < faces.face_label_id.size(); ++i) {
    const double distance = faceDistance(faces, i, 525.0, 0.31);
    if (distance <= 0.0 || distance <= maxDistance) {
      ++count;
    }
  }
  return count;
}

std::string addressTitle(
  const std::string & gendered, const std::string & ageGroup, int count, bool formal,
  const std::string & neutral, const std::string & neutralGroup)
{
  if (count > 1) {
    return formal ? neutralGroup : "";
  }
  if (!gendered.empty()) {
    return gendered;
  }
  return formal && ageGroup != "child" ? neutral : "";
}

std::string phraseForAgeGroup(
  const std::unordered_map<std::string, std::string> & phrases, const std::string & phraseId,
  const std::string & ageGroup)
{
  if (!ageGroup.empty()) {
    auto variant = phrases.find(phraseId + "_" + ageGroup);
    if (variant != phrases.end()) {
      return variant->second;
    }
  }
  auto it = phrases.find(phraseId);
  return it != phrases.end() ? it->second : std::string();
}

namespace
{
/// " lower case words ", punctuation gone, apostrophes dropped ("that's"
/// becomes "thats"), as plainVisitorAnswer() reads an utterance.
std::string spokenWords(const std::string & utterance)
{
  std::string text = TextUtils::toLowerCase(utterance);
  for (size_t at; (at = text.find("\u2019")) != std::string::npos; ) {
    text.erase(at, std::string("\u2019").size());
  }
  std::string words = " ";
  for (const unsigned char c : text) {
    if (std::isalnum(c)) {
      words += static_cast<char>(c);
    } else if (c != '\'' && words.back() != ' ') {
      words += ' ';
    }
  }
  if (words.back() != ' ') {
    words += ' ';
  }
  return words;
}
}  // namespace

std::string tourRequest(const std::string & utterance)
{
  const std::string words = spokenWords(utterance);
  const auto count = std::count(words.begin(), words.end(), ' ') - 1;
  if (count <= 0) {
    return "continue";   // nothing heard: go on
  }
  // A longer sentence is a question or a remark for conversation_manager,
  // even when it holds "go" or "next" ("Where do I have to go next?").
  constexpr int kMaxWords = 6;
  if (count > kMaxWords) {
    return "question";
  }
  auto has_any = [&words](const std::vector<std::string> & phrases) {
      return std::any_of(
        phrases.begin(), phrases.end(), [&words](const std::string & phrase) {
          return words.find(" " + phrase + " ") != std::string::npos;
        });
    };
  if (has_any({"dont stop", "keep going", "go on", "carry on"})) {
    return "continue";
  }
  if (has_any({"repeat", "again", "pardon", "come again", "what did you say"})) {
    return "repeat";
  }
  if (utterance.find('?') != std::string::npos) {
    return "question";
  }
  if (has_any(
      {"stop", "enough", "thats enough", "end the tour", "finish the tour",
        "i have to go", "i need to go", "i must go", "i have to leave", "i need to leave",
        "im done", "i am done", "no more"}))
  {
    return "stop";
  }
  if (has_any({"skip"})) {
    return "skip";
  }
  // "No, thank you", "thanks": a thank you, and on to the next stop
  if (has_any({"thank you", "thanks", "thank", "murakoze"})) {
    return "thanks";
  }
  if (has_any(
      {"move on", "continue", "lets go", "lets move", "next", "nothing",
        "no questions", "no question"}))
  {
    return "continue";
  }
  const std::string plain = plainVisitorAnswer(utterance);
  constexpr int kMaxBareWords = 3;
  if (count <= kMaxBareWords && plain == "no") {
    return "continue";
  }
  if (count <= kMaxBareWords && plain == "yes") {
    return "yes";
  }
  return "question";
}

std::optional<int> batteryPercent(const diagnostic_msgs::msg::DiagnosticArray & diagnostics)
{
  for (const auto & status : diagnostics.status) {
    if (status.name != "naoqi_driver_battery:Status" && status.hardware_id != "battery") {
      continue;
    }
    for (const auto & value : status.values) {
      if (value.key != "Percentage") {
        continue;
      }
      try {
        return std::stoi(value.value);
      } catch (const std::exception &) {
        return std::nullopt;
      }
    }
  }
  return std::nullopt;
}

const char kTourRecordHeader[] =
  "start,duration_s,outcome,exhibits_shown,exhibits_skipped,exhibits_failed,questions";

std::string tourRecordLine(const TourRecord & record)
{
  const std::time_t start = static_cast<std::time_t>(record.start);
  std::tm local{};
  localtime_r(&start, &local);
  char when[32];
  std::strftime(when, sizeof(when), "%Y-%m-%dT%H:%M:%S", &local);
  std::ostringstream line;
  line << when << ',' << std::lround(record.duration) << ',' << record.outcome << ',' <<
    record.exhibitsShown << ',' << record.exhibitsSkipped << ',' << record.exhibitsFailed <<
    ',' << record.questions;
  return line.str();
}

bool appendTourRecord(
  const std::string & directory, const TourRecord & record, std::string & error)
{
  std::string dir = directory;
  if (!dir.empty() && dir[0] == '~') {
    const char * home = std::getenv("HOME");
    dir = std::string(home ? home : "") + dir.substr(1);
  }
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    error = "cannot create " + dir + ": " + ec.message();
    return false;
  }
  const std::filesystem::path file = std::filesystem::path(dir) / "tours.csv";
  const bool fresh = !std::filesystem::exists(file, ec) ||
    std::filesystem::file_size(file, ec) == 0;
  std::ofstream out(file, std::ios::app);
  if (!out) {
    error = "cannot write " + file.string();
    return false;
  }
  if (fresh) {
    out << kTourRecordHeader << '\n';
  }
  out << tourRecordLine(record) << '\n';
  return static_cast<bool>(out);
}
}  // namespace behavior_controller

//=============================================================================
// IsRobotNear, ClassifyTourRequest, StartTimer, IsTimeLeft, IsBatteryOk,
// RecordTour: the tours' checks between and around the stops.
//=============================================================================

BT::PortsList IsRobotNear::providedPorts()
{
  return {
    BT::InputPort<double>("x", "Map x (metres)"),
    BT::InputPort<double>("y", "Map y (metres)"),
    BT::InputPort<double>("within", 0.5, "Distance that counts as there (metres)"),
  };
}

BT::NodeStatus IsRobotNear::tick()
{
  const auto x = getInput<double>("x");
  const auto y = getInput<double>("y");
  if (!x || !y) {
    return BT::NodeStatus::FAILURE;
  }
  try {
    const auto t =
      tf_buffer_->lookupTransform("map", "base_footprint", tf2::TimePointZero).transform;
    const double distance = std::hypot(t.translation.x - x.value(), t.translation.y - y.value());
    return distance <= getInput<double>("within").value_or(0.5) ?
           BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
  } catch (const tf2::TransformException &) {
    return BT::NodeStatus::FAILURE;
  }
}

BT::PortsList ClassifyTourRequest::providedPorts()
{
  return {
    BT::InputPort<std::string>("utterance", "", "What the visitor said (empty: nothing)"),
    BT::OutputPort<std::string>(
      "request", "stop, skip, repeat, continue, yes or question (tourRequest())"),
  };
}

BT::NodeStatus ClassifyTourRequest::tick()
{
  const std::string utterance = getInput<std::string>("utterance").value_or("");
  const std::string request = behavior_controller::tourRequest(utterance);
  RCLCPP_INFO(
    rclcpp::get_logger("behavior_controller"), "[ClassifyTourRequest] \"%s\" -> %s",
    utterance.c_str(), request.c_str());
  setOutput("request", request);
  return BT::NodeStatus::SUCCESS;
}

namespace
{
// The tours' timers: a steady clock, which the wall clock's steps (NTP, or
// WSL's clock that steps back about a second every 30 s) do not move.
double steadySeconds()
{
  return std::chrono::duration<double>(
    std::chrono::steady_clock::now().time_since_epoch()).count();
}

double secondsSinceEpoch()
{
  return std::chrono::duration<double>(
    std::chrono::system_clock::now().time_since_epoch()).count();
}
}  // namespace

BT::PortsList StartTimer::providedPorts()
{
  return {BT::OutputPort<double>("time", "Now, in seconds on a steady clock (for IsTimeLeft)")};
}

BT::NodeStatus StartTimer::tick()
{
  setOutput("time", steadySeconds());
  return BT::NodeStatus::SUCCESS;
}

BT::PortsList IsTimeLeft::providedPorts()
{
  return {
    BT::InputPort<double>("since", "A StartTimer time"),
    BT::InputPort<double>("limit", 0.0, "Seconds allowed; 0 = no limit"),
  };
}

BT::NodeStatus IsTimeLeft::tick()
{
  const double limit = getInput<double>("limit").value_or(0.0);
  const auto since = getInput<double>("since");
  if (limit <= 0.0 || !since) {
    return BT::NodeStatus::SUCCESS;
  }
  return steadySeconds() - since.value() < limit ?
         BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

//=============================================================================
// Tablet: views for the page on Pepper's tablet, and its answers
//=============================================================================

namespace behavior_controller
{

namespace
{
// A JSON string literal of s.
std::string jsonString(const std::string & s)
{
  std::string out = "\"";
  for (const unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += static_cast<char>(c);   // UTF-8 passes through
        }
    }
  }
  return out + "\"";
}
}  // namespace

std::string tabletMessage(
  const std::string & view, const std::string & title, const std::string & text,
  const std::string & image, const std::string & buttons)
{
  std::vector<std::string> fields;
  const auto add = [&fields](const char * key, const std::string & value) {
      if (!value.empty()) {
        fields.push_back(jsonString(key) + ":" + jsonString(value));
      }
    };
  add("view", view);
  add("title", title);
  add("text", text);
  add("image", image);
  if (!buttons.empty()) {
    std::string list;
    std::stringstream ss(buttons);
    std::string button;
    while (std::getline(ss, button, '|')) {
      if (button.empty()) {
        continue;
      }
      const auto eq = button.find('=');
      const std::string label = button.substr(0, eq);
      const std::string answer = eq == std::string::npos ? label : button.substr(eq + 1);
      list += (list.empty() ? "" : ",") +
        std::string("{\"label\":") + jsonString(label) + ",\"answer\":" + jsonString(answer) + "}";
    }
    fields.push_back("\"buttons\":[" + list + "]");
  }
  std::string out = "{";
  for (size_t i = 0; i < fields.size(); ++i) {
    out += (i ? "," : "") + fields[i];
  }
  return out + "}";
}

}  // namespace behavior_controller

TabletDisplay::TabletDisplay(
  const std::string & name, const BT::NodeConfig & config,
  std::shared_ptr<rclcpp::Node> node)
: BT::SyncActionNode(name, config)
{
  pub_ = node->create_publisher<std_msgs::msg::String>(
    "/naoqi_driver/tablet/display", rclcpp::QoS(10));
}

BT::PortsList TabletDisplay::providedPorts()
{
  return {
    BT::InputPort<std::string>(
      "view", "", "welcome, exhibit, question, goodbye or idle; empty keeps the page's"),
    BT::InputPort<std::string>("title", "", "Heading"),
    BT::InputPort<std::string>("text", "", "Text under it"),
    BT::InputPort<std::string>("image", "", "Picture, a path in the page's folder"),
    BT::InputPort<std::string>(
      "buttons", "", "Buttons as Label=answer|Label=answer (TabletAnswer gets the answer)"),
  };
}

BT::NodeStatus TabletDisplay::tick()
{
  std::string visitorTitle;
  try {
    config().blackboard->get("visitor_title", visitorTitle);
  } catch (const std::exception &) {
    // No visitor yet: no title
  }
  const auto in = [this](const char * port) {
      return getInput<std::string>(port).value_or("");
    };
  std_msgs::msg::String msg;
  msg.data = behavior_controller::tabletMessage(
    in("view"),
    behavior_controller::fillTitle(behavior_controller::nextVariant(in("title")), visitorTitle),
    behavior_controller::fillTitle(behavior_controller::nextVariant(in("text")), visitorTitle),
    in("image"), in("buttons"));
  pub_->publish(msg);
  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"), "[TabletDisplay] %s", msg.data.c_str());
  }
  return BT::NodeStatus::SUCCESS;
}

TabletAnswer::TabletAnswer(
  const std::string & name, const BT::NodeConfig & config,
  std::shared_ptr<rclcpp::Node> node)
: BT::StatefulActionNode(name, config)
{
  sub_ = node->create_subscription<std_msgs::msg::String>(
    "/naoqi_driver/tablet/answer", rclcpp::QoS(10), callbacks_.wrap<std_msgs::msg::String>(
      [this](const std_msgs::msg::String::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        latest_ = msg->data;
        ++received_;
      }));
}

BT::PortsList TabletAnswer::providedPorts()
{
  return {
    BT::InputPort<double>("timeout", 10.0, "Seconds to wait for an answer"),
    BT::OutputPort<std::string>("answer", "The button's answer"),
  };
}

BT::NodeStatus TabletAnswer::onStart()
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    seenAtStart_ = received_;   // an earlier answer belongs to an earlier question
  }
  deadline_ = steadySeconds() + getInput<double>("timeout").value_or(10.0);
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus TabletAnswer::onRunning()
{
  std::string answer;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (received_ != seenAtStart_) {
      answer = latest_;
    }
  }
  if (!answer.empty()) {
    setOutput("answer", answer);
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"), "[TabletAnswer] '%s'", answer.c_str());
    return BT::NodeStatus::SUCCESS;
  }
  return steadySeconds() >= deadline_ ? BT::NodeStatus::FAILURE : BT::NodeStatus::RUNNING;
}

BT::PortsList WaitSince::providedPorts()
{
  return {
    BT::InputPort<double>("since", "{heard_at}", "A StartTimer time"),
    // float, as SpeechRecognition's wait: both read {pause_duration}
    BT::InputPort<float>("seconds", 0.0F, "How long after it to wait until"),
  };
}

BT::NodeStatus WaitSince::onRunning()
{
  const auto since = getInput<double>("since");
  const double seconds = getInput<float>("seconds").value_or(0.0F);
  if (!since || steadySeconds() - since.value() >= seconds) {
    return BT::NodeStatus::SUCCESS;
  }
  return BT::NodeStatus::RUNNING;
}

IsBatteryOk::IsBatteryOk(
  const std::string & name, const BT::NodeConfig & config, std::shared_ptr<rclcpp::Node> node)
: BT::SyncActionNode(name, config)
{
  sub_ = node->create_subscription<diagnostic_msgs::msg::DiagnosticArray>(
    "/diagnostics", 10, callbacks_.wrap<diagnostic_msgs::msg::DiagnosticArray>(
      [this](const diagnostic_msgs::msg::DiagnosticArray::SharedPtr msg) {
        if (const auto percent = behavior_controller::batteryPercent(*msg)) {
          std::lock_guard<std::mutex> lock(mutex_);
          percent_ = percent;
          received_ = std::chrono::steady_clock::now();
        }
      }));
}

BT::PortsList IsBatteryOk::providedPorts()
{
  return {BT::InputPort<int>("min_percent", 20, "Lowest charge that is OK (%); 0 = no check")};
}

BT::NodeStatus IsBatteryOk::tick()
{
  const int minPercent = getInput<int>("min_percent").value_or(20);
  std::lock_guard<std::mutex> lock(mutex_);
  // naoqi_driver reports once a second: a report 10 s old means no driver.
  if (minPercent <= 0 || !percent_ ||
    std::chrono::steady_clock::now() - received_ > std::chrono::seconds(10))
  {
    return BT::NodeStatus::SUCCESS;
  }
  if (percent_.value() < minPercent) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[IsBatteryOk] Battery at %d%%, below %d%%: not engaging visitors", percent_.value(),
      minPercent);
    return BT::NodeStatus::FAILURE;
  }
  return BT::NodeStatus::SUCCESS;
}

BT::PortsList RecordTour::providedPorts()
{
  return {
    BT::InputPort<double>("start", "{tour_start}", "The tour's StartTimer time"),
    BT::InputPort<std::string>(
      "outcome", "{tour_end}", "How it ended; empty: completed"),
    BT::InputPort<double>("exhibits_shown", "{exhibits_shown}", "Stops presented"),
    BT::InputPort<double>(
      "exhibits_skipped", "{exhibits_skipped}", "Stops skipped at the visitor's request"),
    BT::InputPort<double>("exhibits_failed", "{exhibits_failed}", "Stops not reached"),
    BT::InputPort<double>("questions", "{questions_asked}", "Questions answered"),
  };
}

BT::NodeStatus RecordTour::tick()
{
  behavior_controller::TourRecord record;
  // {tour_start} is on the steady clock (StartTimer); the record gives the
  // start as a date, the wall clock's now less the tour's length.
  const double start = getInput<double>("start").value_or(0.0);
  record.duration = start > 0.0 ? steadySeconds() - start : 0.0;
  record.start = secondsSinceEpoch() - record.duration;
  record.outcome = getInput<std::string>("outcome").value_or("");
  if (record.outcome.empty()) {
    record.outcome = "completed";
  }
  auto count = [this](const char * port) {
      return static_cast<int>(std::lround(getInput<double>(port).value_or(0.0)));
    };
  record.exhibitsShown = count("exhibits_shown");
  record.exhibitsSkipped = count("exhibits_skipped");
  record.exhibitsFailed = count("exhibits_failed");
  record.questions = count("questions");

  const auto logger = rclcpp::get_logger("behavior_controller");
  RCLCPP_INFO(
    logger, "[RecordTour] %s", behavior_controller::tourRecordLine(record).c_str());
  const std::string directory = ConfigManager::instance().getTourFlow().tourLogDirectory;
  std::string error;
  if (!directory.empty() && !behavior_controller::appendTourRecord(directory, record, error)) {
    RCLCPP_WARN(logger, "[RecordTour] Tour not recorded: %s", error.c_str());
  }
  return BT::NodeStatus::SUCCESS;
}

bool IsVisitorResponseYes::setGoal(Goal & goal)
{
  auto response = getInput<std::string>("visitor_response");
  if (!response || response.value().empty()) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "[IsVisitorResponseYes] 'visitor_response' port is empty");
    return false;
  }

  goal.prompt = response.value();

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[IsVisitorResponseYes] Classifying utterance: \"%s\"",
      goal.prompt.c_str());
  }
  return true;
}

BT::NodeStatus IsVisitorResponseYes::onFeedback(const std::shared_ptr<const Feedback>/*feedback*/)
{
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus IsVisitorResponseYes::onResultReceived(const WrappedResult & result)
{
  if (!result.result->success) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[IsVisitorResponseYes] ConversationManager action failed");
    return decideWithoutLlm("conversation_manager failed");
  }

  // The classification is conversation_manager's intent. Its response is a
  // spoken reply, which for anything but a yes or a no is a chat sentence:
  // on Pepper an overheard "I'm going to go to the next video." came back as
  // "Sure, \pau=150\ enjoy the next video..." and was used as the answer.
  // Only when the intent could not be parsed (UNKNOWN) is a bare "yes"/"no"
  // reply taken instead.
  // A plain "yes please" or "no thank you" needs no LLM, and it can be wrong
  // about one: deepseek-chat called "Yes please." ASK_EXHIBIT_QUESTION.
  const std::string utterance = getInput<std::string>("visitor_response").value_or("");
  std::string answer = behavior_controller::plainVisitorAnswer(utterance);
  if (answer == "unclear") {
    answer = behavior_controller::classifyVisitorAnswer(
      result.result->intent, result.result->response);
  }
  setOutput("answer", answer);
  const bool yes = (answer == "yes");

  RCLCPP_INFO(
    rclcpp::get_logger("behavior_controller"),
    "[IsVisitorResponseYes] intent=%s → answer \"%s\" → %s",
    result.result->intent.c_str(), answer.c_str(), yes ? "SUCCESS" : "FAILURE");

  return yes ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

BT::NodeStatus IsVisitorResponseYes::onFailure(BT::ActionNodeErrorCode error)
{
  RCLCPP_ERROR(
    rclcpp::get_logger("behavior_controller"),
    "[IsVisitorResponseYes] Action error: %s", toStr(error));
  return decideWithoutLlm(toStr(error));
}

BT::NodeStatus IsVisitorResponseYes::decideWithoutLlm(const std::string & why)
{
  const std::string utterance = getInput<std::string>("visitor_response").value_or("");
  const std::string answer =
    utterance.empty() ? "" : behavior_controller::plainVisitorAnswer(utterance);
  setOutput("answer", answer);
  RCLCPP_WARN(
    rclcpp::get_logger("behavior_controller"),
    "[IsVisitorResponseYes] No classification (%s); from the words \"%s\" → \"%s\"",
    why.c_str(), utterance.c_str(), answer.c_str());
  return answer == "yes" ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

namespace behavior_controller
{

void registerNodes(BT::BehaviorTreeFactory & factory, const BT::RosNodeParams & params)
{
  std::shared_ptr<rclcpp::Node> node_handle = params.nh.lock();
  if (!node_handle) {
    throw std::runtime_error("registerNodes: RosNodeParams holds no ROS node");
  }

  factory.registerNodeType<RetrieveListOfExhibits>("RetrieveListOfExhibits");
  factory.registerNodeType<IsListWithExhibit>("IsListWithExhibit");
  factory.registerNodeType<SelectExhibit>("SelectExhibit");
  factory.registerNodeType<PopExhibitFromList>("PopExhibitFromList");
  factory.registerNodeType<LogEvent>("LogEvent");
  factory.registerNodeType<SetBlackboardValue>("SetBlackboardValue");
  factory.registerNodeType<CheckBlackboard>("CheckBlackboard");
  factory.registerNodeType<ClassifyTourRequest>("ClassifyTourRequest");
  factory.registerNodeType<StartTimer>("StartTimer");
  factory.registerNodeType<IsTimeLeft>("IsTimeLeft");
  factory.registerNodeType<WaitSince>("WaitSince");
  factory.registerNodeType<RecordTour>("RecordTour");
  factory.registerNodeType<IsVisitorResponseYes>("IsVisitorResponseYes", params);

  factory.registerNodeType<AnimateBehaviorNode>("AnimateBehavior", params);
  factory.registerNodeType<StopAnimateBehavior>("StopAnimateBehavior", params);
  factory.registerNodeType<SetOvertAttention>("SetOvertAttention", params);
  factory.registerNodeType<SetBodyTurn>("SetBodyTurn", params);
  factory.registerNodeType<SeekVisitorsNode>("SeekVisitors", params);
  factory.registerNodeType<SetSpeechListening>("SetSpeechListening", params);
  factory.registerNodeType<GestureNode>("Gesture", params);
  factory.registerNodeType<Navigate>("Navigate", params);
  factory.registerNodeType<SpeechRecognitionNode>("SpeechRecognition", params);
  factory.registerNodeType<ConversationManagerNode>("ConversationManager", params);
  factory.registerNodeType<SpeechWithFeedbackNode>("SpeechWithFeedback", params);
  factory.registerNodeType<TTSNode>("TTS", params);

  // TurnTo and IsRobotNear need Pepper's pose: one TF listener for all of a
  // tree's TurnTo and IsRobotNear nodes, started with the first, so trees
  // without one do not listen.
  struct Tf
  {
    std::shared_ptr<tf2_ros::Buffer> buffer;
    std::unique_ptr<tf2_ros::TransformListener> listener;
  };
  // The node keeps the listener alive with the buffer: the factory, and these
  // builders with it, are gone once the tree is built.
  auto tfBuffer = [node_handle, tf = std::make_shared<Tf>()]() {
      if (!tf->buffer) {
        tf->buffer = std::make_shared<tf2_ros::Buffer>(node_handle->get_clock());
        tf->listener =
          std::make_unique<tf2_ros::TransformListener>(*tf->buffer, node_handle, true);
      }
      return std::shared_ptr<tf2_ros::Buffer>(tf, tf->buffer.get());
    };
  factory.registerBuilder<TurnTo>(
    "TurnTo",
    [params, tfBuffer](const std::string & name, const BT::NodeConfig & config) {
      return std::make_unique<TurnTo>(name, config, params, tfBuffer());
    });
  factory.registerBuilder<IsRobotNear>(
    "IsRobotNear",
    [tfBuffer](const std::string & name, const BT::NodeConfig & config) {
      return std::make_unique<IsRobotNear>(name, config, tfBuffer());
    });
  factory.registerBuilder<IsBatteryOk>(
    "IsBatteryOk",
    [node_handle](const std::string & name, const BT::NodeConfig & config) {
      return std::make_unique<IsBatteryOk>(name, config, node_handle);
    });

  // Nodes that require the node handle at construction time
  factory.registerBuilder<TabletDisplay>(
    "TabletDisplay",
    [node_handle](const std::string & name, const BT::NodeConfig & config) {
      return std::make_unique<TabletDisplay>(name, config, node_handle);
    });

  factory.registerBuilder<TabletAnswer>(
    "TabletAnswer",
    [node_handle](const std::string & name, const BT::NodeConfig & config) {
      return std::make_unique<TabletAnswer>(name, config, node_handle);
    });

  factory.registerBuilder<CheckFaceDetected>(
    "CheckFaceDetected",
    [node_handle](const std::string & name, const BT::NodeConfig & config) {
      return std::make_unique<CheckFaceDetected>(name, config, node_handle);
    });

  factory.registerBuilder<ListenForSpeech>(
    "ListenForSpeech",
    [node_handle](const std::string & name, const BT::NodeConfig & config) {
      return std::make_unique<ListenForSpeech>(name, config, node_handle);
    });

  factory.registerBuilder<IsVisitorDiscovered>(
    "IsVisitorDiscovered",
    [node_handle](const std::string & name, const BT::NodeConfig & config) {
      return std::make_unique<IsVisitorDiscovered>(name, config, node_handle);
    });

  factory.registerBuilder<IsMutualGazeDiscovered>(
    "IsMutualGazeDiscovered",
    [node_handle](const std::string & name, const BT::NodeConfig & config) {
      return std::make_unique<IsMutualGazeDiscovered>(name, config, node_handle);
    });

  factory.registerBuilder<GetVisitorProfile>(
    "GetVisitorProfile",
    [node_handle](const std::string & name, const BT::NodeConfig & config) {
      return std::make_unique<GetVisitorProfile>(name, config, node_handle);
    });

  factory.registerBuilder<GetVisitorResponse>(
    "GetVisitorResponse",
    [node_handle](const std::string & name, const BT::NodeConfig & config) {
      return std::make_unique<GetVisitorResponse>(name, config, node_handle);
    });
}

BT::Blackboard::Ptr createRootBlackboard()
{
  auto blackboard = BT::Blackboard::create();
  for (const auto & [phraseId, phrase] : KnowledgeManager::instance().getUtilityPhrases()) {
    blackboard->set(phraseId, phrase);
  }
  // The tours' start and standby pose ({standby_x/y/theta}, theta in radians,
  // as Navigate takes it).
  const auto standby = KnowledgeManager::instance().getStandbyPose();
  blackboard->set<double>("standby_x", standby.x);
  blackboard->set<double>("standby_y", standby.y);
  blackboard->set<double>("standby_theta", standby.theta * M_PI / 180.0);
  // Where Pepper comes to greet ({greeting_x/y/theta}); {greeting_pose} false,
  // and the standby pose's values, when the knowledge base has none.
  const auto greeting = KnowledgeManager::instance().getGreetingPose();
  const auto front = greeting.value_or(standby);
  blackboard->set<bool>("greeting_pose", greeting.has_value());
  blackboard->set<double>("greeting_x", front.x);
  blackboard->set<double>("greeting_y", front.y);
  blackboard->set<double>("greeting_theta", front.theta * M_PI / 180.0);
  // The tours skip their idle animation when the knowledge base turns it off.
  blackboard->set<bool>("idle_animation", KnowledgeManager::instance().isIdleAnimationEnabled());
  // The tours' tablet views and Yes/No buttons (tablet).
  blackboard->set<bool>("tablet", ConfigManager::instance().isTabletEnabled());
  // The tours' Sleep between visitors (visitor_cooldown, in seconds).
  const double cooldown = std::max(0.0, ConfigManager::instance().getVisitorCooldown());
  blackboard->set<unsigned>(
    "visitor_cooldown_msec", static_cast<unsigned>(std::lround(cooldown * 1000.0)));
  // The culture knowledge base's values under their own keys, as text: the
  // blackboard converts text to any port's type ({bow_extent_greeting} to a
  // Gesture's int bow_nod_angle, {pause_duration} to a float wait).
  for (const auto & [key, value] : KnowledgeManager::instance().getCultureValues()) {
    blackboard->set<std::string>(key, value);
  }
  // The switches of the cultural norms (CulturalNorms).
  const CulturalNorms & norms = ConfigManager::instance().getCulturalNorms();
  blackboard->set<bool>("norm_greeting_bow", norms.greetingBow);
  blackboard->set<bool>("norm_gratitude_bow", norms.gratitudeBow);
  blackboard->set<bool>("norm_respect_bow", norms.respectBow);
  blackboard->set<bool>("norm_nod", norms.nod);
  blackboard->set<bool>("norm_visitor_greets_first", norms.visitorGreetsFirst);
  // language "rw": the greeting and the thanks in Kinyarwanda.
  blackboard->set<bool>("kinyarwanda", ConfigManager::instance().getLanguage() == "rw");
  blackboard->set<bool>("norm_right_hand_pointing", norms.rightHandPointing);
  blackboard->set<bool>("norm_social_phrases", norms.socialPhrases);
  blackboard->set<bool>("norm_formal_title", norms.formalTitle);
  blackboard->set<bool>("norm_answer_pause", norms.answerPause);
  // One visitor until GetVisitorProfile counts them.
  blackboard->set<int>("visitor_count", 1);
  // Distances, waits and limits of the tours (TourFlow).
  const TourFlow & flow = ConfigManager::instance().getTourFlow();
  blackboard->set<double>("greet_distance", flow.greetDistance);
  // From the standby pose: farther with a greeting_pose (Pepper comes to the
  // visitor), else where it greets
  blackboard->set<double>(
    "notice_distance", KnowledgeManager::instance().getGreetingPose().has_value() ?
    flow.noticeDistance : flow.greetDistance);
  blackboard->set<double>("follow_distance", flow.followDistance);
  blackboard->set<double>("visitor_wait", flow.visitorWait);
  blackboard->set<double>("tour_time_limit", flow.tourTimeLimit);
  blackboard->set<double>("stop_time_limit", flow.stopTimeLimit);
  blackboard->set<int>("min_battery_percent", flow.minBatteryPercent);
  // No visitor yet: neutral speech at the configured volume (GetVisitorProfile).
  blackboard->set<std::string>("visitor_age_group", "");
  blackboard->set<std::string>("visitor_title", "");
  blackboard->set<double>("visitor_volume_scale", 1.0);
  return blackboard;
}

BT::Tree initializeTree(
  const std::string & scenario,
  std::shared_ptr<rclcpp::Node> node_handle)
{
  auto logger = node_handle->get_logger();

  // Locate the XML tree file
  std::string packagePath =
    ament_index_cpp::get_package_share_directory("behavior_controller");
  std::string xmlPath = packagePath + "/data/" + scenario + ".xml";

  if (!fileExists(xmlPath)) {
    throw std::runtime_error("Behavior tree XML not found: " + xmlPath);
  }

  // Build RosNodeParams shared by all RosActionNode wrappers
  BT::RosNodeParams params;
  params.nh = node_handle;
  params.server_timeout = std::chrono::milliseconds(5000);
  params.wait_for_server_timeout = std::chrono::milliseconds(10000);

  // Create factory and register nodes
  BT::BehaviorTreeFactory factory;
  registerNodes(factory, params);

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      logger,
      "[initializeTree] Registered nodes: AnimateBehavior, StopAnimateBehavior, "
      "SetOvertAttention, SetBodyTurn, SetSpeechListening, Gesture, Navigate, TurnTo, "
      "SpeechRecognition, "
      "ConversationManager, SpeechWithFeedback, TTS, CheckFaceDetected, ListenForSpeech");
    RCLCPP_INFO(logger, "[initializeTree] Loading tree: %s", xmlPath.c_str());
  }

  BT::Tree tree = factory.createTreeFromFile(xmlPath, createRootBlackboard());

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(logger, "[initializeTree] Tree loaded successfully");
  }

  return tree;
}

}  // namespace behavior_controller
