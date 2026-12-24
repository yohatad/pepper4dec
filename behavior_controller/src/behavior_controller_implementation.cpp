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

double turnNeeded(double heading, double bearing, double within)
{
  // Not worth a goal: less than the localization and Nav2's own precision.
  constexpr double kSmallestTurn = 3.0 * M_PI / 180.0;
  const double off = std::remainder(bearing - heading, 2.0 * M_PI);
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
  };
}

bool TurnTo::setGoal(Goal & goal)
{
  const auto logger = rclcpp::get_logger("behavior_controller");
  no_turn_needed_ = false;

  const auto heading = getInput<double>("heading");
  const auto target_x = getInput<double>("target_x");
  const auto target_y = getInput<double>("target_y");
  if (!heading && !(target_x && target_y)) {
    RCLCPP_ERROR(logger, "[TurnTo] Missing input port(s): heading, or target_x and target_y");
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

  const double turn = turnNeeded(yaw, bearing, within);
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
// RemoteDialogueTurnNode
// Action: dec_interfaces::action::RemoteDialogueTurn  (remote_dialogue node)
//
// Goal fields:
//   float32 wait  – seconds to wait for the visitor to start speaking
//   string  text  – optional typed question (no listening)
//
// Result fields:
//   bool success, string status, string user_text, string assistant_text,
//   string language, int32 turn_id
//
// Feedback fields:
//   string state – "waiting" | "listening" | "thinking" | "speaking"
//
// SUCCESS once the reply has finished playing; FAILURE otherwise (status says
// why: no_speech, not_connected, disconnected, timeout, busy, cancelled).
//=============================================================================

BT::PortsList RemoteDialogueTurnNode::providedPorts()
{
  return {
    BT::InputPort<std::string>("action_name", "/remote_dialogue", "Action server name"),
    BT::InputPort<float>("wait", 20.0f, "Seconds to wait for the visitor to start speaking"),
    BT::InputPort<std::string>("text", "", "Typed question instead of listening (optional)"),
    BT::OutputPort<std::string>("user_text", "What the server heard"),
    BT::OutputPort<std::string>("assistant_text", "The spoken reply"),
    BT::OutputPort<std::string>("language", "Session language after the turn"),
    BT::OutputPort<int>("turn_id", "Server turn number"),
    BT::OutputPort<std::string>(
      "status",
      "completed | no_speech | not_connected | disconnected | timeout | busy | cancelled"),
    BT::OutputPort<std::string>("state", "Server state during the turn"),
  };
}

bool RemoteDialogueTurnNode::setGoal(Goal & goal)
{
  goal.wait = getInput<float>("wait").value_or(20.0f);
  goal.text = getInput<std::string>("text").value_or("");

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[RemoteDialogueTurnNode] Goal → wait=%.1fs text=\"%s\"", goal.wait, goal.text.c_str());
  }
  return true;
}

BT::NodeStatus RemoteDialogueTurnNode::onFeedback(const std::shared_ptr<const Feedback> feedback)
{
  setOutput("state", feedback->state);

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[RemoteDialogueTurnNode] State: %s", feedback->state.c_str());
  }
  return BT::NodeStatus::RUNNING;
}

void RemoteDialogueTurnNode::writeResult(
  const dec_interfaces::action::RemoteDialogueTurn::Result & r)
{
  setOutput("status", r.status);
  setOutput("user_text", r.user_text);
  setOutput("assistant_text", r.assistant_text);
  setOutput("language", r.language);
  setOutput("turn_id", static_cast<int>(r.turn_id));
}

BT::NodeStatus RemoteDialogueTurnNode::onResultReceived(const WrappedResult & result)
{
  const auto & r = *result.result;
  writeResult(r);

  if (!r.success) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[RemoteDialogueTurnNode] Turn ended without a reply: %s", r.status.c_str());
    return BT::NodeStatus::FAILURE;
  }

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[RemoteDialogueTurnNode] Heard \"%s\" → replied \"%s\" (%s)",
      r.user_text.c_str(), r.assistant_text.c_str(), r.language.c_str());
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus RemoteDialogueTurnNode::onFailure(
  BT::ActionNodeErrorCode error,
  const std::optional<WrappedResult> & result)
{
  if (result && result->result) {
    // An ordinary outcome (no_speech, not_connected, ...), not a fault.
    writeResult(*result->result);
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[RemoteDialogueTurnNode] Turn ended without a reply: %s",
      result->result->status.c_str());
    return BT::NodeStatus::FAILURE;
  }
  setOutput("status", std::string(toStr(error)));
  return onFailure(error);
}

BT::NodeStatus RemoteDialogueTurnNode::onFailure(BT::ActionNodeErrorCode error)
{
  if (error == BT::GOAL_REJECTED_BY_SERVER) {
    setOutput("status", std::string("busy"));  // a turn is already running
  }
  RCLCPP_ERROR(
    rclcpp::get_logger("behavior_controller"),
    "[RemoteDialogueTurnNode] Action error: %s", toStr(error));
  return BT::NodeStatus::FAILURE;
}

//=============================================================================
// ResetDialogue
// Service: dec_interfaces::srv::ResetDialogue  (/remote_dialogue/reset)
//=============================================================================

BT::PortsList ResetDialogue::providedPorts()
{
  return {
    BT::InputPort<std::string>("service_name", "/remote_dialogue/reset", "Service name"),
    BT::InputPort<bool>("greet", true, "Speak the welcome line"),
    BT::InputPort<std::string>("language", "", "Language for the new conversation (optional)"),
    BT::OutputPort<std::string>("message", "Response message from the service"),
  };
}

bool ResetDialogue::setRequest(Request::SharedPtr & request)
{
  request->greet = getInput<bool>("greet").value_or(true);
  request->language = getInput<std::string>("language").value_or("");

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[ResetDialogue] Request → greet=%s language=\"%s\"",
      request->greet ? "true" : "false", request->language.c_str());
  }
  return true;
}

BT::NodeStatus ResetDialogue::onResponseReceived(const Response::SharedPtr & response)
{
  setOutput("message", response->message);

  if (!response->success) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[ResetDialogue] Service returned failure: %s", response->message.c_str());
    return BT::NodeStatus::FAILURE;
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus ResetDialogue::onFailure(BT::ServiceNodeErrorCode error)
{
  RCLCPP_ERROR(
    rclcpp::get_logger("behavior_controller"),
    "[ResetDialogue] Service error: %s", toStr(error));
  return BT::NodeStatus::FAILURE;
}

//=============================================================================
// SetDialogueLanguage
// Service: dec_interfaces::srv::SetDialogueLanguage  (/remote_dialogue/set_language)
//=============================================================================

BT::PortsList SetDialogueLanguage::providedPorts()
{
  return {
    BT::InputPort<std::string>(
      "service_name", "/remote_dialogue/set_language", "Service name"),
    BT::InputPort<std::string>("language", "Language code, e.g. eng, kin, amh"),
    BT::OutputPort<std::string>("message", "Response message from the service"),
  };
}

bool SetDialogueLanguage::setRequest(Request::SharedPtr & request)
{
  auto language = getInput<std::string>("language");
  if (!language || language.value().empty()) {
    RCLCPP_ERROR(
      rclcpp::get_logger("behavior_controller"),
      "[SetDialogueLanguage] Missing required input port 'language'");
    return false;
  }
  request->language = language.value();
  return true;
}

BT::NodeStatus SetDialogueLanguage::onResponseReceived(const Response::SharedPtr & response)
{
  setOutput("message", response->message);

  if (!response->success) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[SetDialogueLanguage] Service returned failure: %s", response->message.c_str());
    return BT::NodeStatus::FAILURE;
  }
  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[SetDialogueLanguage] %s", response->message.c_str());
  }
  return BT::NodeStatus::SUCCESS;
}

BT::NodeStatus SetDialogueLanguage::onFailure(BT::ServiceNodeErrorCode error)
{
  RCLCPP_ERROR(
    rclcpp::get_logger("behavior_controller"),
    "[SetDialogueLanguage] Service error: %s", toStr(error));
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

  goal.say = say.value();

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

  goal.text = text.value();

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[TTSNode] Goal → text=\"%s\"", goal.text.c_str());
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
// Topic: /face_detection/data  (dec_interfaces::msg::FaceDetection)
//
// Blocks (RUNNING) until at least one face appears. Returns FAILURE if the
// "timeout" port (seconds) expires before any face is detected.
//=============================================================================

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
      }));
}

BT::PortsList IsVisitorDiscovered::providedPorts()
{
  return {
    BT::InputPort<double>("timeout", 30.0, "Discovery timeout in seconds"),
  };
}

BT::NodeStatus IsVisitorDiscovered::onStart()
{
  const double timeout = getInput<double>("timeout").value_or(30.0);
  deadline_ = node_->now() + rclcpp::Duration::from_seconds(timeout);

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[IsVisitorDiscovered] Started – timeout=%.1fs", timeout);
  }
  return onRunning();
}

BT::NodeStatus IsVisitorDiscovered::onRunning()
{
  if (node_->now() > deadline_) {
    RCLCPP_WARN(
      rclcpp::get_logger("behavior_controller"),
      "[IsVisitorDiscovered] Timeout – no visitor detected");
    return BT::NodeStatus::FAILURE;
  }

  dec_interfaces::msg::FaceDetection::SharedPtr msg;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    msg = latestMsg_;
  }

  if (!msg || msg->face_label_id.empty()) {
    return BT::NodeStatus::RUNNING;
  }

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[IsVisitorDiscovered] SUCCESS – %zu face(s) detected",
      msg->face_label_id.size());
  }
  return BT::NodeStatus::SUCCESS;
}

void IsVisitorDiscovered::onHalted()
{
  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(
      rclcpp::get_logger("behavior_controller"),
      "[IsVisitorDiscovered] Halted");
  }
}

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
    if (maxDistance > 0.0) {
      // Depth when known, else focal * real width / box width; unknown: keep.
      double distance = i < msg->centroids.size() ? msg->centroids[i].z : 0.0;
      if (distance <= 0.0 && i < msg->width.size() && msg->width[i] > 0.0f) {
        distance = focal * faceWidth / msg->width[i];
      }
      if (distance > maxDistance) {
        continue;  // eye contact from too far away to be the visitor
      }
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
  };
}

BT::NodeStatus IsListWithExhibit::tick()
{
  auto queue = getInput<std::vector<std::string>>("exhibit_list");
  if (!queue || queue->empty()) {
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

  setOutput("exhibit_speech", info.gestureMessage);
  setOutput("exhibit_closing_speech", info.closingMessage);
  setOutput("exhibit_goal_x", info.robotPose.x);
  setOutput("exhibit_goal_y", info.robotPose.y);
  // The knowledge base gives the heading in degrees; Navigate takes radians.
  setOutput("exhibit_goal_theta", info.robotPose.theta * M_PI / 180.0);
  setOutput("exhibit_location_x", info.gestureTarget.x);
  setOutput("exhibit_location_y", info.gestureTarget.y);
  setOutput("exhibit_location_z", info.gestureTarget.z);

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
}  // namespace behavior_controller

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
  factory.registerNodeType<IsVisitorResponseYes>("IsVisitorResponseYes", params);

  factory.registerNodeType<AnimateBehaviorNode>("AnimateBehavior", params);
  factory.registerNodeType<StopAnimateBehavior>("StopAnimateBehavior", params);
  factory.registerNodeType<SetOvertAttention>("SetOvertAttention", params);
  factory.registerNodeType<SetBodyTurn>("SetBodyTurn", params);
  factory.registerNodeType<SetSpeechListening>("SetSpeechListening", params);
  factory.registerNodeType<GestureNode>("Gesture", params);
  factory.registerNodeType<Navigate>("Navigate", params);
  factory.registerNodeType<SpeechRecognitionNode>("SpeechRecognition", params);
  factory.registerNodeType<RemoteDialogueTurnNode>("RemoteDialogueTurn", params);
  factory.registerNodeType<ResetDialogue>("ResetDialogue", params);
  factory.registerNodeType<SetDialogueLanguage>("SetDialogueLanguage", params);
  factory.registerNodeType<ConversationManagerNode>("ConversationManager", params);
  factory.registerNodeType<SpeechWithFeedbackNode>("SpeechWithFeedback", params);
  factory.registerNodeType<TTSNode>("TTS", params);

  // TurnTo needs Pepper's pose: one TF listener for all of a tree's TurnTo
  // nodes, started with the first, so trees without one do not listen.
  struct Tf
  {
    std::shared_ptr<tf2_ros::Buffer> buffer;
    std::unique_ptr<tf2_ros::TransformListener> listener;
  };
  factory.registerBuilder<TurnTo>(
    "TurnTo",
    [params, node_handle, tf = std::make_shared<Tf>()](
      const std::string & name, const BT::NodeConfig & config) {
      if (!tf->buffer) {
        tf->buffer = std::make_shared<tf2_ros::Buffer>(node_handle->get_clock());
        tf->listener =
        std::make_unique<tf2_ros::TransformListener>(*tf->buffer, node_handle, true);
      }
      // The node keeps the listener alive with the buffer: the factory, and
      // this builder with it, is gone once the tree is built.
      return std::make_unique<TurnTo>(
        name, config, params, std::shared_ptr<tf2_ros::Buffer>(tf, tf->buffer.get()));
    });

  // Nodes that require the node handle at construction time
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
  // The tours skip their idle animation when the knowledge base turns it off.
  blackboard->set<bool>("idle_animation", KnowledgeManager::instance().isIdleAnimationEnabled());
  // The tours' Sleep between visitors (visitor_cooldown, in seconds).
  const double cooldown = std::max(0.0, ConfigManager::instance().getVisitorCooldown());
  blackboard->set<unsigned>(
    "visitor_cooldown_msec", static_cast<unsigned>(std::lround(cooldown * 1000.0)));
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
      "RemoteDialogueTurn, ResetDialogue, SetDialogueLanguage, ConversationManager, "
      "SpeechWithFeedback, TTS, CheckFaceDetected, ListenForSpeech");
    RCLCPP_INFO(logger, "[initializeTree] Loading tree: %s", xmlPath.c_str());
  }

  BT::Tree tree = factory.createTreeFromFile(xmlPath, createRootBlackboard());

  if (ConfigManager::instance().isVerbose()) {
    RCLCPP_INFO(logger, "[initializeTree] Tree loaded successfully");
  }

  return tree;
}

}  // namespace behavior_controller
