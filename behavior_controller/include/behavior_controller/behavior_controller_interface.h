/* behavior_controller_interface.h
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Email: yohatad123@gmail.com
 * Date: February 7, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 * This software is provided 'as-is' for research and educational purposes
 * within the DEC project.
 */

#pragma once

// BehaviorTree.CPP includes
#include <behaviortree_cpp/bt_factory.h>
#include <behaviortree_cpp/loggers/groot2_publisher.h>

// TF (TurnTo)
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

// YAML includes
#include <yaml-cpp/yaml.h>

// Standard includes
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <mutex>
#include <atomic>
#include <chrono>
#include <functional>
#include <cmath>
#include <optional>
#include <csignal>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <regex>
#include <thread>
#include <utility>
#include <iomanip>

// ROS includes
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/executors/multi_threaded_executor.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <std_msgs/msg/string.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>

#include "behavior_controller/behavior_controller_tree_monitor.h"
#include <nav2_msgs/action/navigate_to_pose.hpp>
#include <nav2_msgs/action/spin.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
// BehaviorTree.ROS2 includes
#include <behaviortree_ros2/bt_service_node.hpp>
#include <behaviortree_ros2/bt_action_node.hpp>
#include <behaviortree_ros2/ros_node_params.hpp>
#include <behaviortree_ros2/plugins.hpp>
// Custom message/service/action includes from dec_interfaces package
// Messages
#include "dec_interfaces/msg/face_detection.hpp"
// naoqi_bridge_msgs actions
#include "naoqi_bridge_msgs/action/speech_with_feedback.hpp"
// Actions
#include "dec_interfaces/action/tts.hpp"
#include "dec_interfaces/action/gesture.hpp"
#include "dec_interfaces/action/animate_behavior.hpp"
#include "dec_interfaces/action/speech_recognition.hpp"
#include "dec_interfaces/action/remote_dialogue_turn.hpp"
#include "dec_interfaces/srv/reset_dialogue.hpp"
#include "dec_interfaces/srv/set_dialogue_language.hpp"
#include "dec_interfaces/action/conversation_manager.hpp"
// Services
#include <std_srvs/srv/trigger.hpp>
#include <std_srvs/srv/set_bool.hpp>

//=============================================================================
// Data Structures
//=============================================================================
/** @brief A 3D point in the map frame (gesture targets, exhibit locations). */
struct Position3D
{
  double x = 0.0, y = 0.0, z = 0.0;
  Position3D() = default;
  Position3D(double x_val, double y_val, double z_val = 0.0)
  : x(x_val), y(y_val), z(z_val) {}
};

/** @brief A 2D robot pose in the map frame: position plus heading. */
struct RobotPose
{
  double x = 0.0, y = 0.0;
  double theta = 0.0;  ///< heading in degrees, as in the knowledge base
  RobotPose() = default;
  RobotPose(double x_val, double y_val, double theta_val)
  : x(x_val), y(y_val), theta(theta_val) {}
};

/**
 * @brief One exhibit entry from the environment knowledge base.
 *
 * Carries the description, the robot pose to navigate to, the point to gesture
 * at, what is said while pointing at it, and what is said after that, facing
 * the visitor again (empty when the entry has no closing message).
 */
struct LocationInfo
{
  std::string description;
  RobotPose robotPose;
  Position3D gestureTarget;
  std::string gestureMessage;
  std::string closingMessage;
};

/** @brief The ordered list of exhibit location IDs making up one tour. */
struct TourSpec
{
  std::vector<std::string> locationIds;
  size_t getLocationCount() const {return locationIds.size();}
};

//=============================================================================
// Core Managers (Singletons)
//=============================================================================

/**
 * @class ConfigManager
 * @brief Configuration Manager
 */
class ConfigManager
{
public:
  static ConfigManager & instance();

  // Reads the four settings from a YAML file laid out as a flat mapping.
  // Retained for the fixture-driven unit tests; the node itself uses
  // loadFromParameters() so the values go through the ROS parameter system.
  [[nodiscard]] bool loadFromFile(const std::string & configPath);

  // Reads the same four settings from the node's declared ROS parameters.
  void loadFromParameters(rclcpp_lifecycle::LifecycleNode & node);

  // Getters
  bool isVerbose() const;
  std::string getScenarioSpecification() const;
  std::string getCultureKnowledgeBasePath() const;
  std::string getEnvironmentKnowledgeBasePath() const;
  /// Seconds a tour waits after its goodbye before looking for the next visitor.
  double getVisitorCooldown() const;

private:
  ConfigManager() = default;
  bool verbose = false;
  std::string scenarioSpecification = "lab_tour";
  std::string cultureKnowledgeBasePath = "cultureKnowledgeBase.yaml";
  std::string environmentKnowledgeBasePath = "labEnvironmentKnowledgeBase.yaml";
  double visitorCooldown = 15.0;

  // Non-copyable
  ConfigManager(const ConfigManager &) = delete;
  ConfigManager & operator=(const ConfigManager &) = delete;
};

/**
 * @class KnowledgeManager
 * @brief Knowledge Base Manager
 */
class KnowledgeManager
{
public:
  static KnowledgeManager & instance();

  [[nodiscard]] bool loadFromPackage(const std::string & packagePath);

  std::string getUtilityPhrase(const std::string & phraseId);
  /// Every utility phrase, keyed by phrase ID.
  const std::unordered_map<std::string, std::string> & getUtilityPhrases();
  LocationInfo getLocationInfo(const std::string & locationId);
  TourSpec getTourSpecification();
  /// Where the tours start and wait between visitors: the environment
  /// knowledge base's standby_pose, or (4.0, 6.8, 90 deg), the DEC's, when it
  /// has none. theta in degrees, as in the knowledge base.
  RobotPose getStandbyPose() const {return standbyPose;}
  /// The environment knowledge base's idle_animation (default true): false
  /// skips the tours' AnimateBehavior/StopAnimateBehavior (blackboard
  /// {idle_animation}).
  bool isIdleAnimationEnabled() const {return idleAnimation;}

private:
  KnowledgeManager() = default;
  /// Adds a knowledge base's utility_phrases, replacing phrases already read.
  void readUtilityPhrases(const YAML::Node & knowledgeBase);

  std::unordered_map<std::string, std::string> utilityPhrases;
  std::unordered_map<std::string, LocationInfo> locations;
  std::optional<TourSpec> tourSpec;
  RobotPose standbyPose{4.0, 6.8, 90.0};
  bool idleAnimation = true;
  bool loaded = false;

  // Non-copyable
  KnowledgeManager(const KnowledgeManager &) = delete;
  KnowledgeManager & operator=(const KnowledgeManager &) = delete;
};

//=============================================================================
// Utility Classes
//=============================================================================

/**
 * @class Logger
 * @brief Simplified Logger
 */
class Logger
{
public:
  explicit Logger(std::shared_ptr<rclcpp::Node> node);

  void info(const std::string & msg);
  void warn(const std::string & msg);
  void error(const std::string & msg);
  void debug(const std::string & msg);

private:
  std::shared_ptr<rclcpp::Node> node;
  std::string formatMessage(const std::string & msg);
};

/**
 * @class ServiceManager
 * @brief Service Manager (for non-BT service calls)
 */
class ServiceManager
{
public:
  explicit ServiceManager(std::shared_ptr<rclcpp::Node> node);

  [[nodiscard]] bool checkServicesAvailable(const std::vector<std::string> & services);
  [[nodiscard]] bool waitForService(
    const std::string & serviceName,
    std::chrono::seconds timeout = std::chrono::seconds(5));

private:
  std::shared_ptr<rclcpp::Node> node;
};

/**
 * @class TopicMonitor
 * @brief Topic Monitor
 */
class TopicMonitor
{
public:
  explicit TopicMonitor(std::shared_ptr<rclcpp::Node> node);

  [[nodiscard]] bool isTopicAvailable(const std::string & topicName);
  [[nodiscard]] bool checkTopicsAvailable(const std::vector<std::string> & topics);
  [[nodiscard]] bool waitForTopic(
    const std::string & topicName,
    std::chrono::seconds timeout = std::chrono::seconds(5));

private:
  std::shared_ptr<rclcpp::Node> node;
};

/**
 * @class TextUtils
 * @brief Text Utilities
 */
class TextUtils
{
public:
  static bool containsAnyWord(const std::string & text, const std::vector<std::string> & words);
  static std::string toLowerCase(const std::string & text);
  static std::vector<std::string> split(const std::string & text, char delimiter);
  static std::string trim(const std::string & text);
};

//=============================================================================
// BehaviorTree Action Nodes
//=============================================================================

/**
 * @class AnimateBehaviorNode
 * @brief Wraps dec_interfaces::action::AnimateBehavior
 */
class AnimateBehaviorNode
  : public BT::RosActionNode<dec_interfaces::action::AnimateBehavior>
{
public:
  AnimateBehaviorNode(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params)
  : BT::RosActionNode<dec_interfaces::action::AnimateBehavior>(name, config, params) {}

  static BT::PortsList providedPorts();
  bool setGoal(Goal & goal) override;
  BT::NodeStatus onFeedback(const std::shared_ptr<const Feedback> feedback) override;
  BT::NodeStatus onResultReceived(const WrappedResult & result) override;
  BT::NodeStatus onFailure(BT::ActionNodeErrorCode error) override;
};

/**
 * @class GestureNode
 * @brief Wraps dec_interfaces::action::Gesture
 */
class GestureNode
  : public BT::RosActionNode<dec_interfaces::action::Gesture>
{
public:
  GestureNode(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params)
  : BT::RosActionNode<dec_interfaces::action::Gesture>(name, config, params) {}

  static BT::PortsList providedPorts();
  bool setGoal(Goal & goal) override;
  BT::NodeStatus onFeedback(const std::shared_ptr<const Feedback> feedback) override;
  BT::NodeStatus onResultReceived(const WrappedResult & result) override;
  BT::NodeStatus onFailure(BT::ActionNodeErrorCode error) override;
};

/**
 * @class Navigate
 * @brief Wraps nav2_msgs::action::NavigateToPose  →  Nav2 /navigate_to_pose server
 */
class Navigate
  : public BT::RosActionNode<nav2_msgs::action::NavigateToPose>
{
public:
  Navigate(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params)
  : BT::RosActionNode<nav2_msgs::action::NavigateToPose>(name, config, params) {}

  static BT::PortsList providedPorts();
  bool setGoal(Goal & goal) override;
  BT::NodeStatus onFeedback(const std::shared_ptr<const Feedback> feedback) override;
  BT::NodeStatus onResultReceived(const WrappedResult & result) override;
  BT::NodeStatus onFailure(BT::ActionNodeErrorCode error) override;
};

/**
 * @brief How far to turn (radians, counter-clockwise positive) so that
 *        @p bearing is at most @p within to the side of the heading, the short
 *        way round: 0 when it already is, or when only a few degrees are missing.
 */
double turnNeeded(double heading, double bearing, double within);

/**
 * @class TurnTo
 * @brief Turns Pepper on the spot: nav2_msgs::action::Spin  →  Nav2 /spin server
 *
 * Turns to the map heading "heading" (radians), or towards the map point
 * (target_x, target_y) when those are given, and only until that direction is
 * at most "within_deg" to one side. The turn starts from where Pepper stands
 * now (TF map -> base_footprint), so a turn cut short does not add up with the
 * next one. SUCCESS at once, without a goal, when no turn is needed.
 */
class TurnTo
  : public BT::RosActionNode<nav2_msgs::action::Spin>
{
public:
  TurnTo(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params,
    std::shared_ptr<tf2_ros::Buffer> tf_buffer)
  : BT::RosActionNode<nav2_msgs::action::Spin>(name, config, params),
    tf_buffer_(std::move(tf_buffer)) {}

  static BT::PortsList providedPorts();
  bool setGoal(Goal & goal) override;
  BT::NodeStatus onResultReceived(const WrappedResult & result) override;
  BT::NodeStatus onFailure(BT::ActionNodeErrorCode error) override;

private:
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  bool no_turn_needed_ = false;  ///< setGoal() sent no goal because none is needed
};

/**
 * @class SpeechRecognitionNode
 * @brief Wraps dec_interfaces::action::SpeechRecognition
 */
class SpeechRecognitionNode
  : public BT::RosActionNode<dec_interfaces::action::SpeechRecognition>
{
public:
  SpeechRecognitionNode(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params)
  : BT::RosActionNode<dec_interfaces::action::SpeechRecognition>(name, config, params) {}

  static BT::PortsList providedPorts();
  bool setGoal(Goal & goal) override;
  BT::NodeStatus onFeedback(const std::shared_ptr<const Feedback> feedback) override;
  BT::NodeStatus onResultReceived(const WrappedResult & result) override;
  BT::NodeStatus onFailure(BT::ActionNodeErrorCode error) override;
};

/**
 * @class RemoteDialogueTurnNode
 * @brief Wraps dec_interfaces::action::RemoteDialogueTurn (remote_dialogue node).
 *
 * One turn with the remote voice server, which does recognition, the
 * language model and speech synthesis: listen (or send `text`), play the
 * reply on Pepper, and return what was said. Replaces the
 * SpeechRecognition → ConversationManager → SpeechWithFeedback sequence.
 */
class RemoteDialogueTurnNode
  : public BT::RosActionNode<dec_interfaces::action::RemoteDialogueTurn>
{
public:
  RemoteDialogueTurnNode(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params)
  : BT::RosActionNode<dec_interfaces::action::RemoteDialogueTurn>(name, config, params) {}

  static BT::PortsList providedPorts();
  bool setGoal(Goal & goal) override;
  BT::NodeStatus onFeedback(const std::shared_ptr<const Feedback> feedback) override;
  BT::NodeStatus onResultReceived(const WrappedResult & result) override;
  // remote_dialogue aborts failed turns with the result filled in (status says
  // why), so the result-carrying overload writes the output ports too.
  BT::NodeStatus onFailure(
    BT::ActionNodeErrorCode error,
    const std::optional<WrappedResult> & result) override;
  BT::NodeStatus onFailure(BT::ActionNodeErrorCode error) override;

private:
  void writeResult(const dec_interfaces::action::RemoteDialogueTurn::Result & result);
};

/**
 * @class ResetDialogue
 * @brief Calls /remote_dialogue/reset (dec_interfaces::srv::ResetDialogue):
 *        a new visitor, so the remote voice server forgets the conversation.
 *
 * Input ports: 'greet' (bool, speak the welcome line), 'language' (string,
 * optional). SUCCESS once the reset is sent; FAILURE if the server is not
 * connected.
 */
class ResetDialogue
  : public BT::RosServiceNode<dec_interfaces::srv::ResetDialogue>
{
public:
  ResetDialogue(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params)
  : BT::RosServiceNode<dec_interfaces::srv::ResetDialogue>(name, config, params) {}

  static BT::PortsList providedPorts();
  bool setRequest(Request::SharedPtr & request) override;
  BT::NodeStatus onResponseReceived(const Response::SharedPtr & response) override;
  BT::NodeStatus onFailure(BT::ServiceNodeErrorCode error) override;
};

/**
 * @class SetDialogueLanguage
 * @brief Calls /remote_dialogue/set_language (dec_interfaces::srv::SetDialogueLanguage).
 *
 * Input port 'language' (e.g. "eng", "kin"). SUCCESS once the server has
 * confirmed the change.
 */
class SetDialogueLanguage
  : public BT::RosServiceNode<dec_interfaces::srv::SetDialogueLanguage>
{
public:
  SetDialogueLanguage(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params)
  : BT::RosServiceNode<dec_interfaces::srv::SetDialogueLanguage>(name, config, params) {}

  static BT::PortsList providedPorts();
  bool setRequest(Request::SharedPtr & request) override;
  BT::NodeStatus onResponseReceived(const Response::SharedPtr & response) override;
  BT::NodeStatus onFailure(BT::ServiceNodeErrorCode error) override;
};

/**
 * @class ConversationManagerNode
 * @brief Wraps dec_interfaces::action::ConversationManager.
 *
 * Output ports written from the action result:
 *   response   – full generated answer text
 *   intent     – classified intent (ASK_EXHIBIT_QUESTION | NAVIGATION_REQUEST |
 *                SOCIAL_SMALL_TALK | OFF_TOPIC | STOP | AFFIRMATIVE | NEGATIVE | …)
 *   confidence – LLM confidence in the intent (0.0 – 1.0)
 */
class ConversationManagerNode
  : public BT::RosActionNode<dec_interfaces::action::ConversationManager>
{
public:
  ConversationManagerNode(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params)
  : BT::RosActionNode<dec_interfaces::action::ConversationManager>(name, config, params) {}

  static BT::PortsList providedPorts();
  bool setGoal(Goal & goal) override;
  BT::NodeStatus onFeedback(const std::shared_ptr<const Feedback> feedback) override;
  BT::NodeStatus onResultReceived(const WrappedResult & result) override;
  BT::NodeStatus onFailure(BT::ActionNodeErrorCode error) override;
};

/**
 * @class SpeechWithFeedbackNode
 * @brief Wraps naoqi_bridge_msgs::action::SpeechWithFeedback
 */
class SpeechWithFeedbackNode
  : public BT::RosActionNode<naoqi_bridge_msgs::action::SpeechWithFeedback>
{
public:
  SpeechWithFeedbackNode(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params)
  : BT::RosActionNode<naoqi_bridge_msgs::action::SpeechWithFeedback>(name, config, params) {}

  static BT::PortsList providedPorts();
  bool setGoal(Goal & goal) override;
  BT::NodeStatus onFeedback(const std::shared_ptr<const Feedback> feedback) override;
  BT::NodeStatus onResultReceived(const WrappedResult & result) override;
  BT::NodeStatus onFailure(BT::ActionNodeErrorCode error) override;
};

/**
 * @class TTSNode
 * @brief Wraps dec_interfaces::action::TTS.
 *
 * Sends text to the /text_to_speech action server (text_to_speech node), which
 * synthesises audio via Kokoro or ElevenLabs and plays it through the
 * configured backend. Blocks until playback is complete.
 */
class TTSNode
  : public BT::RosActionNode<dec_interfaces::action::TTS>
{
public:
  TTSNode(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params)
  : BT::RosActionNode<dec_interfaces::action::TTS>(name, config, params) {}

  static BT::PortsList providedPorts();
  bool setGoal(Goal & goal) override;
  BT::NodeStatus onFeedback(const std::shared_ptr<const Feedback> feedback) override;
  BT::NodeStatus onResultReceived(const WrappedResult & result) override;
  BT::NodeStatus onFailure(BT::ActionNodeErrorCode error) override;
};

/**
 * @class StopAnimateBehavior
 * @brief Calls /animate_behavior/stop (std_srvs::srv::Trigger) to immediately stop
 *        animation.
 *
 * Returns SUCCESS if the service reports success, FAILURE otherwise.
 */
class StopAnimateBehavior
  : public BT::RosServiceNode<std_srvs::srv::Trigger>
{
public:
  StopAnimateBehavior(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params)
  : BT::RosServiceNode<std_srvs::srv::Trigger>(name, config, params) {}

  static BT::PortsList providedPorts();
  bool setRequest(Request::SharedPtr & request) override;
  BT::NodeStatus onResponseReceived(const Response::SharedPtr & response) override;
  BT::NodeStatus onFailure(BT::ServiceNodeErrorCode error) override;
};

/**
 * @class SetOvertAttention
 * @brief Calls /overt_attention/set_enabled (std_srvs::srv::SetBool) to enable or
 *        disable overt attention.
 *
 * Input port 'enabled' (bool): true = enable, false = disable. Returns
 * SUCCESS if the service confirms the change, FAILURE otherwise.
 */
class SetOvertAttention
  : public BT::RosServiceNode<std_srvs::srv::SetBool>
{
public:
  SetOvertAttention(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params)
  : BT::RosServiceNode<std_srvs::srv::SetBool>(name, config, params) {}

  static BT::PortsList providedPorts();
  bool setRequest(Request::SharedPtr & request) override;
  BT::NodeStatus onResponseReceived(const Response::SharedPtr & response) override;
  BT::NodeStatus onFailure(BT::ServiceNodeErrorCode error) override;
};

/**
 * @class SetBodyTurn
 * @brief Calls /overt_attention/set_base_turn_enabled (std_srvs::srv::SetBool):
 *        whether Pepper may turn its body to a visitor far to one side.
 *
 * Input port 'enabled' (bool). Otherwise as SetOvertAttention.
 */
class SetBodyTurn : public SetOvertAttention
{
public:
  using SetOvertAttention::SetOvertAttention;
  static BT::PortsList providedPorts();
};

/**
 * @class CallbackGuard
 * @brief Keeps a node's subscription callbacks from reaching it once it is gone.
 *
 * The executor runs subscription callbacks on its own threads, and rclcpp does
 * not wait for a running callback when a subscription is destroyed. So when a
 * tree is destroyed (on_configure replacing it, or a test ending), a callback
 * could still be writing into one of its nodes: storing a message released the
 * node's last one a second time, corrupting the heap. A callback made by wrap()
 * runs under the guard's lock and does nothing once the guard is destroyed; the
 * lock and the flag live as long as the callbacks.
 *
 * A node holds one as its last member, so that it is destroyed first, before
 * anything its callbacks use.
 */
class CallbackGuard
{
public:
  CallbackGuard() = default;
  CallbackGuard(const CallbackGuard &) = delete;
  CallbackGuard & operator=(const CallbackGuard &) = delete;

  /// Waits for a running callback, then lets none run.
  ~CallbackGuard()
  {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->open = false;
  }

  /// @p callback, run only while this guard exists.
  template<typename MsgT>
  std::function<void(std::shared_ptr<MsgT>)> wrap(
    std::function<void(std::shared_ptr<MsgT>)> callback) const
  {
    return [state = state_, callback = std::move(callback)](std::shared_ptr<MsgT> msg) {
             std::lock_guard<std::mutex> lock(state->mutex);
             if (state->open) {
               callback(std::move(msg));
             }
           };
  }

private:
  struct State
  {
    std::mutex mutex;
    bool open = true;
  };
  std::shared_ptr<State> state_ = std::make_shared<State>();
};

/**
 * @class ListenForSpeech
 * @brief Subscribes to /speech_event/text (standalone mode) and blocks (RUNNING)
 *        until a new transcription arrives after this node started, then returns
 *        SUCCESS.
 *
 * Requires speech_event running with action_server: false.
 */
class ListenForSpeech : public BT::StatefulActionNode
{
public:
  ListenForSpeech(
    const std::string & name,
    const BT::NodeConfig & config,
    std::shared_ptr<rclcpp::Node> node);

  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

private:
  std::shared_ptr<rclcpp::Node> node_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr sub_;
  std::string latestText_;
  bool newTextAvailable_ = false;
  std::mutex mutex_;
  CallbackGuard callbacks_;   ///< last: destroyed first (see CallbackGuard)
};

/**
 * @class SetSpeechListening
 * @brief Mutes or unmutes the speech recognition microphone.
 *
 * Calls /speech_event/set_enabled (std_srvs::srv::SetBool), e.g. disable during
 * TTS and re-enable after. Input port 'enabled' (bool): true = listen,
 * false = mute.
 */
class SetSpeechListening
  : public BT::RosServiceNode<std_srvs::srv::SetBool>
{
public:
  SetSpeechListening(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params)
  : BT::RosServiceNode<std_srvs::srv::SetBool>(name, config, params) {}

  static BT::PortsList providedPorts();
  bool setRequest(Request::SharedPtr & request) override;
  BT::NodeStatus onResponseReceived(const Response::SharedPtr & response) override;
  BT::NodeStatus onFailure(BT::ServiceNodeErrorCode error) override;
};

/**
 * @class CheckFaceDetected
 * @brief Subscribes to /face_detection/data and blocks (RUNNING) until face(s) are
 *        present, then returns SUCCESS.
 *
 * Never times out — runs indefinitely until condition is met.
 */
class CheckFaceDetected : public BT::StatefulActionNode
{
public:
  CheckFaceDetected(
    const std::string & name,
    const BT::NodeConfig & config,
    std::shared_ptr<rclcpp::Node> node);

  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

private:
  BT::NodeStatus checkLatestMessage();

  std::shared_ptr<rclcpp::Node> node_;
  rclcpp::Subscription<dec_interfaces::msg::FaceDetection>::SharedPtr sub_;
  dec_interfaces::msg::FaceDetection::SharedPtr latestMsg_;
  std::mutex mutex_;
  CallbackGuard callbacks_;   ///< last: destroyed first (see CallbackGuard)
};

/**
 * @class IsVisitorDiscovered
 * @brief Blocks (RUNNING) until at least one face appears on /face_detection/data.
 *
 * Returns FAILURE when the "timeout" port (seconds) expires without a face.
 */
class IsVisitorDiscovered : public BT::StatefulActionNode
{
public:
  IsVisitorDiscovered(
    const std::string & name,
    const BT::NodeConfig & config,
    std::shared_ptr<rclcpp::Node> node);

  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

private:
  std::shared_ptr<rclcpp::Node> node_;
  rclcpp::Subscription<dec_interfaces::msg::FaceDetection>::SharedPtr sub_;
  dec_interfaces::msg::FaceDetection::SharedPtr latestMsg_;
  rclcpp::Time deadline_;
  std::mutex mutex_;
  CallbackGuard callbacks_;   ///< last: destroyed first (see CallbackGuard)
};

/**
 * @class IsMutualGazeDiscovered
 * @brief Blocks (RUNNING) until mutual gaze is detected on /face_detection/data.
 *
 * Returns FAILURE when the "timeout" port (seconds) expires.
 */
class IsMutualGazeDiscovered : public BT::StatefulActionNode
{
public:
  IsMutualGazeDiscovered(
    const std::string & name,
    const BT::NodeConfig & config,
    std::shared_ptr<rclcpp::Node> node);

  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

private:
  std::shared_ptr<rclcpp::Node> node_;
  rclcpp::Subscription<dec_interfaces::msg::FaceDetection>::SharedPtr sub_;
  dec_interfaces::msg::FaceDetection::SharedPtr latestMsg_;
  rclcpp::Time deadline_;
  rclcpp::Time gazeStart_;     // when continuous mutual gaze began; zero if not currently gazing
  std::mutex mutex_;
  CallbackGuard callbacks_;   ///< last: destroyed first (see CallbackGuard)
};

/**
 * @class GetVisitorResponse
 * @brief Blocks (RUNNING) until a new transcription arrives on /speech_event/text.
 *
 * Returns FAILURE when the "timeout" port (seconds) expires without speech.
 * Writes the recognised text to the "visitor_response" output port.
 */
class GetVisitorResponse : public BT::StatefulActionNode
{
public:
  GetVisitorResponse(
    const std::string & name,
    const BT::NodeConfig & config,
    std::shared_ptr<rclcpp::Node> node);

  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

private:
  std::shared_ptr<rclcpp::Node> node_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr sub_;
  std::string latestText_;
  bool newTextAvailable_ = false;
  rclcpp::Time deadline_;
  std::mutex mutex_;
  CallbackGuard callbacks_;   ///< last: destroyed first (see CallbackGuard)
};

//=============================================================================
// Tour Loop Nodes  (SyncActionNode — no ROS, pure blackboard + KnowledgeManager)
//
// All four nodes share the blackboard key "exhibit_queue"
// (a std::vector<std::string> of location IDs in visit order).
//=============================================================================

/**
 * @class RetrieveListOfExhibits
 * @brief Reads KnowledgeManager::getTourSpecification().locationIds and writes the
 *        ordered vector to the "exhibit_list" output port (default key:
 *        exhibit_queue).
 *
 * Returns FAILURE if the tour specification is empty.
 */
class RetrieveListOfExhibits : public BT::SyncActionNode
{
public:
  RetrieveListOfExhibits(const std::string & name, const BT::NodeConfig & config)
  : BT::SyncActionNode(name, config) {}

  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;
};

/**
 * @class IsListWithExhibit
 * @brief Condition: returns SUCCESS if exhibit_queue is non-empty, FAILURE
 *        otherwise.
 *
 * Reads the queue via the "exhibit_list" input port (default key:
 * exhibit_queue).
 */
class IsListWithExhibit : public BT::SyncActionNode
{
public:
  IsListWithExhibit(const std::string & name, const BT::NodeConfig & config)
  : BT::SyncActionNode(name, config) {}

  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;
};

/**
 * @class SelectExhibit
 * @brief Selects the exhibit at the front of exhibit_queue.
 *
 * Looks up the corresponding LocationInfo in KnowledgeManager and writes 8
 * blackboard keys consumed by NavigateToLocation and PresentExhibit:
 *   {exhibit_speech}         ← LocationInfo.gestureMessage
 *   {exhibit_closing_speech} ← LocationInfo.closingMessage
 *   {exhibit_goal_x/y/theta} ← LocationInfo.robotPose
 *   {exhibit_location_x/y/z} ← LocationInfo.gestureTarget
 * Does NOT pop the queue — that is deferred to PopExhibitFromList.
 */
class SelectExhibit : public BT::SyncActionNode
{
public:
  SelectExhibit(const std::string & name, const BT::NodeConfig & config)
  : BT::SyncActionNode(name, config) {}

  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;
};

/**
 * @class PopExhibitFromList
 * @brief Removes the front entry from exhibit_queue and writes the remaining count
 *        to the "remaining_count" output port.
 *
 * Always returns SUCCESS.
 */
class PopExhibitFromList : public BT::SyncActionNode
{
public:
  PopExhibitFromList(const std::string & name, const BT::NodeConfig & config)
  : BT::SyncActionNode(name, config) {}

  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;
};

//=============================================================================
// Utility Nodes  (SyncActionNode — no ROS, pure blackboard/logging)
//=============================================================================

/**
 * @class LogEvent
 * @brief Logs a message at the requested level (debug | info | warn | error).
 *
 * Always returns SUCCESS.
 */
class LogEvent : public BT::SyncActionNode
{
public:
  LogEvent(const std::string & name, const BT::NodeConfig & config)
  : BT::SyncActionNode(name, config) {}

  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;
};

/**
 * @class SetBlackboardValue
 * @brief Writes a string value to an arbitrary blackboard key.
 *
 * Always returns SUCCESS.
 */
class SetBlackboardValue : public BT::SyncActionNode
{
public:
  SetBlackboardValue(const std::string & name, const BT::NodeConfig & config)
  : BT::SyncActionNode(name, config) {}

  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;
};

/**
 * @class CheckBlackboard
 * @brief Reads blackboard key "key" and compares its string value to "expected".
 *
 * Returns SUCCESS on match, FAILURE otherwise.
 */
class CheckBlackboard : public BT::SyncActionNode
{
public:
  CheckBlackboard(const std::string & name, const BT::NodeConfig & config)
  : BT::SyncActionNode(name, config) {}

  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;
};

/**
 * @brief The visitor's answer from conversation_manager's classification:
 * "yes" (AFFIRMATIVE), "no" (NEGATIVE), else "unclear". Only when the
 * intent is missing or UNKNOWN, a reply of exactly "yes" or "no" counts.
 */
namespace behavior_controller
{
std::string classifyVisitorAnswer(const std::string & intent, const std::string & response);

/**
 * @brief A plain yes or no in the visitor's own words, without the LLM: "yes",
 * "no", or "unclear". Also works when conversation_manager cannot classify (no
 * network, no API credit). Strict about yes, which makes Pepper drive: a short
 * sentence that starts with one and holds no negative.
 */
std::string plainVisitorAnswer(const std::string & utterance);
}  // namespace behavior_controller

/**
 * @class IsVisitorResponseYes
 * @brief Sends the raw visitor utterance to ConversationManager.
 *
 * The system prompt classifies AFFIRMATIVE utterances with answer="yes" and
 * NEGATIVE with answer="no". Returns SUCCESS if response == "yes", FAILURE
 * otherwise. A plain yes or no (plainVisitorAnswer()) decides before the
 * classification, and alone if conversation_manager fails.
 */
class IsVisitorResponseYes
  : public BT::RosActionNode<dec_interfaces::action::ConversationManager>
{
public:
  IsVisitorResponseYes(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params)
  : BT::RosActionNode<dec_interfaces::action::ConversationManager>(name, config, params) {}

  static BT::PortsList providedPorts();
  bool setGoal(Goal & goal) override;
  BT::NodeStatus onFeedback(const std::shared_ptr<const Feedback> feedback) override;
  BT::NodeStatus onResultReceived(const WrappedResult & result) override;
  BT::NodeStatus onFailure(BT::ActionNodeErrorCode error) override;

private:
  // Sets {answer} and returns SUCCESS for "yes", without conversation_manager.
  BT::NodeStatus decideWithoutLlm(const std::string & why);
};

//=============================================================================
// Function Declarations
//=============================================================================
namespace behavior_controller
{

/**
 * @brief Build and register all ROS2-aware and custom BehaviorTree nodes,
 *        load the XML file for the given scenario, and return a ready-to-tick tree.
 *
 * This function creates a BehaviorTreeFactory, registers all custom nodes
 * (both RosServiceNode-based and BtActionNode-based), and loads the XML
 * behavior tree definition for the specified scenario on
 * createRootBlackboard(), so the knowledge base must be loaded first.
 *
 * @param scenario      Base name (without ".xml") of the tree file under data/
 * @param node_handle   Shared pointer to your ROS2 node (used by all BT nodes)
 * @return BT::Tree     The fully constructed behavior tree
 * @throws std::runtime_error if the XML file cannot be found or loaded, or
 *         the knowledge base is not loaded
 */
BT::Tree initializeTree(
  const std::string & scenario,
  std::shared_ptr<rclcpp::Node> node_handle);

/**
 * @brief Register every custom BehaviorTree node type with a factory.
 *
 * The ROS action and service wrappers share @p params (node handle and
 * server timeouts); the topic-driven stateful nodes subscribe through the
 * same node. initializeTree() calls this; tests call it to build trees from
 * any XML against the same registrations.
 *
 * @param factory  Factory to register the node types with
 * @param params   Node handle and timeouts for the ROS-backed nodes
 * @throws std::runtime_error if params.nh holds no node
 */
void registerNodes(BT::BehaviorTreeFactory & factory, const BT::RosNodeParams & params);

/**
 * @brief Root blackboard for a scenario tree.
 *
 * Holds every utility phrase of the culture knowledge base under its phrase
 * ID, so the XML can say one as {welcome_speech}. initializeTree() builds
 * its tree on it.
 *
 * @throws std::runtime_error if the knowledge base is not loaded
 */
BT::Blackboard::Ptr createRootBlackboard();

/**
 * @brief Validate the format of an environment knowledge base YAML file.
 *
 * Checks that all required top-level keys exist, that every location referenced
 * in tour_specification has a corresponding entry in locations, and that each
 * location entry contains all mandatory fields with legal values:
 *   - robot_location_description  (non-empty string)
 *   - robot_location_pose         (map: x, y numeric; theta in [0, 360])
 *   - gesture_target              (map: x, y, z numeric; z in [0, 3] m)
 *   - gesture_message_english     (string, may be empty)
 *   - closing_message_english     (string, optional)
 *   - cultural_knowledge          (non-empty sequence of non-empty strings)
 *
 * Errors are logged via RCLCPP_ERROR and the function returns false on the
 * first structural violation, or after collecting all field-level errors.
 *
 * @param filePath  Absolute path to the YAML file to validate
 * @return true if the file is fully valid, false otherwise
 */
[[nodiscard]] bool validateEnvironmentKnowledgeBase(const std::string & filePath);

//=============================================================================
// Utility Functions
//=============================================================================

/**
 * @brief Log system information (available services/topics and active config)
 * @param node The ROS2 node to query
 */
void logSystemInfo(std::shared_ptr<rclcpp::Node> node);

/**
 * @brief Check if a file exists at the given path
 * @param filepath Path to the file
 * @return true if file exists and is readable, false otherwise
 */
[[nodiscard]] bool fileExists(const std::string & filepath);

/**
 * @brief Get absolute path to a file relative to the package share directory
 * @param relativePath Path relative to the package data/ directory
 * @return Absolute path to the file
 */
std::string getPackageDataPath(const std::string & relativePath);

/**
 * @brief Print node name, namespace, and fully-qualified name to logs
 * @param node The ROS2 node
 */
void printNodeInfo(std::shared_ptr<rclcpp::Node> node);

/**
 * @brief Convert BehaviorTree NodeStatus to a human-readable string
 * @param status The NodeStatus to convert
 * @return String representation ("SUCCESS", "FAILURE", "RUNNING", "IDLE", "UNKNOWN")
 */
std::string nodeStatusToString(BT::NodeStatus status);

}  // namespace behavior_controller

//=============================================================================
// BehaviorControllerNode
//
// Lifecycle state machine:
//   UNCONFIGURED → on_configure:  load config + knowledge base, build BT tree
//   INACTIVE     → on_activate:   start 50 Hz tick timer
//   ACTIVE       → on_deactivate: cancel tick timer (tree stays built)
//   INACTIVE     → on_cleanup:    halt + destroy BT tree
//   any          → on_shutdown:   cancel timer + halt tree
//
// Why a companion bt_node_?
//   BT::RosNodeParams requires std::shared_ptr<rclcpp::Node>.
//   rclcpp_lifecycle::LifecycleNode does NOT inherit rclcpp::Node, so it
//   cannot be passed directly.  bt_node_ is a plain rclcpp::Node used
//   exclusively for BT action/service clients and topic subscriptions.
//   Both lc_node and bt_node_ are added to the MultiThreadedExecutor in main().
//=============================================================================

/**
 * @class BehaviorControllerNode
 * @brief ROS2 lifecycle node for executing mission behavior trees.
 *
 * Loads the scenario configuration and knowledge base, builds the
 * BehaviorTree.CPP tour-guide tree, and ticks it at 50 Hz once activated.
 * Owns a companion plain rclcpp::Node (bt_node_) for the BT action/service
 * clients and topic subscriptions, since LifecycleNode does not inherit
 * rclcpp::Node.
 */
class BehaviorControllerNode : public rclcpp_lifecycle::LifecycleNode
{
public:
  using CallbackReturn =
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

  BehaviorControllerNode();

  /// Expose the companion node so main() can add it to the executor.
  rclcpp::Node::SharedPtr get_bt_node() const {return bt_node_;}

  /** @brief Read the parameters and knowledge base and build the behavior tree. */
  CallbackReturn on_configure(const rclcpp_lifecycle::State & state) override;

  /** @brief Start the 50 Hz behavior-tree tick timer. */
  CallbackReturn on_activate(const rclcpp_lifecycle::State & state) override;

  /** @brief Cancel the tick timer; the tree stays built. */
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State & state) override;

  /** @brief Halt and destroy the behavior tree. */
  CallbackReturn on_cleanup(const rclcpp_lifecycle::State & state) override;

  /** @brief Cancel the tick timer and halt the tree from any state. */
  CallbackReturn on_shutdown(const rclcpp_lifecycle::State & state) override;

private:
  /// Companion plain node — used by all BT nodes (BT::RosNodeParams,
  /// StatefulActionNode subscriptions, etc.)
  rclcpp::Node::SharedPtr bt_node_;

  /// The live behavior tree (empty until on_configure succeeds).
  BT::Tree tree_;

  /// 50 Hz tick timer — created in on_activate, cancelled in on_deactivate.
  rclcpp::TimerBase::SharedPtr tick_timer_;

  /// Guard: true only after initializeTree() succeeds inside on_configure.
  bool tree_initialized_ = false;

  /// Publishes the tree and its node statuses for bt_viewer (tree_monitor_enabled).
  /// Declared after tree_, so it is destroyed first: it subscribes to the
  /// tree's nodes.
  std::unique_ptr<behavior_controller::TreeStatePublisher> tree_monitor_;
};
