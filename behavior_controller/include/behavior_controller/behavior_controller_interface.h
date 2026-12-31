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
#include <map>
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
#include "dec_interfaces/msg/age_gender.hpp"
#include "dec_interfaces/msg/face_detection.hpp"
#include "dec_interfaces/msg/person_detection.hpp"
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
// naoqi_bridge_msgs actions
#include "naoqi_bridge_msgs/action/speech_with_feedback.hpp"
// Actions
#include "dec_interfaces/action/tts.hpp"
#include "dec_interfaces/action/seek_visitors.hpp"
#include "dec_interfaces/action/gesture.hpp"
#include "dec_interfaces/action/animate_behavior.hpp"
#include "dec_interfaces/action/speech_recognition.hpp"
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
  /// gesture_message_english_child / _older, closing_message_english_child /
  /// _older (optional): the messages for that age group, by "child", "older".
  std::map<std::string, std::string> gestureMessageByAge;
  std::map<std::string, std::string> closingMessageByAge;
  /// cultural_knowledge: the culture knowledge base keys the stop uses.
  std::vector<std::string> culturalKnowledge;
  /// image (optional): the exhibit's picture for the tablet, a path in the
  /// tablet page's folder (tablet_display/html), e.g. "images/roomba.jpg".
  std::string image;
  /// second_message_english (optional; _child / _older by age): said after
  /// the closing message, about the stop's second project; "" when absent.
  std::string secondMessage;
  std::map<std::string, std::string> secondMessageByAge;
  /// second_image (optional): the tablet's picture from the start of
  /// secondMessage, so the picture changes as Pepper turns to that project.
  std::string secondImage;
  /// bridge_message_english (optional; _child / _older by age): said while
  /// Pepper drives to the stop, after "follow me", leading on to it; "" when
  /// absent (then drive_speech, as on any drive).
  std::string bridgeMessage;
  std::map<std::string, std::string> bridgeMessageByAge;
  /// point_at_exhibit (optional, true when absent): false describes the
  /// exhibit without turning to it and pointing (a booth right beside the
  /// stop: user, 2026-12-29).
  bool pointAtExhibit = true;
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
 * @brief How Pepper adapts its speech to a visitor's estimated age and gender
 *        (face_detection's age_gender_detection; see GetVisitorProfile).
 *
 * The estimates are not calibrated against what visitors report, so a title
 * ("sir", "madam") is used only when gendered_address is on and the estimate
 * is both confident and repeated; otherwise Pepper's wording is neutral.
 */
struct VisitorAdaptation
{
  /// Say "sir" / "madam" (the culture knowledge base's title_male/female).
  bool genderedAddress = false;
  /// Mean probability of the gender over the person's last estimates.
  double titleMinConfidence = 0.99;
  /// Estimates of the person needed before a title is used.
  int titleMinEstimates = 3;
  /// Younger than this (years): child.
  double childMaxAge = 13.0;
  /// This age (years) or older: older.
  double olderMinAge = 60.0;
  /// Speech volume for an older visitor, relative to the configured one.
  double olderVolumeScale = 1.0;
};

/**
 * @brief How the tours treat their visitor (configuration file or ROS
 *        parameters). createRootBlackboard() puts the values on the tours'
 *        blackboard; RecordTour reads tourLogDirectory.
 */
struct TourFlow
{
  /// Greet only a visitor who makes eye contact within this distance (m).
  double greetDistance = 2.0;
  /// With a greeting_pose: notice, from the standby pose (the dock), a
  /// visitor who makes eye contact within this distance (m), and come to the
  /// front for them (user, 2026-12-28: from the dock, visitors are seen at
  /// the entrance). Without one, greetDistance is used.
  double noticeDistance = 6.0;
  /// At each stop, speak once someone is within this distance (m).
  double followDistance = 1.5;
  /// Seconds to wait at a stop for the visitor, before asking and again after.
  double visitorWait = 10.0;
  /// Seconds a tour may take: no new stop after that (0: no limit).
  double tourTimeLimit = 1200.0;
  /// Seconds a stop may take: no more questions after that (0: no limit).
  double stopTimeLimit = 300.0;
  /// Engage no visitor below this battery charge, in percent (0: no check).
  int minBatteryPercent = 20;
  /// tours.csv, one line per tour, goes here; "" turns the record off.
  std::string tourLogDirectory = "~/.ros/tours";
};

/**
 * @brief One switch per cultural norm the tours follow (CSSR4Africa D1.2), so
 * a study can compare adapted with non-adapted behaviour. Off gives what a
 * robot without the norm would do.
 */
struct CulturalNorms
{
  /// Greet with both hands raised and a slight bow (2-9, 2-10, 2-16, 2-17);
  /// off: a wave.
  bool greetingBow = true;
  /// Bow slightly to thank: at the goodbye and when the visitor says thank
  /// you (3-21); off: a wave at the goodbye, nothing for thanks.
  bool gratitudeBow = true;
  /// Bow slightly at a stop whose cultural_knowledge has BowExtentRespect
  /// (3-23).
  bool respectBow = true;
  /// Nod when the visitor agrees to the tour (3-22) and while preparing the
  /// answer to their question (3-26).
  bool nod = true;
  /// After eye contact, listen for pause_duration before greeting, so the
  /// visitor can greet first (turn_taking_initiation_order WAIT).
  bool visitorGreetsFirst = true;
  /// Point with the right hand only (2-8): turn until the exhibit is on the
  /// right; off (the default, user 2026-12-28): either hand, the nearer one.
  bool rightHandPointing = false;
  /// A preamble before the tour question ("It is nice to meet you. How are
  /// you?", 2-22) and a social phrase at the goodbye (2-25).
  bool socialPhrases = true;
  /// A formal title (2-21): "honoured guest" (title_neutral), "honoured
  /// guests" for a group, when no gendered title is said; not to a child.
  /// Off by default: Pepper then says no title.
  bool formalTitle = false;
  /// At least pause_duration seconds between the visitor's last word and
  /// the answer (3-10), counting the time already spent on it.
  bool answerPause = true;
};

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
  /// The page on Pepper's tablet is there (tablet_display): the tours show
  /// views on it and take its Yes/No buttons.
  bool isTabletEnabled() const {return tablet;}
  /// Age and gender adaptation of Pepper's speech.
  const VisitorAdaptation & getVisitorAdaptation() const {return visitorAdaptation;}
  /// Distances, waits, limits and the tour record.
  const TourFlow & getTourFlow() const {return tourFlow;}
  /// The switches of the cultural norms.
  const CulturalNorms & getCulturalNorms() const {return culturalNorms;}
  /// "rw": greet with "Muraho" and thank with "Murakoze" (Kinyarwanda);
  /// "en" (anything else): "Hello" and "Thank you". The rest is English.
  const std::string & getLanguage() const {return language;}

private:
  ConfigManager() = default;
  bool verbose = false;
  std::string scenarioSpecification = "lab_tour";
  std::string cultureKnowledgeBasePath = "cultureKnowledgeBase.yaml";
  std::string environmentKnowledgeBasePath = "labEnvironmentKnowledgeBase.yaml";
  double visitorCooldown = 15.0;
  bool tablet = true;
  VisitorAdaptation visitorAdaptation;
  TourFlow tourFlow;
  CulturalNorms culturalNorms;
  std::string language = "en";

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
  /// Where Pepper comes to greet a visitor it has seen from the standby pose
  /// (the dock, at the DEC): the environment knowledge base's greeting_pose,
  /// theta in degrees. None when it has none: Pepper greets at the standby
  /// pose and starts the tour from there.
  std::optional<RobotPose> getGreetingPose() const {return greetingPose;}
  /// The environment knowledge base's idle_animation (default true): false
  /// skips the tours' AnimateBehavior/StopAnimateBehavior (blackboard
  /// {idle_animation}).
  bool isIdleAnimationEnabled() const {return idleAnimation;}
  /// The culture knowledge base's values (bow_extent_greeting: "10", ...):
  /// every top-level scalar, as text.
  const std::map<std::string, std::string> & getCultureValues() const {return cultureValues;}

private:
  KnowledgeManager() = default;
  /// Adds a knowledge base's utility_phrases, replacing phrases already read.
  /// A replaced phrase loses the age variants (_child, _older) read with it:
  /// they belong to the text that is gone.
  void readUtilityPhrases(const YAML::Node & knowledgeBase);

  std::unordered_map<std::string, std::string> utilityPhrases;
  std::map<std::string, std::string> cultureValues;
  std::unordered_map<std::string, LocationInfo> locations;
  std::optional<TourSpec> tourSpec;
  RobotPose standbyPose{4.0, 6.8, 90.0};
  std::optional<RobotPose> greetingPose;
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
 * @class SeekVisitors
 * @brief Wraps dec_interfaces::action::SeekVisitors (overt_attention): look
 *        for visitors around where Pepper faces and turn the body to them.
 *        SUCCESS when someone was found, FAILURE when nobody was.
 */
class SeekVisitorsNode
  : public BT::RosActionNode<dec_interfaces::action::SeekVisitors>
{
public:
  SeekVisitorsNode(
    const std::string & name,
    const BT::NodeConfig & config,
    const BT::RosNodeParams & params)
  : BT::RosActionNode<dec_interfaces::action::SeekVisitors>(name, config, params) {}

  static BT::PortsList providedPorts();
  bool setGoal(Goal & goal) override;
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

namespace behavior_controller
{
/**
 * @brief Which line Pepper says during a drive, from Nav2's feedback.
 *
 * update() takes each feedback and returns the line to say now, or "":
 * "recovery" when Nav2 has started another recovery; "blocked" when Pepper
 * has neither come closer to the goal nor moved for blockedAfter seconds;
 * "on_the_way" once per drive, onTheWayAfter seconds in, with at least
 * onTheWayMinDistance still to go. Lines are at least minGap seconds apart.
 * Turning on the spot counts as moving, so the turn at the start of a drive
 * is not taken for being blocked.
 */
class DriveCommentary
{
public:
  double onTheWayAfter = 4.0;
  double onTheWayMinDistance = 2.0;
  double blockedAfter = 6.0;
  double minGap = 10.0;

  /// A new drive: forget the last one.
  void reset() {started_ = false;}

  /// @p time in seconds, @p distance the path still to go (m, 0 when Nav2
  /// has no path yet), @p recoveries Nav2's count so far, the robot's pose.
  std::string update(
    double time, double distance, int recoveries, double x, double y, double yaw);

private:
  bool started_ = false;
  bool saidOnTheWay_ = false;
  double start_ = 0.0;
  double lastProgress_ = 0.0;
  double lastSaid_ = 0.0;
  double bestDistance_ = 0.0;
  int recoveries_ = 0;
  double x_ = 0.0;
  double y_ = 0.0;
  double yaw_ = 0.0;
};
}  // namespace behavior_controller

/**
 * @class Navigate
 * @brief Wraps nav2_msgs::action::NavigateToPose  →  Nav2 /navigate_to_pose server
 *
 * With drive_speech, recovery_speech and blocked_speech set, Pepper says
 * them while it drives (DriveCommentary), through /text_to_speech, without
 * waiting for them: the drive goes on.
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

private:
  /// Sends @p text to /text_to_speech and does not wait for it.
  void say(const std::string & text);

  behavior_controller::DriveCommentary commentary_;
  std::chrono::steady_clock::time_point driveStart_;
  rclcpp_action::Client<dec_interfaces::action::TTS>::SharedPtr ttsClient_;
};

/**
 * @brief How far to turn (radians, counter-clockwise positive) so that
 *        @p bearing is at most @p within to the side of the heading, the short
 *        way round: 0 when it already is, or when only a few degrees are missing.
 *        With @p rightSide, @p bearing must end up on the right, 10 degrees to
 *        @p within from the heading, where the right arm points (CSSR4Africa
 *        D1.2 2-8: not the left hand); Pepper turns 5 degrees past the edge.
 */
double turnNeeded(double heading, double bearing, double within, bool rightSide = false);

/**
 * @class TurnTo
 * @brief Turns Pepper on the spot: nav2_msgs::action::Spin  →  Nav2 /spin server
 *
 * Turns to the map heading "heading" (radians), or towards the map point
 * (target_x, target_y) when those are given, and only until that direction is
 * at most "within_deg" to one side. The turn starts from where Pepper stands
 * now (TF map -> base_footprint), so a turn cut short does not add up with the
 * next one. SUCCESS at once, without a goal, when no turn is needed.
 * "turn_deg" turns by that much from the current heading instead (positive:
 * counter-clockwise; 180: turn around).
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
 * With "max_distance", only a face that close counts (its depth, else the
 * size of its box). With "include_persons", a person on
 * /person_detection/data counts too (only with a known depth when
 * max_distance is set): someone looking at an exhibit shows no face.
 * A detection older than a second counts as nobody.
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
  /// Whether the latest detections show someone, by the ports.
  bool someoneThere();

  std::shared_ptr<rclcpp::Node> node_;
  rclcpp::Subscription<dec_interfaces::msg::FaceDetection>::SharedPtr sub_;
  rclcpp::Subscription<dec_interfaces::msg::PersonDetection>::SharedPtr personSub_;
  dec_interfaces::msg::FaceDetection::SharedPtr latestMsg_;
  dec_interfaces::msg::PersonDetection::SharedPtr latestPersons_;
  std::chrono::steady_clock::time_point faceTime_;
  std::chrono::steady_clock::time_point personTime_;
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
 * @class GetVisitorProfile
 * @brief Adapts Pepper's speech to the visitor's estimated age and gender.
 *
 * The visitor is the nearest face with mutual gaze on /face_detection/data
 * (else the nearest face); its estimate comes from
 * /face_detection/age_gender_results. Waits up to "timeout" seconds for an
 * estimate (one, or titleMinEstimates when gendered_address is on), and not
 * at all when nothing publishes estimates (age_gender:=false). Then, on the
 * root blackboard:
 *   {visitor_age_group}    "child", "adult", "older", or "" (no estimate)
 *   {visitor_title}        "sir"/"madam" (title_male/title_female), else ""
 *   {visitor_volume_scale} olderVolumeScale for an older visitor, else 1.0
 * and every utility phrase P with a variant P_<age group> is set to that
 * variant, every other one back to its own text. TTS reads the title and
 * volume itself. Always SUCCESS: a tour goes on with neutral speech.
 */
class GetVisitorProfile : public BT::StatefulActionNode
{
public:
  GetVisitorProfile(
    const std::string & name,
    const BT::NodeConfig & config,
    std::shared_ptr<rclcpp::Node> node);

  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override {}

private:
  /// The visitor's latest estimate, if any.
  std::optional<dec_interfaces::msg::AgeGender> visitorEstimate();
  BT::NodeStatus finish();

  std::shared_ptr<rclcpp::Node> node_;
  rclcpp::Subscription<dec_interfaces::msg::FaceDetection>::SharedPtr faceSub_;
  rclcpp::Subscription<dec_interfaces::msg::AgeGender>::SharedPtr estimateSub_;
  dec_interfaces::msg::FaceDetection::SharedPtr latestFaces_;
  std::unordered_map<std::string, dec_interfaces::msg::AgeGender> estimates_;
  rclcpp::Time deadline_;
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
 * exhibit_queue). "min_count": SUCCESS only with at least that many.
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
 * Looks up the corresponding LocationInfo in KnowledgeManager and writes these
 * blackboard keys consumed by NavigateToLocation and PresentExhibit:
 *   {exhibit_speech}         ← LocationInfo.gestureMessage
 *   {exhibit_closing_speech} ← LocationInfo.closingMessage
 *   {exhibit_second_speech}  ← LocationInfo.secondMessage
 *   {exhibit_second_image}   ← LocationInfo.secondImage
 *   {exhibit_bridge_speech}  ← LocationInfo.bridgeMessage
 *   {exhibit_point}          ← LocationInfo.pointAtExhibit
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

/// What GetVisitorProfile sets for one visitor.
struct VisitorProfile
{
  std::string ageGroup;      ///< "child", "adult", "older", or "" (unknown)
  std::string title;         ///< "" (neutral) or the title to say
  double volumeScale = 1.0;
};

/**
 * @brief The profile for a visitor's estimate (none: unknown, neutral).
 *
 * A title only for an adult or older visitor, when genderedAddress is on and
 * the estimate has at least titleMinEstimates estimates at a mean
 * probability of at least titleMinConfidence. @p titleMale / @p titleFemale
 * are the culture knowledge base's words.
 */
VisitorProfile visitorProfile(
  const std::optional<dec_interfaces::msg::AgeGender> & estimate,
  const VisitorAdaptation & rules, const std::string & titleMale,
  const std::string & titleFemale);

/**
 * @brief @p text with "{title}" replaced by @p title. Without a title the
 * placeholder goes, with the space or ", " before it: "Hello {title}!"
 * becomes "Hello!", "Thank you, {title}." becomes "Thank you."
 */
std::string fillTitle(const std::string & text, const std::string & title);

/// Separates a phrase's wordings: a phrase given as a list in the knowledge
/// base is kept as its wordings joined by this.
constexpr const char * kVariantSeparator = "||";

/**
 * @brief The wordings of @p text: its parts between kVariantSeparator,
 * trimmed; @p text itself when it has only one.
 */
std::vector<std::string> phraseVariants(const std::string & text);

/**
 * @brief The wording of @p text to say now: each use of the same phrase says
 * the next of its wordings in turn (user, 2026-12-29: the same words at
 * every booth sounded repetitive). A phrase with one wording is returned as
 * it is.
 */
std::string nextVariant(const std::string & text);

/// Every phrase starts again from its first wording (when a knowledge base is loaded).
void resetVariants();

/**
 * @brief How many faces in @p faces are within @p maxDistance (m): the
 *        visitors Pepper is talking to. A face of unknown distance counts.
 */
int visitorCount(const dec_interfaces::msg::FaceDetection & faces, double maxDistance);

/**
 * @brief The title to address the visitors with: for a group (@p count > 1)
 *        @p neutralGroup when @p formal, else none; for one visitor the
 *        @p gendered title when there is one, else @p neutral when @p formal
 *        and the visitor is not a child (CSSR4Africa D1.2 2-21).
 */
std::string addressTitle(
  const std::string & gendered, const std::string & ageGroup, int count, bool formal,
  const std::string & neutral, const std::string & neutralGroup);

/**
 * @brief The JSON message for the tablet page (tablet_display): the @p view
 *        to show ("welcome", "exhibit", "question", "goodbye", "idle"; "" keeps
 *        the page's), with its @p title, @p text and @p image (a path in the
 *        page's folder), and @p buttons as "Label=answer|Label=answer"
 *        (a label alone answers with itself). Empty fields are left out.
 */
std::string tabletMessage(
  const std::string & view, const std::string & title, const std::string & text,
  const std::string & image, const std::string & buttons);

/**
 * @brief The text of utility phrase @p phraseId for @p ageGroup: its variant
 * "<phraseId>_<ageGroup>" when @p phrases has one, else its own text.
 */
std::string phraseForAgeGroup(
  const std::unordered_map<std::string, std::string> & phrases, const std::string & phraseId,
  const std::string & ageGroup);

/**
 * @brief What the visitor asks for between two stops, from their words:
 * "stop" (end the tour), "skip" (the next stop), "repeat" (the description),
 * "continue" (no, go on, or nothing heard), "thanks" (a thank you, and go
 * on), "yes" (a bare yes: they have a question) or "question" (anything
 * else, for conversation_manager).
 */
std::string tourRequest(const std::string & utterance);

/// Distance (m) of face @p i: its depth, else focal * real width / box width;
/// 0 when neither is known.
double faceDistance(
  const dec_interfaces::msg::FaceDetection & faces, size_t i, double focalLengthPx,
  double faceWidthM);

/// Whether person @p i is within @p maxDistance (m; 0 = no limit). With a
/// depth it is measured; without one (Pepper's own camera) its box must be at
/// least @p closeHeight of @p imageHeightPx tall: close up a body fills the
/// image height, so this stands in for the distance. On RealSense recordings
/// (same image height, 43 deg vs Pepper's 44 deg) a box 75% of the height was
/// within 1.5 m in 92% of frames and beyond 1.5 m in 4%; 0.73 is that scaled
/// to Pepper's front camera.
bool personIsClose(
  const dec_interfaces::msg::PersonDetection & persons, size_t i, double maxDistance,
  double imageHeightPx, double closeHeight);

/// Battery charge in percent from naoqi_driver's /diagnostics, if it is there.
std::optional<int> batteryPercent(const diagnostic_msgs::msg::DiagnosticArray & diagnostics);

/// One tour, as RecordTour writes it.
struct TourRecord
{
  double start = 0.0;       ///< seconds since the epoch
  double duration = 0.0;    ///< seconds
  /// The tours' {tour_end}: "declined", "failed", "visitor_left", "stopped",
  /// "time_up", or "completed".
  std::string outcome;
  int exhibitsShown = 0;
  int exhibitsSkipped = 0;  ///< skipped at the visitor's request
  int exhibitsFailed = 0;   ///< not reached
  int questions = 0;
};

/// tours.csv's header line, without its newline.
extern const char kTourRecordHeader[];

/// @p record as a tours.csv line, without its newline.
std::string tourRecordLine(const TourRecord & record);

/// Appends @p record to @p directory/tours.csv ("~" is the home directory),
/// with the header when the file is new. False with @p error on failure.
bool appendTourRecord(
  const std::string & directory, const TourRecord & record, std::string & error);
}  // namespace behavior_controller

/**
 * @class IsRobotNear
 * @brief SUCCESS when Pepper stands within "within" metres of (x, y) on the
 *        map (TF map -> base_footprint); FAILURE otherwise or when unknown.
 */
class IsRobotNear : public BT::SyncActionNode
{
public:
  IsRobotNear(
    const std::string & name, const BT::NodeConfig & config,
    std::shared_ptr<tf2_ros::Buffer> tf_buffer)
  : BT::SyncActionNode(name, config), tf_buffer_(std::move(tf_buffer)) {}

  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
};

/**
 * @class ClassifyTourRequest
 * @brief Sets "request" to tourRequest() of "utterance". Always SUCCESS.
 */
class ClassifyTourRequest : public BT::SyncActionNode
{
public:
  ClassifyTourRequest(const std::string & name, const BT::NodeConfig & config)
  : BT::SyncActionNode(name, config) {}

  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;
};

/**
 * @class StartTimer
 * @brief Writes the time now (seconds on a steady clock, which the wall
 * clock's steps do not move) to "time", for IsTimeLeft and RecordTour. SUCCESS.
 */
class StartTimer : public BT::SyncActionNode
{
public:
  StartTimer(const std::string & name, const BT::NodeConfig & config)
  : BT::SyncActionNode(name, config) {}

  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;
};

/**
 * @class IsTimeLeft
 * @brief SUCCESS while less than "limit" seconds have passed since "since"
 *        (a StartTimer time); always with a limit of 0.
 */
class IsTimeLeft : public BT::SyncActionNode
{
public:
  IsTimeLeft(const std::string & name, const BT::NodeConfig & config)
  : BT::SyncActionNode(name, config) {}

  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;
};

/**
 * @class TabletDisplay
 * @brief Shows a view on Pepper's tablet: publishes tabletMessage() on
 *        /naoqi_driver/tablet/display (naoqi_driver's tablet bridge passes it
 *        to the page). Always SUCCESS: a tour goes on without a tablet.
 *
 * Ports: view, title, text, image, buttons (see tabletMessage()). {title}
 * in title and text becomes the visitor's title, as in TTS.
 */
class TabletDisplay : public BT::SyncActionNode
{
public:
  TabletDisplay(
    const std::string & name, const BT::NodeConfig & config,
    std::shared_ptr<rclcpp::Node> node);

  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_;
};

/**
 * @class TabletAnswer
 * @brief Waits for an answer from the tablet page (a button), on
 *        /naoqi_driver/tablet/answer: SUCCESS with it in "answer" when one
 *        comes after the node starts, FAILURE after "timeout" seconds.
 *        Meant to run beside SpeechRecognition: whichever answers first.
 */
class TabletAnswer : public BT::StatefulActionNode
{
public:
  TabletAnswer(
    const std::string & name, const BT::NodeConfig & config,
    std::shared_ptr<rclcpp::Node> node);

  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override {}

private:
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr sub_;
  std::mutex mutex_;
  unsigned received_ = 0;       // answers received so far
  std::string latest_;
  unsigned seenAtStart_ = 0;
  double deadline_ = 0.0;       // steadySeconds()
  CallbackGuard callbacks_;   ///< last: destroyed first (see CallbackGuard)
};

/**
 * @class WaitSince
 * @brief RUNNING until "seconds" have passed since "since" (a StartTimer
 *        time), then SUCCESS; at once when they already have.
 */
class WaitSince : public BT::StatefulActionNode
{
public:
  WaitSince(const std::string & name, const BT::NodeConfig & config)
  : BT::StatefulActionNode(name, config) {}

  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override {return onRunning();}
  BT::NodeStatus onRunning() override;
  void onHalted() override {}
};

/**
 * @class IsBatteryOk
 * @brief FAILURE when naoqi_driver's /diagnostics report a charge below
 *        "min_percent"; SUCCESS otherwise, also with no report in the last
 *        10 s (no driver: the simulation) or min_percent 0.
 */
class IsBatteryOk : public BT::SyncActionNode
{
public:
  IsBatteryOk(
    const std::string & name, const BT::NodeConfig & config, std::shared_ptr<rclcpp::Node> node);

  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  rclcpp::Subscription<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr sub_;
  std::optional<int> percent_;
  std::chrono::steady_clock::time_point received_;
  std::mutex mutex_;
  CallbackGuard callbacks_;   ///< last: destroyed first (see CallbackGuard)
};

/**
 * @class RecordTour
 * @brief Appends the tour that ends now to tours.csv (TourFlow's
 *        tourLogDirectory): its start, length, outcome and counts, from the
 *        blackboard. Numbers only, nothing about the visitor. Always SUCCESS.
 */
class RecordTour : public BT::SyncActionNode
{
public:
  RecordTour(const std::string & name, const BT::NodeConfig & config)
  : BT::SyncActionNode(name, config) {}

  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;
};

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
 * ID, so the XML can say one as {welcome_speech}, and GetVisitorProfile's
 * {visitor_age_group}, {visitor_title} ("") and {visitor_volume_scale} (1.0).
 * initializeTree() builds its tree on it.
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
 *   - second_message_english      (string, optional)
 *   - second_image                (string, optional)
 *   - bridge_message_english      (string, optional)
 *   - point_at_exhibit            (bool, optional)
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
