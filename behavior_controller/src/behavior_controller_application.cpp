/* behavior_controller_application.cpp
 *
 * Entry point for the behavior_controller lifecycle node.
 * Loads the scenario configuration and knowledge base, builds the
 * BehaviorTree.CPP tour-guide tree, and ticks it at 50 Hz once activated.
 *
 * The custom BT node types ticked by this tree (ROS action/service wrappers,
 * perception/speech conditions, tour-loop and blackboard utilities) are
 * implemented in behavior_controller_implementation.cpp; configuration and
 * knowledge-base loading live in behavior_controller_utilities.cpp.
 *
 * Because rclcpp_lifecycle::LifecycleNode does not inherit rclcpp::Node, this
 * node owns a companion plain rclcpp::Node (bt_node_) used for all BT
 * action/service clients and topic subscriptions. Both nodes are added to a
 * MultiThreadedExecutor in main(): lc_node handles lifecycle transitions and
 * the 50 Hz tick timer, while bt_node_ handles BT action/service clients and
 * topic subscriptions.
 *
 * Subscribers (via stateful BT condition nodes):
 *   /face_detection/data (dec_interfaces/msg/FaceDetection)
 *       Latest detected faces — used by CheckFaceDetected, IsVisitorDiscovered,
 *       IsMutualGazeDiscovered and GetVisitorProfile.
 *   /person_detection/data (dec_interfaces/msg/PersonDetection)
 *       Someone still there between stops (IsVisitorDiscovered).
 *   /diagnostics (diagnostic_msgs/msg/DiagnosticArray)
 *       naoqi_driver's battery charge (IsBatteryOk).
 *   /face_detection/age_gender_results (dec_interfaces/msg/AgeGender)
 *       Age and gender estimates — used by GetVisitorProfile, when
 *       face_detection runs with age_gender:=true.
 *   /speech_event/text (std_msgs/msg/String)
 *       Latest speech transcription — used by ListenForSpeech and GetVisitorResponse.
 *   /tf (remapped to /tf_nav by the launch file), /tf_static
 *       map -> base_footprint, Pepper's pose — used by TurnTo and IsRobotNear.
 *
 * Actions (called by BT action nodes):
 *   /animate_behavior (dec_interfaces/action/AnimateBehavior)
 *       Run an idle/animation behavior (AnimateBehaviorNode).
 *   /gesture_execution (dec_interfaces/action/Gesture)
 *       Execute a deictic/social gesture (GestureNode).
 *   /navigate_to_pose (nav2_msgs/action/NavigateToPose)
 *       Drive to a goal pose via Nav2 (Navigate).
 *   /spin (nav2_msgs/action/Spin)
 *       Turn on the spot via Nav2 (TurnTo).
 *   /speech_recognition (dec_interfaces/action/SpeechRecognition)
 *       Run one speech-recognition turn (SpeechRecognitionNode).
 *   /conversation_manager (dec_interfaces/action/ConversationManager)
 *       Classify visitor intent and generate a dialogue response (ConversationManagerNode, IsVisitorResponseYes).
 *   /text_to_speech (dec_interfaces/action/TTS)
 *       Synthesize and play speech (TTSNode).
 *   /naoqi_driver/speech_with_feedback (naoqi_bridge_msgs/action/SpeechWithFeedback)
 *       Speak via NAOqi with completion feedback (SpeechWithFeedbackNode).
 *
 * Services (called by BT service nodes):
 *   /animate_behavior/stop (std_srvs/srv/Trigger)
 *       Stop the current animation (StopAnimateBehavior).
 *   /overt_attention/set_enabled (std_srvs/srv/SetBool)
 *       Enable or disable overt attention (SetOvertAttention).
 *   /overt_attention/set_base_turn_enabled (std_srvs/srv/SetBool)
 *       Allow or forbid turning the body to a visitor (SetBodyTurn).
 *   /speech_event/set_enabled (std_srvs/srv/SetBool)
 *       Mute or unmute speech recognition (SetSpeechListening).
 *
 * Parameters (config/behavior_controller_configuration.yaml, under
 * behavior_controller/ros__parameters):
 *   scenario_specification (string, default: "lab_tour")
 *   culture_knowledge_base (string, default: "cultureKnowledgeBase.yaml")
 *   environment_knowledge_base (string, default: "labEnvironmentKnowledgeBase.yaml")
 *   verbose_mode (bool, default: false)
 *   visitor_cooldown (double, default: 15.0)
 *   tablet (bool, default: true): the tours show views on Pepper's tablet
 *       (tablet_display) and take its Yes/No buttons; false when the page
 *       is not installed on the robot
 *   gendered_address (bool, default: false): say "sir"/"madam" when the
 *       estimate allows; false keeps Pepper's address neutral
 *   title_min_confidence (double, default: 0.99), title_min_estimates
 *       (int, default: 3): how sure and how often estimated, for a title
 *   child_max_age (double, default: 13.0), older_min_age (double,
 *       default: 60.0): the age groups' bounds, in years
 *   older_volume_scale (double, default: 1.0): speech volume for an older
 *       visitor, relative to the configured one (at most 1.0)
 *   greet_distance (double, default: 2.0): greet only after eye contact
 *       within this distance (m)
 *   notice_distance (double, default: 6.0): with a greeting_pose, notice a
 *       visitor's eye contact from the standby pose within this distance (m)
 *   follow_distance (double, default: 1.5), visitor_wait (double, default:
 *       10.0): at each stop, wait up to visitor_wait seconds (twice) for
 *       someone within follow_distance before speaking
 *   tour_time_limit (double, default: 1200.0), stop_time_limit (double,
 *       default: 300.0): seconds for a tour and for a stop's questions;
 *       0 = no limit
 *   min_battery_percent (int, default: 20): engage no visitor below this
 *       charge (naoqi_driver's /diagnostics); 0 = no check
 *   tour_log_directory (string, default: "~/.ros/tours"): tours.csv, one
 *       line per tour (RecordTour); "" = no record
 *   norm_greeting_bow, norm_gratitude_bow, norm_respect_bow, norm_nod,
 *       norm_visitor_greets_first, norm_right_hand_pointing,
 *       norm_social_phrases, norm_answer_pause (bool, default: true),
 *       norm_formal_title (bool, default: false): one switch per cultural
 *       norm the tours follow (CulturalNorms); false gives the behaviour
 *       without it, for studies
 *   language (string, default: "en"): "rw" greets with "Muraho" and thanks
 *       with "Murakoze"; "en" says "Hello" and "Thank you"
 *   tree_monitor_enabled (bool, default: true): publish the tree and its node
 *       statuses (/behavior_controller/tree, /behavior_controller/tree_status,
 *       std_msgs/String JSON) for the live viewer, bt_viewer.py
 *
 * Lifecycle:
 *   configure  -> read ROS parameters + knowledge base, build the BT tree
 *   activate   -> start the 50 Hz tick timer
 *   deactivate -> cancel the tick timer (tree stays built)
 *   cleanup    -> halt and destroy the BT tree
 *   shutdown   -> cancel the tick timer and halt the tree regardless of current state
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

#include <behaviortree_cpp/bt_factory.h>
#include <behaviortree_cpp/loggers/groot2_publisher.h>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include "dec_common/node_runner.h"

// Forward declaration (defined in behavior_controller_implementation.cpp)
namespace behavior_controller
{
BT::Tree initializeTree(
  const std::string & scenario,
  std::shared_ptr<rclcpp::Node> node_handle);
}

// ─────────────────────────────────────────────────────────────────────────────
// BehaviorControllerNode — constructor
// Lifecycle node that builds and ticks Pepper's BehaviorTree.CPP tour-guide tree.
// ─────────────────────────────────────────────────────────────────────────────

BehaviorControllerNode::BehaviorControllerNode()
: rclcpp_lifecycle::LifecycleNode("behavior_controller")
{
  // Declared here so the values are available to `ros2 param` and to
  // --params-file / launch overrides before the first configure transition.
  // Defaults mirror ConfigManager's in-class initialisers.
  declare_parameter<std::string>("scenario_specification", "lab_tour");
  declare_parameter<std::string>("culture_knowledge_base", "cultureKnowledgeBase.yaml");
  declare_parameter<std::string>("environment_knowledge_base", "labEnvironmentKnowledgeBase.yaml");
  declare_parameter<bool>("verbose_mode", false);
  declare_parameter<double>("visitor_cooldown", 15.0);
  declare_parameter<bool>("tablet", true);
  const VisitorAdaptation adaptation;
  declare_parameter<bool>("gendered_address", adaptation.genderedAddress);
  declare_parameter<double>("title_min_confidence", adaptation.titleMinConfidence);
  declare_parameter<int>("title_min_estimates", adaptation.titleMinEstimates);
  declare_parameter<double>("child_max_age", adaptation.childMaxAge);
  declare_parameter<double>("older_min_age", adaptation.olderMinAge);
  declare_parameter<double>("older_volume_scale", adaptation.olderVolumeScale);
  const TourFlow flow;
  declare_parameter<double>("greet_distance", flow.greetDistance);
  declare_parameter<double>("notice_distance", flow.noticeDistance);
  declare_parameter<double>("follow_distance", flow.followDistance);
  declare_parameter<double>("visitor_wait", flow.visitorWait);
  declare_parameter<double>("tour_time_limit", flow.tourTimeLimit);
  declare_parameter<double>("stop_time_limit", flow.stopTimeLimit);
  declare_parameter<int>("min_battery_percent", flow.minBatteryPercent);
  declare_parameter<std::string>("tour_log_directory", flow.tourLogDirectory);
  const CulturalNorms norms;
  declare_parameter<bool>("norm_greeting_bow", norms.greetingBow);
  declare_parameter<bool>("norm_gratitude_bow", norms.gratitudeBow);
  declare_parameter<bool>("norm_respect_bow", norms.respectBow);
  declare_parameter<bool>("norm_nod", norms.nod);
  declare_parameter<bool>("norm_visitor_greets_first", norms.visitorGreetsFirst);
  declare_parameter<bool>("norm_right_hand_pointing", norms.rightHandPointing);
  declare_parameter<bool>("norm_social_phrases", norms.socialPhrases);
  declare_parameter<bool>("norm_formal_title", norms.formalTitle);
  declare_parameter<bool>("norm_answer_pause", norms.answerPause);
  declare_parameter<std::string>("language", "en");
  declare_parameter<bool>("tree_monitor_enabled", true);

  // Create the companion BT node immediately so main() can add it to the
  // executor before any lifecycle transition is triggered. Its own __node
  // remap overrides the process-wide one a launch file's name= applies,
  // which would otherwise rename it to behavior_controller as well: two
  // nodes with one name answer get_parameters at random.
  bt_node_ = rclcpp::Node::make_shared(
    "behavior_controller_bt",
    rclcpp::NodeOptions().arguments({"--ros-args", "-r", "__node:=behavior_controller_bt"}));

  RCLCPP_INFO(get_logger(), "behavior_controller: created (UNCONFIGURED)");
}

// ─────────────────────────────────────────────────────────────────────────────
// on_configure — load config + knowledge base, build behavior tree
// ─────────────────────────────────────────────────────────────────────────────

BehaviorControllerNode::CallbackReturn
BehaviorControllerNode::on_configure(const rclcpp_lifecycle::State & /*state*/)
{
  // ── Startup banner ──────────────────────────────────────────────────────
  RCLCPP_INFO(
    get_logger(),
    "\n"
    "**************************************************\n"
    "\t\tBehavior Controller v2.0 (BehaviorTree.ROS2)\n"
    "\t\tCopyright (C) 2025 Carnegie Mellon University Africa\n"
    "**************************************************\n");

  // ── Load configuration from ROS parameters ──────────────────────────────
  // Read on every configure so a cleanup/configure cycle picks up values
  // changed via `ros2 param set` while unconfigured.
  const std::string packagePath =
    ament_index_cpp::get_package_share_directory("behavior_controller");

  ConfigManager::instance().loadFromParameters(*this);

  // ── Load knowledge base ─────────────────────────────────────────────────
  if (!KnowledgeManager::instance().loadFromPackage(packagePath)) {
    RCLCPP_ERROR(
      get_logger(),
      "Failed to load knowledge base from: %s", packagePath.c_str());
    return CallbackReturn::FAILURE;
  }

  const auto & cfg = ConfigManager::instance();
  RCLCPP_INFO(get_logger(), "Configuration loaded successfully:");
  RCLCPP_INFO(get_logger(), "  Verbose mode : %s", cfg.isVerbose() ? "Yes" : "No");
  RCLCPP_INFO(get_logger(), "  Scenario     : %s", cfg.getScenarioSpecification().c_str());

  // ── Build behavior tree ─────────────────────────────────────────────────
  try {
    const std::string scenario = cfg.getScenarioSpecification();
    tree_monitor_.reset();   // watches the old tree's nodes: before replacing it
    tree_ = behavior_controller::initializeTree(scenario, bt_node_);
    tree_initialized_ = true;
    if (get_parameter("tree_monitor_enabled").as_bool()) {
      tree_monitor_ = std::make_unique<behavior_controller::TreeStatePublisher>(
        tree_, bt_node_, scenario);
      RCLCPP_INFO(
        get_logger(),
        "Tree monitor: publishing on /behavior_controller/tree and /tree_status "
        "(view with: ros2 run behavior_controller bt_viewer.py)");
    }
  } catch (const std::exception & e) {
    RCLCPP_ERROR(
      get_logger(),
      "Failed to initialize behavior tree: %s", e.what());
    return CallbackReturn::FAILURE;
  }

  RCLCPP_INFO(get_logger(), "behavior_controller: configured");
  return CallbackReturn::SUCCESS;
}

// ─────────────────────────────────────────────────────────────────────────────
// on_activate — start 50 Hz tick timer
// ─────────────────────────────────────────────────────────────────────────────

BehaviorControllerNode::CallbackReturn
BehaviorControllerNode::on_activate(const rclcpp_lifecycle::State & state)
{
  // Activate any managed publishers (none currently, but good practice).
  LifecycleNode::on_activate(state);

  // 50 Hz = 20 ms period.  The lambda captures this; tick() is thread-safe
  // via the executor's callback group.
  tick_timer_ = create_wall_timer(
    std::chrono::milliseconds(20),
    [this]() {
      if (tree_initialized_) {
        tree_.tickOnce();
      }
    });

  RCLCPP_INFO(
    get_logger(),
    "behavior_controller: activated — BT ticking at 50 Hz");
  return CallbackReturn::SUCCESS;
}

// ─────────────────────────────────────────────────────────────────────────────
// on_deactivate — pause BT ticking (tree + config remain intact)
// ─────────────────────────────────────────────────────────────────────────────

BehaviorControllerNode::CallbackReturn
BehaviorControllerNode::on_deactivate(const rclcpp_lifecycle::State & state)
{
  if (tick_timer_) {
    tick_timer_->cancel();
    tick_timer_.reset();
  }

  LifecycleNode::on_deactivate(state);
  RCLCPP_INFO(
    get_logger(),
    "behavior_controller: deactivated — BT ticking paused");
  return CallbackReturn::SUCCESS;
}

// ─────────────────────────────────────────────────────────────────────────────
// on_cleanup — halt and discard the BT tree
// ─────────────────────────────────────────────────────────────────────────────

BehaviorControllerNode::CallbackReturn
BehaviorControllerNode::on_cleanup(const rclcpp_lifecycle::State & /*state*/)
{
  if (tree_initialized_) {
    tree_.haltTree();
    tree_initialized_ = false;
  }
  tree_monitor_.reset();
  RCLCPP_INFO(get_logger(), "behavior_controller: cleaned up");
  return CallbackReturn::SUCCESS;
}

// ─────────────────────────────────────────────────────────────────────────────
// on_shutdown — cancel timer + halt tree regardless of current state
// ─────────────────────────────────────────────────────────────────────────────

BehaviorControllerNode::CallbackReturn
BehaviorControllerNode::on_shutdown(const rclcpp_lifecycle::State & /*state*/)
{
  if (tick_timer_) {
    tick_timer_->cancel();
    tick_timer_.reset();
  }
  if (tree_initialized_) {
    tree_.haltTree();
    tree_initialized_ = false;
  }
  tree_monitor_.reset();
  RCLCPP_INFO(get_logger(), "behavior_controller: shut down");
  return CallbackReturn::SUCCESS;
}

// ─────────────────────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────────────────────

int main(int argc, char * argv[])
{
  // Spin both nodes concurrently on 4 executor threads:
  //   the lifecycle node    → lifecycle service callbacks, 50 Hz tick timer
  //   the companion BT node → BT action/service/subscription callbacks
  return dec_common::runNode<BehaviorControllerNode>(
    argc, argv, {nullptr, "behavior_controller", 4},
    [](BehaviorControllerNode & node) {
      return std::vector<rclcpp::node_interfaces::NodeBaseInterface::SharedPtr>{
        node.get_bt_node()->get_node_base_interface()};
    });
}
