/* test_bt_scenarios.cpp
 *
 * Tests the scenario behavior trees in data/ as a whole:
 *
 *   - every .xml file in data/ builds against the node types that
 *     behavior_controller::registerNodes() registers (unknown node IDs and
 *     ports are rejected), and the shipped configuration names files that
 *     exist;
 *   - each scenario is ticked to completion, or for a few loops of the
 *     pipelines that repeat forever, against a simulated system (see
 *     ScenarioTest): the tests then check what the robot did, i.e. where it
 *     drove, what it pointed at and what it said, in order.
 *
 * The tour simulations load the knowledge bases shipped in the source
 * tree's data/ directory, so they run on the data deployed on the robot.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Date: October 11, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "bt_test_harness.hpp"

namespace
{

using bt_test::BtRosTest;
using bt_test::Outcome;
using bt_test::Reply;
using bt_test::StatusRecorder;
using BT::NodeStatus;
using std::chrono::milliseconds;

using AnimateBehavior = dec_interfaces::action::AnimateBehavior;
using ConversationManager = dec_interfaces::action::ConversationManager;
using Gesture = dec_interfaces::action::Gesture;
using NavigateToPose = nav2_msgs::action::NavigateToPose;
using Spin = nav2_msgs::action::Spin;
using SeekVisitors = dec_interfaces::action::SeekVisitors;
using SpeechRecognition = dec_interfaces::action::SpeechRecognition;
using SpeechWithFeedback = naoqi_bridge_msgs::action::SpeechWithFeedback;
using TTS = dec_interfaces::action::TTS;
using SetBool = std_srvs::srv::SetBool;
using Trigger = std_srvs::srv::Trigger;
using FaceDetection = dec_interfaces::msg::FaceDetection;
using StringMsg = std_msgs::msg::String;
using Events = std::vector<std::string>;

const char kPackageDir[] = TEST_PACKAGE_DIR;

std::string dataPath(const std::string & file)
{
  return std::string(kPackageDir) + "/data/" + file;
}

YAML::Node shippedParameters()
{
  return YAML::LoadFile(
    std::string(kPackageDir) + "/config/behavior_controller_configuration.yaml")
         ["behavior_controller"]["ros__parameters"];
}

/// Where the scenario tests' tours write tours.csv.
std::string tourLogDirectory()
{
  return ::testing::TempDir() + "behavior_controller_tours";
}

/// Points ConfigManager at the shipped culture KB and @p environment_kb, plus
/// any @p extra configuration lines, then loads both KBs from the source
/// tree's data/ directory.
void loadKnowledgeBase(const std::string & environment_kb, const std::string & extra = "")
{
  const std::string config = ::testing::TempDir() + "behavior_controller_scenario_config.yaml";
  // The tour record goes to the test's temporary directory, not ~/.ros/tours.
  std::ofstream(config) <<
    "culture_knowledge_base: \"cultureKnowledgeBase.yaml\"\n"
    "environment_knowledge_base: \"" << environment_kb << "\"\n"
    "tour_log_directory: \"" << tourLogDirectory() << "\"\n" << extra;
  ASSERT_TRUE(ConfigManager::instance().loadFromFile(config));
  ASSERT_TRUE(KnowledgeManager::instance().loadFromPackage(kPackageDir));
  std::filesystem::remove(tourLogDirectory() + "/tours.csv");
}

/// The fields of the last line of the scenario tests' tours.csv (RecordTour),
/// or none when there is none.
std::vector<std::string> lastTourRecord()
{
  std::ifstream file(tourLogDirectory() + "/tours.csv");
  std::string last;
  for (std::string line; std::getline(file, line); ) {
    last = line;
  }
  std::vector<std::string> fields;
  std::stringstream fieldStream(last);
  for (std::string field; std::getline(fieldStream, field, ','); ) {
    fields.push_back(field);
  }
  return fields;
}

/// tours.csv's columns (kTourRecordHeader).
enum TourColumn {kStart, kDuration, kOutcome, kShown, kSkipped, kFailed, kQuestions};

/// "navigate x=.. y=.. heading=.." with the heading in degrees, in [0, 360).
std::string describeNavigation(double x, double y, double heading_degrees)
{
  double heading = std::fmod(heading_degrees, 360.0);
  if (heading < 0.0) {
    heading += 360.0;
  }
  heading = std::round(heading * 10.0) / 10.0;
  if (heading >= 360.0 || heading == 0.0) {
    heading = 0.0;
  }
  char text[96];
  std::snprintf(text, sizeof(text), "navigate x=%.2f y=%.2f heading=%.1f", x, y, heading);
  return text;
}

std::string describeNavigation(const geometry_msgs::msg::PoseStamped & goal)
{
  const auto & q = goal.pose.orientation;
  const double yaw = 2.0 * std::atan2(q.z, q.w);
  return describeNavigation(goal.pose.position.x, goal.pose.position.y, yaw * 180.0 / M_PI);
}

std::string describePoint(double x, double y, double z)
{
  char text[96];
  std::snprintf(text, sizeof(text), "gesture point at x=%.2f y=%.2f z=%.2f", x, y, z);
  return text;
}

/// "spin left" or "spin right", and how far (degrees).
std::string describeSpin(double radians)
{
  char text[96];
  std::snprintf(
    text, sizeof(text), "spin %s %.0f", radians > 0 ? "left" : "right",
    std::abs(radians) * 180.0 / M_PI);
  return text;
}

/// The turn the tours make to point at @p info's exhibit from its stop: until
/// it is within 70 degrees of the side, the right side with
/// norm_right_hand_pointing, else the nearer one (0: none, or nothing to point
/// at).
double turnToPoint(const LocationInfo & info)
{
  const auto & target = info.gestureTarget;
  const auto & pose = info.robotPose;
  if (target.x == 0.0 && target.y == 0.0 && target.z == 0.0) {
    return 0.0;
  }
  return turnNeeded(
    pose.theta * M_PI / 180.0, std::atan2(target.y - pose.y, target.x - pose.x),
    70.0 * M_PI / 180.0, ConfigManager::instance().getCulturalNorms().rightHandPointing);
}

/// The iconic gestures gesture_execution can play: the keys of its
/// data/gesture.yaml (read from the source tree, next to this package).
std::set<std::string> iconicGestures()
{
  std::set<std::string> names;
  const std::string file = std::string(kPackageDir) + "/../gesture_execution/data/gesture.yaml";
  for (const auto & gesture : YAML::LoadFile(file)["gestures"]) {
    names.insert(gesture.first.as<std::string>());
  }
  return names;
}

/// What gesture_execution does with @p goal, as an event: "gesture point at
/// ..." for a deictic gesture, "gesture <name>" for an iconic one, or
/// std::nullopt when it would fail. It points only for gesture_type
/// "deictic", and plays any type other than deictic, bow, nod and symbolic
/// (not implemented) as an iconic gesture named by gesture_name for
/// "iconic", by gesture_type otherwise.
std::optional<std::string> describeGesture(
  const Gesture::Goal & goal, const std::set<std::string> & iconic)
{
  const std::string & type = goal.gesture_type;
  if (type == "deictic") {
    return describePoint(goal.location_x, goal.location_y, goal.location_z);
  }
  if (type == "bow" || type == "nod") {
    return "gesture " + type;
  }
  const std::string name = type == "iconic" ? goal.gesture_name : type;
  if (type == "symbolic" || iconic.count(name) == 0) {
    return std::nullopt;
  }
  return "gesture " + name;
}

/// Where the tour trees send the robot before and after the tour: the loaded
/// environment knowledge base's standby_pose ({standby_x/y/theta}), or the
/// DEC's (4.0, 6.8, 90 deg) when it has none.
std::string standby()
{
  const auto pose = KnowledgeManager::instance().getStandbyPose();
  return describeNavigation(pose.x, pose.y, pose.theta);
}

/// Where a tour starts: the greeting_pose, where Pepper comes to the front
/// for a visitor, or the standby pose when the knowledge base has none.
std::string tourStart()
{
  const auto greeting = KnowledgeManager::instance().getGreetingPose();
  return greeting ? describeNavigation(greeting->x, greeting->y, greeting->theta) : standby();
}

/// The lab tour's knowledge base with Pepper waiting and greeting at its
/// greeting place, the first stop (no separate dock): the flow most scenarios
/// here are about. The dock and greeting place have their own test
/// (GreetsAtTheFrontAndReturnsToTheDockSilently), and the shipped tours run
/// the lab's knowledge base as it is.
std::string labGreetingAtStandby()
{
  YAML::Node kb = YAML::LoadFile(dataPath("labEnvironmentKnowledgeBase.yaml"));
  if (kb["greeting_pose"]) {
    kb["standby_pose"] = YAML::Clone(kb["greeting_pose"]);
    kb.remove("greeting_pose");
  }
  const std::string file = ::testing::TempDir() + "behavior_controller_lab_standby_kb.yaml";
  std::ofstream(file) << kb;
  return std::filesystem::relative(file, dataPath("")).string();
}

/// The phrases the tours read but nothing in them writes: the node provides
/// them from the culture knowledge base (createRootBlackboard()).
const char * const kTourPhraseKeys[] = {
  "welcome_speech", "query_tour_speech", "repeat_question_speech", "follow_me_speech",
  "exhibit_unreachable_speech", "tour_failed_speech", "maybe_another_time_speech",
  "brief_goodbye_speech", "wait_for_visitor_speech", "wait_given_up_speech",
  "still_there_speech", "drive_speech", "recovery_speech", "blocked_speech", "arrival_speech",
  "after_exhibit_speech", "anything_else_speech", "ask_question_speech", "no_answer_speech",
  "skip_speech", "tour_stopped_speech", "time_up_speech", "greeting_speech", "thanks_speech",
  "kinyarwanda_greeting_speech", "kinyarwanda_thanks_speech", "you_are_welcome_speech"};

/// "say <phrase>" for the culture knowledge base phrase @p id, as said to one
/// visitor without an age/gender estimate: no title (norm_formal_title is off
/// by default), no age variant.
std::string say(const std::string & id)
{
  return "say " + behavior_controller::fillTitle(
    behavior_controller::phraseVariants(KnowledgeManager::instance().getUtilityPhrase(id))[0],
    "");
}

/// What Pepper said, as the tests compare it: a phrase's other wordings
/// (nextVariant says them in turn) as its first, so say(id) matches any.
std::string canonical(const std::string & text)
{
  for (const auto & entry : KnowledgeManager::instance().getUtilityPhrases()) {
    const std::string & phrase = entry.second;
    if (phrase.find(behavior_controller::kVariantSeparator) == std::string::npos) {
      continue;
    }
    const auto variants = behavior_controller::phraseVariants(phrase);
    for (const auto & wording : variants) {
      if (text == behavior_controller::fillTitle(wording, "")) {
        return behavior_controller::fillTitle(variants[0], "");
      }
    }
  }
  return text;
}

/// "say" the tour question: the environment knowledge base's query_tour_speech.
std::string tourQuestion()
{
  return say("query_tour_speech");
}

/// What Pepper says from the greeting on: "Hello" (language "en", the
/// default), its welcome, then @p rest.
Events greeted(const Events & rest)
{
  Events said{say("greeting_speech"), say("welcome_speech")};
  said.insert(said.end(), rest.begin(), rest.end());
  return said;
}

/// Said with the farewell bow: "Thank you" (language "en", the default).
std::string farewell()
{
  return say("thanks_speech");
}

/// The node's root blackboard with the pause between visitors set to
/// @p cooldown_msec: 0 by default, so that a tour ends at its goodbye.
BT::Blackboard::Ptr tourBlackboard(unsigned cooldown_msec = 0)
{
  auto blackboard = behavior_controller::createRootBlackboard();
  blackboard->set<unsigned>("visitor_cooldown_msec", cooldown_msec);
  return blackboard;
}

/**
 * @brief The rest of the system, simulated.
 *
 * startWorld() serves every action and service the scenarios call, each
 * answering as a working system would, and puts a visitor in front of the
 * robot who holds its gaze, 1.5 m away (setVisitorDistance(); setVisitorPresent()
 * takes them out of view), and says @p visitor_says whenever the microphone
 * is on (it starts on; setVisitorSays() changes the answer). In a tour
 * (tourBlackboard()) they wait for Pepper to speak to them first: the listen
 * before the greeting hears nothing. The conversation manager reads an utterance starting
 * with "yes" as yes, one starting with "no" as no, and answers anything else
 * with "Answer to: <utterance>".
 *
 * After @p turns utterances the visitor goes quiet: /speech_event/text stays
 * silent and speech recognition aborts after its wait, as speech_event does,
 * so the pipelines that loop forever only keep listening (see runUntil()).
 *
 * The gesture server follows gesture_execution's contract (see
 * describeGesture()) and aborts any other gesture, as the real one does.
 *
 * Navigation succeeds, except to goals passed to makeUnreachable(), which it
 * aborts. Drives and turns (/spin) move the simulated Pepper (setRobotPose());
 * after makeTurnsFail() every turn stops halfway and aborts.
 *
 * Every goal and request is logged as an event ("navigate ...", "gesture
 * ...", "say ...", "ask ...", "mic on", ...) in the order the robot made it.
 */
class ScenarioTest : public BtRosTest
{
protected:
  /// A tour's blackboard (::tourBlackboard()); the visitor now waits to be
  /// spoken to. Without the preamble and the parting phrase
  /// (norm_social_phrases): the preamble's listen would take the visitor's
  /// answer to the tour question. VisitorHearsAPreambleAndAPartingPhrase
  /// has them.
  BT::Blackboard::Ptr tourBlackboard(unsigned cooldown_msec = 0)
  {
    *pepper_spoke_ = false;
    auto blackboard = ::tourBlackboard(cooldown_msec);
    blackboard->set<bool>("norm_social_phrases", false);
    // No tablet (its tests switch it on): a silent visitor's question would
    // otherwise wait for a button as long as for speech.
    blackboard->set<bool>("tablet", false);
    return blackboard;
  }

  void startWorld(const std::string & visitor_says, int turns = 1000)
  {
    setVisitorSays(visitor_says);
    serveAction<AnimateBehavior>(
      "/animate_behavior", [this](const AnimateBehavior::Goal & goal) {
        log("animate");
        Reply<AnimateBehavior> reply;
        reply.result.success = true;
        if (goal.duration_seconds == 0) {
          reply.outcome = Outcome::kRunUntilCanceled;
        }
        return reply;
      });
    serveService<Trigger>(
      "/animate_behavior/stop", [this](const Trigger::Request &, Trigger::Response & response) {
        log("stop animation");
        response.success = true;
      });
    serveService<SetBool>(
      "/overt_attention/set_enabled",
      [this](const SetBool::Request & request, SetBool::Response & response) {
        log(request.data ? "attention on" : "attention off");
        response.success = true;
      });
    // overt_attention finds the visitors wherever Pepper looks for them.
    serveAction<SeekVisitors>(
      "/overt_attention/seek_visitors", [this](const SeekVisitors::Goal &) {
        log("seek visitors");
        Reply<SeekVisitors> reply;
        reply.result.found = true;
        reply.result.message = "visitor found, facing them";
        return reply;
      });
    serveService<SetBool>(
      "/overt_attention/set_base_turn_enabled",
      [this](const SetBool::Request & request, SetBool::Response & response) {
        log(request.data ? "turning on" : "turning off");
        response.success = true;
      });
    serveService<SetBool>(
      "/speech_event/set_enabled",
      [this](const SetBool::Request & request, SetBool::Response & response) {
        *mic_on_ = request.data;
        if (!request.data && *pepper_spoke_) {
          ++*turns_taken_;  // the robot mutes the mic once it has heard a turn
        }
        log(request.data ? "mic on" : "mic off");
        response.success = true;
      });
    serveAction<Gesture>(
      "/gesture_execution",
      [this, iconic = iconicGestures(), failing = failing_points_](const Gesture::Goal & goal) {
        const auto gesture = describeGesture(goal, iconic);
        Reply<Gesture> reply;
        bool fails = false;
        if (gesture) {
          std::lock_guard<std::mutex> lock(failing->mutex);
          fails = failing->goals.count(*gesture) != 0;
        }
        if (fails) {
          // As gesture_execution refusing a target it judges behind the robot.
          log("gesture failed: " + *gesture);
          reply.outcome = Outcome::kAbort;
        } else if (gesture) {
          log(*gesture);
          reply.result.success = true;
        } else {
          // gesture_execution aborts a gesture it cannot perform.
          log("gesture rejected: type=" + goal.gesture_type + " name=" + goal.gesture_name);
          reply.outcome = Outcome::kAbort;
        }
        return reply;
      });
    serveAction<NavigateToPose>(
      "/navigate_to_pose", [this, unreachable = unreachable_](const NavigateToPose::Goal & goal) {
        const std::string navigation = describeNavigation(goal.pose);
        log(navigation);
        Reply<NavigateToPose> reply;
        std::lock_guard<std::mutex> lock(unreachable->mutex);
        if (unreachable->goals.count(navigation) != 0) {
          reply.outcome = Outcome::kAbort;
          return reply;
        }
        const auto & q = goal.pose.pose.orientation;
        setRobotPose(
          goal.pose.pose.position.x, goal.pose.pose.position.y, 2.0 * std::atan2(q.z, q.w));
        reply.delay = milliseconds(60);   // the tree hears the new pose first
        return reply;
      });
    serveAction<Spin>(
      "/spin", [this, fail = turns_fail_](const Spin::Goal & goal) {
        log(describeSpin(goal.target_yaw));
        Reply<Spin> reply;
        reply.outcome = *fail ? Outcome::kAbort : Outcome::kSucceed;
        const auto position = robotPosition();
        setRobotPose(
          position.x, position.y, robotYaw() + goal.target_yaw * (*fail ? 0.5 : 1.0));
        reply.delay = milliseconds(60);
        return reply;
      });
    serveAction<SpeechWithFeedback>(
      "/naoqi_driver/speech_with_feedback",
      [this](const SpeechWithFeedback::Goal & goal) {
        log("say " + canonical(goal.say));
        Reply<SpeechWithFeedback> reply;
        reply.result.success = true;
        return reply;
      });
    serveAction<TTS>(
      "/text_to_speech", [this](const TTS::Goal & goal) {
        log("say " + canonical(goal.text));
        *pepper_spoke_ = true;
        Reply<TTS> reply;
        reply.result.success = true;
        return reply;
      });
    serveAction<SpeechRecognition>(
      "/speech_recognition", [this, turns](const SpeechRecognition::Goal & goal) {
        log("recognize");
        Reply<SpeechRecognition> reply;
        if (!*mic_on_ || !*pepper_spoke_ || ++*turns_taken_ > turns) {
          // As speech_event does: with the mic muted or a silent visitor no
          // speech starts within goal.wait, so the goal aborts. The wait is
          // capped to keep the tests fast.
          reply.outcome = Outcome::kAbort;
          reply.delay = std::min(
            milliseconds(static_cast<int64_t>(goal.wait * 1000.0f)), milliseconds(300));
          return reply;
        }
        reply.result.transcription = visitorSays();
        return reply;
      });
    serveAction<ConversationManager>(
      "/conversation_manager", [this](const ConversationManager::Goal & goal) {
        log("ask " + goal.prompt);
        const std::string lower = TextUtils::toLowerCase(goal.prompt);
        Reply<ConversationManager> reply;
        reply.result.success = true;
        // As conversation_manager answers: an intent, plus "yes"/"no" for
        // AFFIRMATIVE/NEGATIVE and a chat reply otherwise.
        if (lower.rfind("yes", 0) == 0) {
          reply.result.intent = "AFFIRMATIVE";
          reply.result.response = "yes";
        } else if (lower.rfind("no", 0) == 0) {
          reply.result.intent = "NEGATIVE";
          reply.result.response = "no";
        } else if (lower.rfind("stop", 0) == 0) {
          reply.result.intent = "STOP";   // with an empty response
        } else {
          reply.result.intent = "SOCIAL_SMALL_TALK";
          reply.result.response = "Answer to: " + goal.prompt;
        }
        return reply;
      });

    publishEvery<FaceDetection>(
      "/face_detection/data", milliseconds(50), [visitor = visitor_]() {
        std::lock_guard<std::mutex> lock(visitor->mutex);
        if (!visitor->present) {
          return FaceDetection{};   // as face_detection publishes when nobody is in view
        }
        auto msg = bt_test::faces(std::vector<bool>(visitor->count, true));
        for (auto & centroid : msg.centroids) {
          centroid.z = visitor->distance;
        }
        return msg;
      });
    auto mic_on = mic_on_;
    auto turns_taken = turns_taken_;
    auto visitor = visitor_;
    publishEvery<StringMsg>(
      "/speech_event/text", milliseconds(100),
      [mic_on, turns_taken, turns, visitor]() -> std::optional<StringMsg> {
        if (!*mic_on || *turns_taken >= turns) {
          return std::nullopt;
        }
        StringMsg msg;
        std::lock_guard<std::mutex> lock(visitor->mutex);
        msg.data = visitor->says;
        return msg;
      });
  }

  /// Navigation to @p navigation (as describeNavigation() writes it) aborts from now on.
  void makeUnreachable(const std::string & navigation)
  {
    std::lock_guard<std::mutex> lock(unreachable_->mutex);
    unreachable_->goals.insert(navigation);
  }

  /// The gesture @p point (as describePoint() writes it) aborts from now on.
  void makePointingFail(const std::string & point)
  {
    std::lock_guard<std::mutex> lock(failing_points_->mutex);
    failing_points_->goals.insert(point);
  }

  /// Every turn stops halfway from now on, as when Nav2 finds something in the way.
  void makeTurnsFail() {*turns_fail_ = true;}

  void setVisitorSays(const std::string & says)
  {
    std::lock_guard<std::mutex> lock(visitor_->mutex);
    visitor_->says = says;
  }

  /// The visitor's distance from the camera (m), as face_detection reports it.
  /// @p count visitors, all looking at Pepper at the same distance.
  void setVisitorCount(int count)
  {
    std::lock_guard<std::mutex> lock(visitor_->mutex);
    visitor_->count = count;
  }

  void setVisitorDistance(double distance)
  {
    std::lock_guard<std::mutex> lock(visitor_->mutex);
    visitor_->distance = distance;
  }

  /// Out of view (false): face_detection reports nobody.
  void setVisitorPresent(bool present)
  {
    std::lock_guard<std::mutex> lock(visitor_->mutex);
    visitor_->present = present;
  }

  /// Logged events starting with @p prefix, in order.
  Events events(const std::string & prefix = "") const
  {
    std::lock_guard<std::mutex> lock(events_mutex_);
    Events matching;
    for (const auto & event : events_) {
      if (event.rfind(prefix, 0) == 0) {
        matching.push_back(event);
      }
    }
    return matching;
  }

  /// All logged events, one per line, for failure messages.
  std::string eventLog() const
  {
    std::string log;
    for (const auto & event : events()) {
      log += "  " + event + "\n";
    }
    return log;
  }

  /// Ticks until @p done() holds, then 300 ms more so the tree comes to rest
  /// in the node it now waits in. Halting an action node whose goal the
  /// server has not answered yet is not safe (see test_bt_nodes.cpp), and the
  /// tree is halted when the test ends.
  static void runUntil(BT::Tree & tree, const std::function<bool()> & done)
  {
    tickUntil(tree, done, milliseconds(20000));
    tickFor(tree, milliseconds(300));
  }

  /// The first @p n events. The looping pipelines keep going during
  /// runUntil()'s rest: a silent visitor's listen aborts after 300 ms, the
  /// length of that rest, so whether the robot's next step is already logged
  /// is a race (seen in CI). Their tests compare this prefix instead.
  Events firstEvents(std::size_t n) const
  {
    Events log = events();
    if (log.size() > n) {
      log.resize(n);
    }
    return log;
  }

private:
  struct Visitor
  {
    std::mutex mutex;
    std::string says;
    double distance = 1.5;
    bool present = true;
    int count = 1;
  };

  struct Unreachable
  {
    std::mutex mutex;
    std::set<std::string> goals;
  };

  std::string visitorSays() const
  {
    std::lock_guard<std::mutex> lock(visitor_->mutex);
    return visitor_->says;
  }

  void log(const std::string & event)
  {
    std::lock_guard<std::mutex> lock(events_mutex_);
    events_.push_back(event);
  }

  std::shared_ptr<std::atomic<bool>> mic_on_ = std::make_shared<std::atomic<bool>>(true);
  /// Utterances heard: speech recognition results, or mic mutes after
  /// /speech_event/text was heard.
  std::shared_ptr<std::atomic<int>> turns_taken_ = std::make_shared<std::atomic<int>>(0);
  /// The visitor may speak: from the start, or in a tour once Pepper has
  /// said something.
  std::shared_ptr<std::atomic<bool>> pepper_spoke_ = std::make_shared<std::atomic<bool>>(true);
  std::shared_ptr<Visitor> visitor_ = std::make_shared<Visitor>();
  std::shared_ptr<Unreachable> unreachable_ = std::make_shared<Unreachable>();
  std::shared_ptr<Unreachable> failing_points_ = std::make_shared<Unreachable>();
  std::shared_ptr<std::atomic<bool>> turns_fail_ = std::make_shared<std::atomic<bool>>(false);
  Events events_;
  mutable std::mutex events_mutex_;
};

}  // namespace

// The tests sit outside the anonymous namespace: cppcheck 2.7 (Humble's, run
// in CI) reports a syntax error on a TEST_F that follows a definition inside one.

//=============================================================================
// Scenario files resolve against the registered node types
//=============================================================================

TEST_F(ScenarioTest, EveryScenarioXmlBuildsAgainstTheRegisteredNodes) {
  startWorld("yes");  // servers up, so the ROS nodes connect at construction
  std::vector<std::string> files;
  for (const auto & entry : std::filesystem::directory_iterator(dataPath(""))) {
    if (entry.path().extension() == ".xml") {
      files.push_back(entry.path().string());
    }
  }
  std::sort(files.begin(), files.end());
  ASSERT_FALSE(files.empty());

  for (const auto & file : files) {
    SCOPED_TRACE(file);
    try {
      auto tree = treeFromFile(file);
      EXPECT_NE(tree.rootNode(), nullptr);
    } catch (const std::exception & e) {
      ADD_FAILURE() << e.what();
    }
  }
}

// Shows the check above has teeth: a misspelt node or port does not build.
TEST_F(ScenarioTest, UnknownNodesAndPortsAreRejected) {
  params_.wait_for_server_timeout = milliseconds(10);
  EXPECT_THROW(treeFromText("<NoSuchNode/>"), std::exception);
  EXPECT_THROW(treeFromText(R"(<Gesture gesture_typo="wave"/>)"), std::exception);
  EXPECT_THROW(treeFromText(R"(<SelectExhibit exhibit_goal_heading="{h}"/>)"), std::exception);
}

TEST(ScenarioFiles, ShippedConfigurationNamesExistingFiles) {
  const YAML::Node params = shippedParameters();
  const auto scenario = params["scenario_specification"].as<std::string>();
  const auto culture_kb = params["culture_knowledge_base"].as<std::string>();
  const auto environment_kb = params["environment_knowledge_base"].as<std::string>();

  EXPECT_TRUE(behavior_controller::fileExists(dataPath(scenario + ".xml"))) << scenario;
  EXPECT_TRUE(behavior_controller::fileExists(dataPath(culture_kb))) << culture_kb;
  EXPECT_TRUE(behavior_controller::validateEnvironmentKnowledgeBase(dataPath(environment_kb)))
    << environment_kb;
}

// initializeTree() resolves the scenario in the installed share directory,
// as the node does at configure time.
TEST_F(ScenarioTest, InitializeTreeBuildsTheConfiguredScenario) {
  const YAML::Node params = shippedParameters();
  ASSERT_NO_FATAL_FAILURE(
    loadKnowledgeBase(params["environment_knowledge_base"].as<std::string>()));
  startWorld("yes");
  const auto scenario = params["scenario_specification"].as<std::string>();

  EXPECT_NO_THROW(behavior_controller::initializeTree(scenario, client_));
  EXPECT_THROW(
    behavior_controller::initializeTree("no_such_scenario", client_), std::runtime_error);
}

// The tours read these phrases but nothing in them writes them: the node
// puts the culture knowledge base's utility_phrases on the blackboard.
// Without them both tours fail at their first speech.
TEST_F(ScenarioTest, InitializeTreeProvidesTheTourPhrases) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes");
  auto tree = behavior_controller::initializeTree("lab_tour", client_);

  for (const char * key : kTourPhraseKeys) {
    std::string phrase;
    // arrival_speech may be empty: the tours then skip it (the lab's stops
    // open with their own words).
    const bool may_be_empty = std::string(key) == "arrival_speech";
    EXPECT_TRUE(tree.rootBlackboard()->get(key, phrase) && (may_be_empty || !phrase.empty()))
      << "{" << key << "} is not set";
  }
  unsigned cooldown_msec = 0;
  EXPECT_TRUE(tree.rootBlackboard()->get("visitor_cooldown_msec", cooldown_msec));
  EXPECT_EQ(cooldown_msec, 15000u);  // the default visitor_cooldown, 15 s
}

//=============================================================================
// Tour simulations (lab_tour.xml, dec_Tour.xml)
//=============================================================================

namespace
{

struct Tour
{
  std::string xml;
  std::string environment_kb;
};

void PrintTo(const Tour & tour, std::ostream * os)
{
  *os << tour.xml << " with " << tour.environment_kb;
}

class TourTest : public ScenarioTest, public ::testing::WithParamInterface<Tour>
{
};

}  // namespace

TEST_P(TourTest, VisitorWhoAcceptsIsShownEveryExhibitInOrder) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(GetParam().environment_kb));
  startWorld("yes please", /*turns=*/ 1);   // then quiet: no questions after the exhibits
  auto tree = treeFromFile(dataPath(GetParam().xml), tourBlackboard());
  StatusRecorder recorder(tree);

  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves()
    << "What the robot did:\n" << eventLog();

  // Drive to the start, to every exhibit in tour order, then to standby;
  // welcome, point at each exhibit that has a target (not the start and end
  // stops, whose target is 0, 0, 0), wave goodbye; at each stop Pepper is not
  // already at say "follow me" and, on arrival, "here we are"; then its
  // description, if it has one, and its closing message; after an exhibit
  // (a stop with a target) ask for questions. Where the exhibit is out of the
  // arm's reach, turn to it and back. The last stop says goodbye, so the tour
  // adds none of its own. A stop's own options: a bridge line on the way
  // there, a second project after the closing message, and no turning and
  // pointing where point_at_exhibit is false. With a greeting_pose the tour
  // starts there (Pepper came to the front for the visitor), not at standby.
  Events navigation{tourStart()};
  // A nod to the visitor's yes; a slight bow at a stop tagged
  // BowExtentRespect and at the farewell.
  Events gestures{"gesture welcome", "gesture nod"};
  Events speech = greeted({tourQuestion()});
  Events spins;
  auto & knowledge = KnowledgeManager::instance();
  auto at = knowledge.getGreetingPose().value_or(knowledge.getStandbyPose());
  for (const auto & id : knowledge.getTourSpecification().locationIds) {
    const LocationInfo info = knowledge.getLocationInfo(id);
    navigation.push_back(
      describeNavigation(info.robotPose.x, info.robotPose.y, info.robotPose.theta));
    const auto & target = info.gestureTarget;
    const bool exhibit = target.x != 0.0 || target.y != 0.0 || target.z != 0.0;
    const auto & tags = info.culturalKnowledge;
    if (std::find(tags.begin(), tags.end(), "BowExtentRespect") != tags.end()) {
      gestures.push_back("gesture bow");
    }
    if (exhibit && info.pointAtExhibit) {
      gestures.push_back(describePoint(target.x, target.y, target.z));
    }
    const bool there = std::hypot(info.robotPose.x - at.x, info.robotPose.y - at.y) <= 0.5;
    if (!there) {
      speech.push_back(say("follow_me_speech"));
      if (!info.bridgeMessage.empty()) {
        speech.push_back("say " + info.bridgeMessage);
      }
      if (!KnowledgeManager::instance().getUtilityPhrase("arrival_speech").empty()) {
        speech.push_back(say("arrival_speech"));
      }
    }
    at = info.robotPose;
    if (!info.gestureMessage.empty()) {
      speech.push_back("say " + info.gestureMessage);
    }
    if (!info.closingMessage.empty()) {
      speech.push_back("say " + info.closingMessage);
    }
    if (!info.secondMessage.empty()) {
      speech.push_back("say " + info.secondMessage);
    }
    if (exhibit) {
      speech.push_back(say("after_exhibit_speech"));
    }
    if (const double turn = info.pointAtExhibit ? turnToPoint(info) : 0.0; turn != 0.0) {
      spins.push_back(describeSpin(turn));
      spins.push_back(describeSpin(-turn));
    }
  }
  navigation.push_back(standby());
  gestures.push_back("gesture bow");
  gestures.push_back("gesture wave");   // then a wave as Pepper parts
  speech.push_back(farewell());

  EXPECT_EQ(events("navigate"), navigation);
  EXPECT_EQ(events("gesture"), gestures);
  EXPECT_EQ(events("say"), speech);
  EXPECT_EQ(events("spin"), spins);
  EXPECT_TRUE(recorder.reached("CompletedTour", NodeStatus::SUCCESS));

  // One line in tours.csv: completed, every stop shown.
  const auto record = lastTourRecord();
  ASSERT_EQ(record.size(), 7u);
  EXPECT_EQ(record[kOutcome], "completed");
  EXPECT_EQ(
    record[kShown], std::to_string(knowledge.getTourSpecification().locationIds.size()));
  EXPECT_EQ(record[kQuestions], "0");
}

TEST_P(TourTest, VisitorWhoDeclinesGetsTheShortGoodbye) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(GetParam().environment_kb));
  startWorld("no thank you");
  auto tree = treeFromFile(dataPath(GetParam().xml), tourBlackboard());
  StatusRecorder recorder(tree);

  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves()
    << "What the robot did:\n" << eventLog();

  // With a greeting_pose: to the front for the visitor, then back to the dock.
  const Events drives = KnowledgeManager::instance().getGreetingPose() ?
    Events{tourStart(), standby()} : Events{standby()};
  EXPECT_EQ(events("navigate"), drives);
  EXPECT_EQ(events("gesture"), (Events{"gesture welcome", "gesture bow", "gesture wave"}));
  EXPECT_EQ(
    events("say"),
    greeted(
      {tourQuestion(), say("maybe_another_time_speech"), say("brief_goodbye_speech"),
        farewell()}));
  EXPECT_TRUE(recorder.reached("DeclinedGoodbye", NodeStatus::SUCCESS));
}

INSTANTIATE_TEST_SUITE_P(
  ShippedTours, TourTest,
  ::testing::Values(
    Tour{"lab_tour.xml", "labEnvironmentKnowledgeBase.yaml"},
    Tour{"dec_Tour.xml", "decEnvironmentKnowledgeBase.yaml"},
    Tour{"dec_Tour.xml", "decEnvironmentKnowledgeBase_short.yaml"},
    // The wheel-odometry test tour, with its own standby_pose.
    Tour{"dec_Tour.xml", "testAreaKnowledgeBase.yaml"}),
  [](const ::testing::TestParamInfo<Tour> & info) {
    const auto & tour = info.param;
    const std::string xml = tour.xml.substr(0, tour.xml.find('.'));
    return xml + "_" + tour.environment_kb.substr(0, tour.environment_kb.find('.'));
  });

// Overt attention faces the visitor while Pepper speaks and is off while it
// moves: every drive, every turn to an exhibit and back, and each pointing
// gesture (which turns the head itself).
// Turning the body to the visitor is off there too: a turn would fight the
// drive, or leave the exhibit behind Pepper.
// Replays the event log, tracking the last attention switch before each event.
class AttentionTest : public ScenarioTest, public ::testing::WithParamInterface<Tour>
{
};

TEST_P(AttentionTest, OffWhileMovingOnWhileSpeaking) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(GetParam().environment_kb));
  startWorld("yes please");
  auto tree = treeFromFile(dataPath(GetParam().xml), tourBlackboard());
  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS) << eventLog();

  // An exhibit's description starts together with its pointing gesture, so
  // it may begin during the glance at the exhibit; attention must be back on
  // once Pepper faces the visitor again, for the closing message at the latest.
  // A stop's bridge line is said on the way there, while Pepper drives.
  std::set<std::string> descriptions;
  auto & knowledge = KnowledgeManager::instance();
  for (const auto & id : knowledge.getTourSpecification().locationIds) {
    const LocationInfo info = knowledge.getLocationInfo(id);
    descriptions.insert("say " + info.gestureMessage);
    if (!info.bridgeMessage.empty()) {
      descriptions.insert("say " + info.bridgeMessage);
    }
  }

  std::string attention = "unknown";
  std::string turning = "unknown";
  size_t turned_on = 0;
  bool pointing = false;   // a pointing gesture whose attention is not back on yet
  size_t drives = 0, points = 0, lines = 0;
  for (const auto & event : events()) {
    if (event == "attention on" || event == "attention off") {
      attention = event;
      if (event == "attention on") {
        pointing = false;
      }
    } else if (event == "turning on" || event == "turning off") {
      turning = event;
      turned_on += event == "turning on";
    } else if (event.rfind("navigate", 0) == 0) {
      ++drives;
      EXPECT_EQ(turning, "turning off") << "drove with turning on: " << event;
      EXPECT_EQ(attention, "attention off") << "drove with attention on: " << event;
      EXPECT_FALSE(pointing) << "attention not restored after pointing, before: " << event;
    } else if (event.rfind("spin", 0) == 0) {
      EXPECT_EQ(turning, "turning off") << "turned with turning on: " << event;
      EXPECT_EQ(attention, "attention off") << "turned with attention on: " << event;
    } else if (event.rfind("gesture point", 0) == 0) {
      ++points;
      pointing = true;
      EXPECT_EQ(turning, "turning off") << "pointed with turning on: " << event;
      EXPECT_EQ(attention, "attention off") << "pointed with attention on: " << event;
    } else if (event.rfind("say ", 0) == 0) {
      ++lines;
      if (!descriptions.count(event)) {
        EXPECT_EQ(attention, "attention on") << "spoke with attention off: " << event;
      }
    }
  }
  EXPECT_GT(drives, 0u);
  EXPECT_GT(points, 0u);
  EXPECT_GT(turned_on, points) << "for the greeting, and at every exhibit";
  EXPECT_GT(lines, 0u);
  EXPECT_FALSE(pointing) << "attention not restored after the last pointing gesture";
  EXPECT_EQ(attention, "attention on") << "the tour must end facing the next visitor";
}

INSTANTIATE_TEST_SUITE_P(
  ShippedTours, AttentionTest,
  ::testing::Values(
    Tour{"lab_tour.xml", "labEnvironmentKnowledgeBase.yaml"},
    Tour{"dec_Tour.xml", "decEnvironmentKnowledgeBase_short.yaml"},
    Tour{"dec_Tour.xml", "testAreaKnowledgeBase.yaml"}),
  [](const ::testing::TestParamInfo<Tour> & info) {
    const auto & tour = info.param;
    return tour.xml.substr(0, tour.xml.find('.')) + "_" +
    tour.environment_kb.substr(0, tour.environment_kb.find('.'));
  });

// idle_animation: false (the wheel-odometry test tour) skips every
// AnimateBehavior and StopAnimateBehavior, and the Parallels they sit in still
// wait for their other child: the tour runs to the end, unchanged otherwise.
TEST_F(ScenarioTest, TourWithoutIdleAnimationSendsNoAnimation) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase("testAreaKnowledgeBase.yaml"));
  ASSERT_FALSE(KnowledgeManager::instance().isIdleAnimationEnabled());
  startWorld("yes please");
  auto tree = treeFromFile(dataPath("dec_Tour.xml"), tourBlackboard());
  StatusRecorder recorder(tree);

  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves()
    << "What the robot did:\n" << eventLog();
  EXPECT_TRUE(events("animate").empty()) << eventLog();
  EXPECT_TRUE(recorder.reached("CompletedTour", NodeStatus::SUCCESS));
  // Every stop still visited, plus the standby pose before and after.
  EXPECT_EQ(
    events("navigate").size(),
    KnowledgeManager::instance().getTourSpecification().locationIds.size() + 2);
}

TEST_F(ScenarioTest, TourWithIdleAnimationAnimates) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase("decEnvironmentKnowledgeBase_short.yaml"));
  ASSERT_TRUE(KnowledgeManager::instance().isIdleAnimationEnabled());
  startWorld("yes please");
  auto tree = treeFromFile(dataPath("dec_Tour.xml"), tourBlackboard());
  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS) << eventLog();
  EXPECT_FALSE(events("animate").empty());
}

// The idle animation (which also turns the base) is only for waiting: for a
// visitor, and in the cooldown after the goodbye. It is stopped before Pepper
// first speaks and not started again until Pepper has said its last word, so
// the TTS node's co-speech gestures move Pepper while it talks.
TEST_P(TourTest, NoIdleAnimationWhilePepperTalks) {
  const Tour & tour = GetParam();
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(tour.environment_kb));
  if (!KnowledgeManager::instance().isIdleAnimationEnabled()) {
    GTEST_SKIP() << tour.environment_kb << " has no idle animation";
  }
  startWorld("yes please");
  auto tree = treeFromFile(dataPath(tour.xml), tourBlackboard());
  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS) << eventLog();

  const Events all = events();
  const auto is_say = [](const std::string & e) {return e.rfind("say", 0) == 0;};
  const auto first_say = std::find_if(all.begin(), all.end(), is_say);
  const auto last_say = std::find_if(all.rbegin(), all.rend(), is_say).base();
  ASSERT_NE(first_say, all.end()) << eventLog();

  // Waiting for the visitor: animated, then stopped before the first word.
  const auto animate_before = std::find(
    std::make_reverse_iterator(first_say), all.rend(), "animate").base();
  ASSERT_NE(animate_before, all.begin()) << "no animation while waiting\n" << eventLog();
  EXPECT_NE(std::find(animate_before, first_say, "stop animation"), first_say)
    << "animation not stopped before Pepper spoke\n" << eventLog();
  // From the first word to the last: no animation.
  EXPECT_EQ(std::find(first_say, last_say, "animate"), last_say)
    << "animation started while Pepper talks\n" << eventLog();
}

// The node re-ticks the tree once a tour ends, so the next visitor gets a new
// tour on the same blackboard. A visitor who declined must not leave the next
// one, who accepts, with the short goodbye. The second tour also halts
// DetectVisitor's AnimateBehavior on the tick it sends its goal (the visitor
// is already in view): without the halt-crash fix on the pepper4dec branch of
// yohatad/BehaviorTree.ROS2, that aborts the process.
TEST_F(ScenarioTest, NextTourStartsAfreshAfterADecline) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("no thank you");
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  {
    StatusRecorder first(tree);
    ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS)
      << "Leaf nodes that failed:\n" << first.failedLeaves();
    ASSERT_TRUE(first.reached("DeclinedGoodbye", NodeStatus::SUCCESS));
  }

  setVisitorSays("yes please");
  StatusRecorder second(tree);
  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << second.failedLeaves()
    << "What the robot did:\n" << eventLog();
  EXPECT_TRUE(second.reached("CompletedTour", NodeStatus::SUCCESS));
  EXPECT_FALSE(second.reached("DeclinedGoodbye", NodeStatus::SUCCESS));
  const auto tour_stops = KnowledgeManager::instance().getTourSpecification().locationIds.size();
  EXPECT_EQ(events("navigate").size(), 1 + (tour_stops + 2)) << eventLog();
}

// Silence: speech recognition hears nothing and aborts. The microphone must not stay on; the
// question is asked once more, and the visitor gets the declined goodbye.
TEST_F(ScenarioTest, VisitorWhoStaysSilentLeavesTheMicOff) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes", /*turns=*/ 0);  // never heard
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  StatusRecorder recorder(tree);

  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves()
    << "What the robot did:\n" << eventLog();

  const Events mic = events("mic");
  ASSERT_FALSE(mic.empty());
  EXPECT_EQ(mic.back(), "mic off") << eventLog();
  EXPECT_EQ(
    events("say"),
    greeted(
      {tourQuestion(), say("repeat_question_speech"), say("maybe_another_time_speech"),
        say("brief_goodbye_speech"), farewell()}));
  EXPECT_TRUE(recorder.reached("DeclinedGoodbye", NodeStatus::SUCCESS));
}

// An answer that is neither yes nor no gets the question once more; a second
// unclear answer declines.
TEST_F(ScenarioTest, UnclearAnswerIsAskedOnceMoreThenDeclines) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("hmm, perhaps");
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  StatusRecorder recorder(tree);

  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves()
    << "What the robot did:\n" << eventLog();

  EXPECT_EQ(
    events("say"),
    greeted(
      {tourQuestion(), say("repeat_question_speech"), say("maybe_another_time_speech"),
        say("brief_goodbye_speech"), farewell()}));
  EXPECT_EQ(events("ask").size(), 2u) << eventLog();
  EXPECT_TRUE(recorder.reached("DeclinedGoodbye", NodeStatus::SUCCESS));
}

TEST_F(ScenarioTest, UnclearAnswerThenYesStartsTheTour) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("hmm");
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  StatusRecorder recorder(tree);

  // Answer yes once the question is asked again, before the mic is back on.
  const std::string asked_again = say("repeat_question_speech");
  tickUntil(tree, [&]() {return !events(asked_again).empty();}, milliseconds(30000));
  ASSERT_FALSE(events(asked_again).empty()) << eventLog();
  setVisitorSays("yes please");

  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves()
    << "What the robot did:\n" << eventLog();
  EXPECT_TRUE(recorder.reached("CompletedTour", NodeStatus::SUCCESS));
}

// An exhibit Pepper cannot reach is skipped with an apology; the tour goes on
// to the next one and ends as a completed tour, not as a declined one.
// At stop 2 of a test tour on Pepper, gesture_execution refused to point
// (target judged behind the robot), and the tour apologised that it could
// not get to an exhibit it was standing at. A failed pointing gesture must
// not fail the stop: the exhibit is described without pointing, there is no
// apology, and attention is back on.
TEST_F(ScenarioTest, FailedPointingStillDescribesTheExhibitWithoutApology) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase("testAreaKnowledgeBase.yaml"));
  auto & knowledge = KnowledgeManager::instance();
  const auto & stops = knowledge.getTourSpecification().locationIds;
  ASSERT_GE(stops.size(), 2u);
  const LocationInfo stop = knowledge.getLocationInfo(stops[1]);
  const std::string point =
    describePoint(stop.gestureTarget.x, stop.gestureTarget.y, stop.gestureTarget.z);
  startWorld("yes please");
  makePointingFail(point);
  auto tree = treeFromFile(dataPath("dec_Tour.xml"), tourBlackboard());
  StatusRecorder recorder(tree);

  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves()
    << "What the robot did:\n" << eventLog();

  EXPECT_EQ(events("gesture failed: " + point).size(), 1u) << eventLog();
  const Events speech = events("say");
  EXPECT_EQ(std::count(speech.begin(), speech.end(), "say " + stop.gestureMessage), 1)
    << "the exhibit is still described\n" << eventLog();
  EXPECT_EQ(
    std::count(speech.begin(), speech.end(), say("exhibit_unreachable_speech")), 0)
    << "no apology for an exhibit Pepper reached\n" << eventLog();
  // Every stop is still visited, and the tour completes.
  EXPECT_EQ(events("navigate").size(), stops.size() + 2) << eventLog();
  EXPECT_TRUE(recorder.reached("CompletedTour", NodeStatus::SUCCESS));
  // Attention comes back on after the failed gesture.
  const Events all = events();
  const auto failed = std::find(all.begin(), all.end(), "gesture failed: " + point);
  ASSERT_NE(failed, all.end());
  EXPECT_NE(std::find(failed, all.end(), "attention on"), all.end()) << eventLog();
}

// An exhibit behind Pepper: turn to it, point while describing it, turn back
// to the visitors, and only then the closing message.
TEST_F(ScenarioTest, ExhibitBehindPepperIsPointedAtAndClosedFacingTheVisitors) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  const LocationInfo stop = KnowledgeManager::instance().getLocationInfo("3");
  const double turn = turnToPoint(stop);
  // Pepper turns until the exhibit is 70 degrees to its side.
  ASSERT_GT(std::abs(turn), 20.0 * M_PI / 180.0) << "the Lynxmotion is behind Pepper";
  ASSERT_FALSE(stop.closingMessage.empty());
  startWorld("yes please");
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS) << eventLog();

  const Events all = events();
  const auto at = [&all](const std::string & event) {
      return std::find(all.begin(), all.end(), event) - all.begin();
    };
  const auto there = at(describeSpin(turn));
  const auto point =
    at(describePoint(stop.gestureTarget.x, stop.gestureTarget.y, stop.gestureTarget.z));
  const auto description = at("say " + stop.gestureMessage);
  const auto back = at(describeSpin(-turn));
  const auto closing = at("say " + stop.closingMessage);
  ASSERT_LT(closing, static_cast<std::ptrdiff_t>(all.size())) << eventLog();
  EXPECT_LT(there, point) << eventLog();
  EXPECT_LT(there, description) << eventLog();
  EXPECT_LT(point, back) << eventLog();
  EXPECT_LT(back, closing) << eventLog();
}

// Nav2 stops a turn when something is in the way. The stop still succeeds, and
// the turn back undoes only what was turned.
TEST_F(ScenarioTest, FailedTurnsDoNotFailTheStop) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  auto & knowledge = KnowledgeManager::instance();
  const double turn = turnToPoint(knowledge.getLocationInfo("3"));
  startWorld("yes please");
  makeTurnsFail();
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  StatusRecorder recorder(tree);
  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS) << eventLog();

  const Events speech = events("say");
  EXPECT_EQ(
    std::count(speech.begin(), speech.end(), say("exhibit_unreachable_speech")), 0) << eventLog();
  EXPECT_EQ(events(describeSpin(-turn / 2.0)).size(), 1u) << eventLog();
  EXPECT_TRUE(recorder.reached("CompletedTour", NodeStatus::SUCCESS));
}

TEST_F(ScenarioTest, UnreachableExhibitIsSkippedWithAnApology) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  auto & knowledge = KnowledgeManager::instance();
  const auto & stops = knowledge.getTourSpecification().locationIds;
  ASSERT_GE(stops.size(), 3u);
  const LocationInfo skipped = knowledge.getLocationInfo(stops[1]);
  const std::string unreachable =
    describeNavigation(skipped.robotPose.x, skipped.robotPose.y, skipped.robotPose.theta);
  startWorld("yes please");
  makeUnreachable(unreachable);
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  StatusRecorder recorder(tree);

  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves()
    << "What the robot did:\n" << eventLog();

  EXPECT_EQ(events(unreachable).size(), 3u) << "three attempts\n" << eventLog();
  const Events speech = events("say");
  EXPECT_EQ(
    std::count(speech.begin(), speech.end(), say("exhibit_unreachable_speech")), 1)
    << eventLog();
  EXPECT_EQ(
    std::count(speech.begin(), speech.end(), "say " + skipped.gestureMessage), 0)
    << "the skipped exhibit is not described\n" << eventLog();
  const LocationInfo next = knowledge.getLocationInfo(stops[2]);
  EXPECT_EQ(
    events(describeNavigation(next.robotPose.x, next.robotPose.y, next.robotPose.theta)).size(),
    1u) << "the tour goes on\n" << eventLog();
  EXPECT_TRUE(recorder.reached("CompletedTour", NodeStatus::SUCCESS));
  EXPECT_FALSE(recorder.reached("DeclinedGoodbye", NodeStatus::SUCCESS));
}

// When the tour cannot start (the start position is unreachable) Pepper
// apologises and says the short goodbye; the visitor did not decline.
TEST_F(ScenarioTest, TourThatCannotStartEndsWithAnApology) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes please");
  makeUnreachable(standby());
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  StatusRecorder recorder(tree);

  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves()
    << "What the robot did:\n" << eventLog();

  EXPECT_EQ(
    events("say"),
    greeted(
      {tourQuestion(), say("tour_failed_speech"), say("brief_goodbye_speech"),
        farewell()}));
  EXPECT_TRUE(recorder.reached("FailedGoodbye", NodeStatus::SUCCESS));
  EXPECT_FALSE(recorder.reached("DeclinedGoodbye", NodeStatus::SUCCESS));
}

// After the goodbye the tree waits visitor_cooldown before it starts again, so
// the visitor who just left is not greeted again at once.
TEST_F(ScenarioTest, TourWaitsBeforeLookingForTheNextVisitor) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("no thank you");
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard(/*cooldown_msec=*/ 500));
  StatusRecorder recorder(tree);

  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves()
    << "What the robot did:\n" << eventLog();
  EXPECT_TRUE(recorder.reached("Sleep", NodeStatus::RUNNING));
  EXPECT_TRUE(recorder.reached("VisitorCooldown", NodeStatus::SUCCESS));
}

//=============================================================================
// Tour flow: the visitor (section 1 of the board)
//=============================================================================

namespace
{
/// The description of the tour stop at @p index, as said.
std::string description(size_t index)
{
  auto & knowledge = KnowledgeManager::instance();
  return "say " +
         knowledge.getLocationInfo(knowledge.getTourSpecification().locationIds.at(index))
         .gestureMessage;
}

/// "navigate ..." to the tour stop at @p index.
std::string driveTo(size_t index)
{
  auto & knowledge = KnowledgeManager::instance();
  const auto pose =
    knowledge.getLocationInfo(knowledge.getTourSpecification().locationIds.at(index)).robotPose;
  return describeNavigation(pose.x, pose.y, pose.theta);
}

size_t count(const Events & events, const std::string & event)
{
  return static_cast<size_t>(std::count(events.begin(), events.end(), event));
}
}  // namespace

// Pepper greets only someone who makes eye contact within greet_distance
// (2 m): not the visitor looking from 3 m, the same visitor at 1.5 m.
TEST_F(ScenarioTest, GreetsOnlyAVisitorWhoLooksFromCloseEnough) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("no thank you");
  setVisitorDistance(3.0);
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());

  EXPECT_EQ(tickFor(tree, milliseconds(1500)), NodeStatus::RUNNING);
  EXPECT_TRUE(events("say").empty()) << eventLog();
  setVisitorDistance(1.5);
  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS) << eventLog();
  ASSERT_FALSE(events("say").empty());
  EXPECT_EQ(events("say").front(), say("greeting_speech"));
}

// At a stop Pepper waits for the visitor to come within follow_distance
// (1.5 m) before it speaks; when they do not, it asks whether to wait, and
// goes on once they come.
TEST_F(ScenarioTest, WaitsAtAStopForTheVisitorToCatchUp) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes please", /*turns=*/ 1);
  auto blackboard = tourBlackboard();
  blackboard->set<double>("visitor_wait", 0.5);
  auto tree = treeFromFile(dataPath("lab_tour.xml"), blackboard);
  StatusRecorder recorder(tree);

  // The visitor stays back once the tour has started.
  tickUntil(tree, [&]() {return !events("navigate").empty();}, milliseconds(30000));
  setVisitorDistance(3.0);
  const std::string ask = say("wait_for_visitor_speech");
  tickUntil(tree, [&]() {return !events(ask).empty();}, milliseconds(30000));
  ASSERT_FALSE(events(ask).empty()) << eventLog();
  EXPECT_TRUE(events(description(0)).empty()) << "nothing said before they come\n" << eventLog();
  setVisitorDistance(1.2);

  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves() << eventLog();
  EXPECT_EQ(events(description(0)).size(), 1u) << eventLog();
  EXPECT_TRUE(events(say("wait_given_up_speech")).empty()) << eventLog();
  EXPECT_TRUE(recorder.reached("CompletedTour", NodeStatus::SUCCESS));
}

// Nobody comes: Pepper says goodbye at the stop, ends the tour without a
// wave and drives back.
TEST_F(ScenarioTest, EndsTheTourWhenNobodyComesToAStop) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes please", /*turns=*/ 1);
  auto blackboard = tourBlackboard();
  blackboard->set<double>("visitor_wait", 0.3);
  auto tree = treeFromFile(dataPath("lab_tour.xml"), blackboard);
  StatusRecorder recorder(tree);

  tickUntil(tree, [&]() {return !events("navigate").empty();}, milliseconds(30000));
  setVisitorDistance(3.0);
  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves() << eventLog();

  EXPECT_EQ(
    events("say"),
    greeted({tourQuestion(), say("wait_for_visitor_speech"), say("wait_given_up_speech")}));
  // The visitor has gone: no farewell
  EXPECT_TRUE(events("gesture wave").empty()) << eventLog();
  EXPECT_TRUE(events(farewell()).empty()) << eventLog();
  EXPECT_EQ(events("navigate").back(), standby());
  EXPECT_TRUE(recorder.reached("NobodyCame", NodeStatus::FAILURE));
  EXPECT_TRUE(recorder.reached("NoGoodbye", NodeStatus::SUCCESS));
  const auto record = lastTourRecord();
  ASSERT_EQ(record.size(), 7u);
  EXPECT_EQ(record[kOutcome], "visitor_left");
}

// The visitor walks away during an exhibit. Before the next stop Pepper looks
// for them: waits, asks, turns round and looks behind; then ends the tour
// without a word or a wave and drives back.
TEST_F(ScenarioTest, LooksForAVisitorWhoLeftThenEndsTheTour) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes please", /*turns=*/ 1);
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  StatusRecorder recorder(tree);

  tickUntil(tree, [&]() {return !events(description(1)).empty();}, milliseconds(60000));
  ASSERT_FALSE(events(description(1)).empty()) << eventLog();
  setVisitorPresent(false);
  // Not ticked meanwhile: the last face seen is older than a second.
  std::this_thread::sleep_for(milliseconds(1500));

  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves() << eventLog();
  const Events speech = events("say");
  EXPECT_EQ(count(speech, say("still_there_speech")), 1u) << eventLog();
  EXPECT_EQ(speech.back(), say("still_there_speech")) << "nothing after it\n" << eventLog();
  // The turns to point at stop 1 and back, then round to look behind.
  ASSERT_FALSE(events("spin").empty());
  EXPECT_EQ(events("spin").back(), describeSpin(M_PI)) << eventLog();
  EXPECT_TRUE(events(driveTo(2)).empty()) << eventLog();
  EXPECT_TRUE(events("gesture wave").empty()) << eventLog();
  EXPECT_EQ(events("navigate").back(), standby());
  EXPECT_TRUE(recorder.reached("VisitorLeft", NodeStatus::FAILURE));
  EXPECT_EQ(lastTourRecord().at(kOutcome), "visitor_left");
}

// "That's enough" after an exhibit ends the tour with its own goodbye.
TEST_F(ScenarioTest, VisitorCanEndTheTourAfterAnExhibit) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes please");
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  StatusRecorder recorder(tree);

  const std::string questions = say("after_exhibit_speech");
  tickUntil(tree, [&]() {return !events(questions).empty();}, milliseconds(60000));
  setVisitorSays("That's enough, thank you");
  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves() << eventLog();

  const Events said = events("say");
  ASSERT_GE(said.size(), 2u);
  EXPECT_EQ(said[said.size() - 2], say("tour_stopped_speech")) << eventLog();
  EXPECT_EQ(said.back(), farewell()) << eventLog();
  EXPECT_TRUE(events(driveTo(2)).empty()) << eventLog();
  EXPECT_TRUE(recorder.reached("StoppedGoodbye", NodeStatus::SUCCESS));
  EXPECT_EQ(events("navigate").back(), standby());
  EXPECT_EQ(lastTourRecord().at(kOutcome), "stopped");
}

// "Skip the next one": Pepper skips the next stop and goes on with the one
// after it.
TEST_F(ScenarioTest, VisitorCanSkipTheNextStop) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes please");
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  StatusRecorder recorder(tree);

  tickUntil(
    tree, [&]() {return !events(say("after_exhibit_speech")).empty();}, milliseconds(60000));
  setVisitorSays("Skip the next one");
  tickUntil(tree, [&]() {return !events(say("skip_speech")).empty();}, milliseconds(30000));
  ASSERT_FALSE(events(say("skip_speech")).empty()) << eventLog();
  setVisitorSays("");   // nothing more to ask
  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves() << eventLog();

  EXPECT_TRUE(events(driveTo(2)).empty()) << "stop 2 skipped\n" << eventLog();
  EXPECT_EQ(events(driveTo(3)).size(), 1u) << eventLog();
  EXPECT_TRUE(recorder.reached("CompletedTour", NodeStatus::SUCCESS));
  EXPECT_EQ(lastTourRecord().at(kSkipped), "1");
}

// "Say that again": the exhibit's description once more.
TEST_F(ScenarioTest, VisitorCanHaveTheExhibitRepeated) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes please");
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());

  tickUntil(
    tree, [&]() {return !events(say("after_exhibit_speech")).empty();}, milliseconds(60000));
  setVisitorSays("Say that again please");
  tickUntil(tree, [&]() {return events(description(1)).size() == 2u;}, milliseconds(30000));
  setVisitorSays("");
  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS) << eventLog();
  EXPECT_EQ(events(description(1)).size(), 2u) << eventLog();
}

// A question after an exhibit goes to conversation_manager and its answer is
// said; Pepper asks whether there is anything else, and moves on at "no".
TEST_F(ScenarioTest, QuestionsAfterAnExhibitAreAnswered) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes please");
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());

  tickUntil(
    tree, [&]() {return !events(say("after_exhibit_speech")).empty();}, milliseconds(60000));
  const std::string question = "What is the Roomba used for in class";
  setVisitorSays(question);
  const std::string answer = "say Answer to: " + question;
  tickUntil(tree, [&]() {return !events(answer).empty();}, milliseconds(30000));
  setVisitorSays("No thanks");
  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS) << eventLog();

  const Events speech = events("say");
  const auto at = std::find(speech.begin(), speech.end(), answer);
  ASSERT_NE(at, speech.end()) << eventLog();
  ASSERT_NE(at + 1, speech.end());
  EXPECT_EQ(*(at + 1), say("anything_else_speech"));
  EXPECT_EQ(count(speech, answer), 1u) << eventLog();
  EXPECT_EQ(events("ask " + question).size(), 1u) << eventLog();
  EXPECT_EQ(lastTourRecord().at(kQuestions), "1");
  // A nod to the yes to the tour, and one while preparing the answer
  EXPECT_EQ(events("gesture nod").size(), 2u) << eventLog();
}

// "Thank you" after an exhibit: "You are welcome" with a slight bow, and on
// to the next stop.
TEST_F(ScenarioTest, VisitorWhoSaysThankYouGetsABowAndTheTourGoesOn) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes please");
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());

  tickUntil(
    tree, [&]() {return !events(say("after_exhibit_speech")).empty();}, milliseconds(60000));
  const size_t bows = events("gesture bow").size();
  setVisitorSays("Thank you");
  tickUntil(
    tree, [&]() {return !events(say("you_are_welcome_speech")).empty();}, milliseconds(30000));
  setVisitorSays("");
  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS) << eventLog();

  EXPECT_GT(events("gesture bow").size(), bows) << eventLog();
  EXPECT_FALSE(events(driveTo(2)).empty()) << eventLog();
  EXPECT_TRUE(events("ask Thank you").empty()) << eventLog();
  EXPECT_EQ(lastTourRecord().at(kOutcome), "completed");
}

// Pepper lets the visitor greet first: it listens before its greeting.
TEST_F(ScenarioTest, PepperListensBeforeItGreets) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("no thank you");
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS) << eventLog();

  // The greeting gesture and "Muraho" start together: either is logged first.
  const Events all = events();
  const auto greeting = std::find_if(
    all.begin(), all.end(), [](const std::string & event) {
      return event == "gesture welcome" || event.rfind("say ", 0) == 0;
    });
  ASSERT_NE(greeting, all.end()) << eventLog();
  const Events before(all.begin(), greeting);
  EXPECT_EQ(count(before, "mic on"), 1u) << eventLog();
  EXPECT_EQ(count(before, "recognize"), 1u) << eventLog();
  EXPECT_EQ(before.back(), "mic off") << eventLog();
  EXPECT_TRUE(events("say").front() == say("greeting_speech")) << eventLog();
}

// With language "rw", Pepper greets with "Muraho" and thanks with "Murakoze"
// (Kinyarwanda) instead of "Hello" and "Thank you".
TEST_F(ScenarioTest, KinyarwandaGreetingAndThanksWithLanguageRw) {
  ASSERT_NO_FATAL_FAILURE(
    loadKnowledgeBase(labGreetingAtStandby(), "language: \"rw\"\n"));
  startWorld("no thank you");
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS) << eventLog();

  const Events said = events("say");
  ASSERT_FALSE(said.empty()) << eventLog();
  EXPECT_EQ(said.front(), say("kinyarwanda_greeting_speech")) << eventLog();
  EXPECT_EQ(said.back(), say("kinyarwanda_thanks_speech")) << eventLog();
  EXPECT_EQ(count(said, say("greeting_speech")), 0u) << eventLog();
  EXPECT_EQ(count(said, farewell()), 0u) << eventLog();
}

// The preamble before the tour question and the parting phrase (D1.2 2-22,
// 2-25): "How are you?" gets the visitor's answer and "I am well, thank you".
TEST_F(ScenarioTest, VisitorHearsAPreambleAndAPartingPhrase) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("fine thank you", /*turns=*/ 1);
  auto blackboard = tourBlackboard();
  blackboard->set<bool>("norm_social_phrases", true);
  auto tree = treeFromFile(dataPath("lab_tour.xml"), blackboard);
  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS) << eventLog();

  auto & knowledge = KnowledgeManager::instance();
  const std::string preamble = "say " + knowledge.getCultureValues().at("phrase_preamble_english");
  const std::string parting = "say " + knowledge.getCultureValues().at("phrase_social_english");
  EXPECT_EQ(
    events("say"),
    greeted(
      {preamble, say("preamble_reply_speech"), tourQuestion(),
        say("repeat_question_speech"), say("maybe_another_time_speech"),
        say("brief_goodbye_speech"), parting, farewell()}));
}

// With norm_formal_title on, a group (two faces close by) is addressed as
// "honoured guests" and hears the _group variants.
TEST_F(ScenarioTest, GroupIsAddressedAsAGroup) {
  ASSERT_NO_FATAL_FAILURE(
    loadKnowledgeBase(labGreetingAtStandby(), "norm_formal_title: true\n"));
  startWorld("no thank you");
  setVisitorCount(2);
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS) << eventLog();

  auto & knowledge = KnowledgeManager::instance();
  const std::string welcome = "say " + behavior_controller::fillTitle(
    knowledge.getUtilityPhrase("welcome_speech"),
    knowledge.getUtilityPhrase("title_neutral_group"));
  EXPECT_EQ(count(events("say"), welcome), 1u) << eventLog();
}

// The tablet (tablet): views from the idle one to the goodbye, the exhibits
// with their names, and a Yes button that answers the tour question for a
// visitor who says nothing.
TEST_F(ScenarioTest, TabletShowsTheTourAndItsYesButtonAnswers) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes", /*turns=*/ 0);   // never heard: only the button answers
  auto shown = std::make_shared<std::vector<std::string>>();
  auto shown_mutex = std::make_shared<std::mutex>();
  auto display = client_->create_subscription<StringMsg>(
    "/naoqi_driver/tablet/display", 10, [shown, shown_mutex](const StringMsg & msg) {
      std::lock_guard<std::mutex> lock(*shown_mutex);
      shown->push_back(msg.data);
    });
  publishEvery<StringMsg>(
    "/naoqi_driver/tablet/answer", milliseconds(100), []() {
      StringMsg msg;
      msg.data = "yes";
      return msg;
    });
  auto blackboard = tourBlackboard();
  blackboard->set<bool>("tablet", true);
  auto tree = treeFromFile(dataPath("lab_tour.xml"), blackboard);
  StatusRecorder recorder(tree);
  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves() << eventLog();
  EXPECT_TRUE(recorder.reached("CompletedTour", NodeStatus::SUCCESS)) << eventLog();

  std::vector<std::string> views;
  {
    std::lock_guard<std::mutex> lock(*shown_mutex);
    views = *shown;
  }
  // The views in order, each once at least
  const std::vector<std::string> expected{
    R"("view":"idle")", R"("view":"welcome")", R"("view":"question")", R"("view":"tour")",
    R"("view":"exhibit")", R"("view":"goodbye")"};
  size_t next = 0;
  for (const auto & view : views) {
    if (next < expected.size() && view.find(expected[next]) != std::string::npos) {
      ++next;
    }
  }
  std::string all;
  for (const auto & view : views) {
    all += view + "\n";
  }
  EXPECT_EQ(next, expected.size()) << all;
  EXPECT_NE(
    all.find(R"("buttons":[{"label":"Yes","answer":"yes"},{"label":"No","answer":"no"}])"),
    std::string::npos) << all;
  EXPECT_NE(all.find(R"("title":"Roomba")"), std::string::npos) << all;
  // The tour question was answered by the button: no second asking
  EXPECT_EQ(count(events("say"), say("repeat_question_speech")), 0u) << eventLog();
}

// With the tablet, an unclear answer gets the question again and the offer
// of the buttons (board 1.7).
TEST_F(ScenarioTest, TabletButtonsAreOfferedWhenTheAnswerIsUnclear) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("hmm, perhaps");
  auto blackboard = tourBlackboard();
  blackboard->set<bool>("tablet", true);
  auto tree = treeFromFile(dataPath("lab_tour.xml"), blackboard);
  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS) << eventLog();
  EXPECT_EQ(
    events("say"),
    greeted(
      {tourQuestion(), say("repeat_question_speech"), say("press_yes_no_speech"),
        say("maybe_another_time_speech"), say("brief_goodbye_speech"), farewell()}));
}

// At the DEC Pepper waits at the dock (standby_pose) without a word. For a
// visitor it first comes to the front (greeting_pose) and greets them there;
// the goodbye is said at the last stop, and Pepper drives back to the dock
// without a word (user, 2026-12-28).
TEST_F(ScenarioTest, GreetsAtTheFrontAndReturnsToTheDockSilently) {
  YAML::Node kb = YAML::LoadFile(dataPath("decEnvironmentKnowledgeBase_short.yaml"));
  const std::string first = kb["tour_specification"][0].as<std::string>();
  const YAML::Node front = kb["locations"][first]["robot_location_pose"];
  kb["greeting_pose"] = YAML::Clone(front);
  kb["standby_pose"]["x"] = front["x"].as<double>() + 3.0;
  kb["standby_pose"]["y"] = front["y"].as<double>();
  kb["standby_pose"]["theta"] = 90.0;
  const std::string file = ::testing::TempDir() + "behavior_controller_dock_kb.yaml";
  std::ofstream(file) << kb;
  ASSERT_NO_FATAL_FAILURE(
    loadKnowledgeBase(std::filesystem::relative(file, dataPath("")).string()));
  ASSERT_TRUE(KnowledgeManager::instance().getGreetingPose().has_value());
  startWorld("yes please");
  auto tree = treeFromFile(dataPath("dec_Tour.xml"), tourBlackboard());
  StatusRecorder recorder(tree);
  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS) << eventLog();

  const Events all = events();
  const auto isSay = [](const std::string & e) {return e.rfind("say ", 0) == 0;};
  const auto isDrive = [](const std::string & e) {return e.rfind("navigate ", 0) == 0;};
  const std::string toFront = describeNavigation(
    front["x"].as<double>(), front["y"].as<double>(), front["theta"].as<double>());
  // The first drive is to the front, before a word is said
  const auto firstDrive = std::find_if(all.begin(), all.end(), isDrive);
  ASSERT_NE(firstDrive, all.end()) << eventLog();
  EXPECT_EQ(*firstDrive, toFront) << eventLog();
  EXPECT_EQ(std::find_if(all.begin(), firstDrive, isSay), firstDrive) << eventLog();
  // Not back to the dock before the tour: the next drive is not to it
  const Events drives = events("navigate");
  ASSERT_GE(drives.size(), 2u);
  EXPECT_NE(drives[1], standby()) << eventLog();
  // The last drive is to the dock, and nothing is said after it
  EXPECT_EQ(drives.back(), standby()) << eventLog();
  const auto lastDrive = std::find_if(all.rbegin(), all.rend(), isDrive);
  EXPECT_EQ(std::find_if(all.rbegin(), lastDrive, isSay), lastDrive) << eventLog();
  EXPECT_TRUE(recorder.reached("CompletedTour", NodeStatus::SUCCESS)) << eventLog();
}

// A stop's bridge line is said on the way to it: after "follow me", before
// the arrival line and the stop's own words.
TEST_F(ScenarioTest, BridgeLineIsSaidOnTheWayToItsStop) {
  YAML::Node kb = YAML::LoadFile(dataPath("decEnvironmentKnowledgeBase_short.yaml"));
  const std::string second = kb["tour_specification"][1].as<std::string>();
  kb["locations"][second]["bridge_message_english"] = "Next, something special.";
  const std::string file = ::testing::TempDir() + "behavior_controller_bridge_kb.yaml";
  std::ofstream(file) << kb;
  ASSERT_NO_FATAL_FAILURE(
    loadKnowledgeBase(std::filesystem::relative(file, dataPath("")).string()));
  startWorld("yes please");
  auto tree = treeFromFile(dataPath("dec_Tour.xml"), tourBlackboard());
  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS) << eventLog();

  const LocationInfo stop = KnowledgeManager::instance().getLocationInfo(second);
  const Events said = events("say");
  const auto bridge = std::find(said.begin(), said.end(), "say Next, something special.");
  ASSERT_NE(bridge, said.end()) << eventLog();
  EXPECT_EQ(std::count(said.begin(), said.end(), "say Next, something special."), 1);
  ASSERT_NE(bridge, said.begin());
  EXPECT_EQ(*(bridge - 1), say("follow_me_speech")) << eventLog();
  const auto words = std::find(bridge, said.end(), "say " + stop.gestureMessage);
  EXPECT_NE(words, said.end()) << eventLog();
}

// A stop with point_at_exhibit false (a booth right beside it): no turn to it
// and no pointing, but the same words and the question after it.
TEST_F(ScenarioTest, StopWithoutPointingIsDescribedFacingTheVisitors) {
  YAML::Node kb = YAML::LoadFile(dataPath("decEnvironmentKnowledgeBase_short.yaml"));
  const std::string second = kb["tour_specification"][1].as<std::string>();
  kb["locations"][second]["point_at_exhibit"] = false;
  const std::string file = ::testing::TempDir() + "behavior_controller_no_point_kb.yaml";
  std::ofstream(file) << kb;
  ASSERT_NO_FATAL_FAILURE(
    loadKnowledgeBase(std::filesystem::relative(file, dataPath("")).string()));
  startWorld("yes please");
  auto tree = treeFromFile(dataPath("dec_Tour.xml"), tourBlackboard());
  StatusRecorder recorder(tree);
  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS) << eventLog();

  const LocationInfo stop = KnowledgeManager::instance().getLocationInfo(second);
  ASSERT_FALSE(stop.pointAtExhibit);
  const auto & target = stop.gestureTarget;
  EXPECT_TRUE(events(describePoint(target.x, target.y, target.z)).empty()) << eventLog();
  if (const double turn = turnToPoint(stop); turn != 0.0) {
    EXPECT_TRUE(events(describeSpin(turn)).empty()) << eventLog();
  }
  EXPECT_EQ(events("say " + stop.gestureMessage).size(), 1u) << eventLog();
  EXPECT_TRUE(recorder.reached("CompletedTour", NodeStatus::SUCCESS)) << eventLog();
}

// Each norm can be switched off (norm_*), for a study's comparison: then
// Pepper waves, does not nod and greets at once.
TEST_F(ScenarioTest, TourWithoutTheCulturalNorms) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes please", /*turns=*/ 1);
  auto blackboard = tourBlackboard();
  for (const char * norm : {"norm_greeting_bow", "norm_gratitude_bow", "norm_respect_bow",
      "norm_nod", "norm_visitor_greets_first",
      "norm_right_hand_pointing", "norm_social_phrases", "norm_formal_title",
      "norm_answer_pause"})
  {
    blackboard->set<bool>(norm, false);
  }
  auto tree = treeFromFile(dataPath("lab_tour.xml"), blackboard);
  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS) << eventLog();

  const Events gestures = events("gesture");
  ASSERT_GE(gestures.size(), 2u);
  EXPECT_EQ(gestures.front(), "gesture wave") << eventLog();
  EXPECT_EQ(gestures.back(), "gesture wave") << eventLog();
  EXPECT_TRUE(events("gesture welcome").empty()) << eventLog();
  EXPECT_TRUE(events("gesture bow").empty()) << eventLog();
  EXPECT_TRUE(events("gesture nod").empty()) << eventLog();
  EXPECT_TRUE(events(say("kinyarwanda_greeting_speech")).empty()) << eventLog();
  const Events all = events();
  const auto wave = std::find(all.begin(), all.end(), "gesture wave");
  EXPECT_EQ(count(Events(all.begin(), wave), "mic on"), 0u) << eventLog();
}

// Two drives in a row that fail end the tour with the "cannot continue"
// apology, not with "tour completed".
TEST_F(ScenarioTest, TwoFailedDrivesInARowEndTheTour) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes please", /*turns=*/ 1);
  ASSERT_GE(KnowledgeManager::instance().getTourSpecification().locationIds.size(), 4u);
  makeUnreachable(driveTo(1));
  makeUnreachable(driveTo(2));
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  StatusRecorder recorder(tree);

  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves() << eventLog();
  const Events speech = events("say");
  EXPECT_EQ(count(speech, say("exhibit_unreachable_speech")), 1u) << eventLog();
  EXPECT_EQ(count(speech, say("tour_failed_speech")), 1u) << eventLog();
  EXPECT_TRUE(events(driveTo(3)).empty()) << eventLog();
  EXPECT_TRUE(recorder.reached("FailedGoodbye", NodeStatus::SUCCESS));
  EXPECT_FALSE(recorder.reached("CompletedTour", NodeStatus::SUCCESS));
  const auto record = lastTourRecord();
  ASSERT_EQ(record.size(), 7u);
  EXPECT_EQ(record[kOutcome], "failed");
  EXPECT_EQ(record[kFailed], "2");
}

// A tour over its tour_time_limit starts no new stop and ends with its own
// goodbye.
TEST_F(ScenarioTest, TourThatRunsOutOfTimeEnds) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes please", /*turns=*/ 1);
  auto blackboard = tourBlackboard();
  blackboard->set<double>("tour_time_limit", 0.001);
  auto tree = treeFromFile(dataPath("lab_tour.xml"), blackboard);
  StatusRecorder recorder(tree);

  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves() << eventLog();
  EXPECT_EQ(
    events("say"),
    greeted({tourQuestion(), say("time_up_speech"), farewell()}));
  EXPECT_TRUE(recorder.reached("TimeUpGoodbye", NodeStatus::SUCCESS));
  EXPECT_EQ(lastTourRecord().at(kOutcome), "time_up");
}

//=============================================================================
// Other scenarios
//=============================================================================

TEST_F(ScenarioTest, AsrPipelineSpeaksTheConversationManagersAnswer) {
  startWorld("what is this robot", 2);
  auto tree = treeFromFile(dataPath("asr_cm_tts_pipeline.xml"));

  runUntil(tree, [this]() {return events("recognize").size() >= 3;});
  EXPECT_EQ(
    firstEvents(7),
    (Events{"recognize", "ask what is this robot", "say Answer to: what is this robot",
      "recognize", "ask what is this robot", "say Answer to: what is this robot",
      "recognize"})) << eventLog();
}

TEST_F(ScenarioTest, AsrPipelinePromptsWhenNothingWasHeard) {
  startWorld("", 1);  // speech recognition returns an empty transcription
  auto tree = treeFromFile(dataPath("asr_cm_tts_pipeline.xml"));

  runUntil(tree, [this]() {return events("recognize").size() >= 2;});
  EXPECT_EQ(firstEvents(3), (Events{"recognize", "say Any questions?", "recognize"}))
    << eventLog();
}

// After "Any questions?" a yes or a no is routed on, not spoken: the
// response is then the bare "yes"/"no" meant for the tree.
TEST_F(ScenarioTest, AsrPipelineAsksForTheQuestionAfterAYes) {
  startWorld("yes", 1);
  auto tree = treeFromFile(dataPath("asr_cm_tts_pipeline.xml"));

  runUntil(tree, [this]() {return events("recognize").size() >= 2;});
  EXPECT_EQ(
    firstEvents(4),
    (Events{"recognize", "ask yes", "say Sure, what would you like to know?", "recognize"}))
    << eventLog();
}

TEST_F(ScenarioTest, AsrPipelineDoesNotSayNoAfterANo) {
  startWorld("no thanks", 1);
  auto tree = treeFromFile(dataPath("asr_cm_tts_pipeline.xml"));

  runUntil(tree, [this]() {return events("recognize").size() >= 2;});
  EXPECT_EQ(
    firstEvents(4),
    (Events{"recognize", "ask no thanks", "say Okay. If you think of a question, just ask.",
      "recognize"})) << eventLog();
}

TEST_F(ScenarioTest, AsrPipelineSaysGoodbyeOnStop) {
  startWorld("stop talking", 1);
  auto tree = treeFromFile(dataPath("asr_cm_tts_pipeline.xml"));

  runUntil(tree, [this]() {return events("recognize").size() >= 2;});
  EXPECT_EQ(
    firstEvents(4),
    (Events{"recognize", "ask stop talking", "say Okay, goodbye!", "recognize"})) << eventLog();
}

// asr_cm_text_to_speech_pipeline.xml: the same pipeline, spoken by the
// text_to_speech node (the world logs a /text_to_speech goal as "say ...").
TEST_F(ScenarioTest, TextToSpeechPipelineSpeaksTheAnswerThroughTextToSpeech) {
  startWorld("what is this robot", 2);
  auto tree = treeFromFile(dataPath("asr_cm_text_to_speech_pipeline.xml"));

  runUntil(tree, [this]() {return events("recognize").size() >= 3;});
  EXPECT_EQ(
    firstEvents(7),
    (Events{"recognize", "ask what is this robot", "say Answer to: what is this robot",
      "recognize", "ask what is this robot", "say Answer to: what is this robot",
      "recognize"})) << eventLog();
}

TEST_F(ScenarioTest, TextToSpeechPipelinePromptsWhenNothingWasHeard) {
  startWorld("", 1);
  auto tree = treeFromFile(dataPath("asr_cm_text_to_speech_pipeline.xml"));

  runUntil(tree, [this]() {return events("recognize").size() >= 2;});
  EXPECT_EQ(firstEvents(3), (Events{"recognize", "say Any questions?", "recognize"}))
    << eventLog();
}

TEST_F(ScenarioTest, TextToSpeechPipelineRoutesYes) {
  startWorld("yes", 1);
  auto tree = treeFromFile(dataPath("asr_cm_text_to_speech_pipeline.xml"));

  runUntil(tree, [this]() {return events("recognize").size() >= 2;});
  EXPECT_EQ(
    firstEvents(4),
    (Events{"recognize", "ask yes", "say Sure, what would you like to know?",
      "recognize"})) << eventLog();
}

TEST_F(ScenarioTest, TextToSpeechPipelineRoutesNo) {
  startWorld("no thanks", 1);
  auto tree = treeFromFile(dataPath("asr_cm_text_to_speech_pipeline.xml"));

  runUntil(tree, [this]() {return events("recognize").size() >= 2;});
  EXPECT_EQ(
    firstEvents(4),
    (Events{"recognize", "ask no thanks", "say Okay. If you think of a question, just ask.",
      "recognize"})) << eventLog();
}

TEST_F(ScenarioTest, TextToSpeechPipelineRoutesStop) {
  startWorld("stop talking", 1);
  auto tree = treeFromFile(dataPath("asr_cm_text_to_speech_pipeline.xml"));

  runUntil(tree, [this]() {return events("recognize").size() >= 2;});
  EXPECT_EQ(
    firstEvents(4),
    (Events{"recognize", "ask stop talking", "say Okay, goodbye!", "recognize"})) << eventLog();
}

TEST_F(ScenarioTest, ListenPipelineMutesTheMicWhileTheRobotSpeaks) {
  startWorld("tell me about the lab", 2);
  auto tree = treeFromFile(dataPath("listen_cm_tts_pipeline.xml"));

  runUntil(tree, [this]() {return events("mic on").size() >= 2;});
  const Events turn{"mic off", "ask tell me about the lab",
    "say Answer to: tell me about the lab", "mic on"};
  Events two_turns = turn;
  two_turns.insert(two_turns.end(), turn.begin(), turn.end());
  EXPECT_EQ(events(), two_turns);
}

TEST_F(ScenarioTest, DeicticTestDrivesToAndPointsAtEveryExhibit) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes");
  auto tree = treeFromFile(dataPath("dec_DeicticTest.xml"));
  StatusRecorder recorder(tree);

  ASSERT_EQ(tickUntilDone(tree, milliseconds(60000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves()
    << "What the robot did:\n" << eventLog();

  Events expected;
  auto & knowledge = KnowledgeManager::instance();
  for (const auto & id : knowledge.getTourSpecification().locationIds) {
    const LocationInfo info = knowledge.getLocationInfo(id);
    expected.push_back(
      describeNavigation(info.robotPose.x, info.robotPose.y, info.robotPose.theta));
    // Here the start and end stops are pointed from too, at their (0, 0, 0).
    const auto & pose = info.robotPose;
    const double turn = turnNeeded(
      pose.theta * M_PI / 180.0,
      std::atan2(info.gestureTarget.y - pose.y, info.gestureTarget.x - pose.x),
      70.0 * M_PI / 180.0);
    if (turn != 0.0) {
      expected.push_back(describeSpin(turn));
    }
    expected.push_back(
      describePoint(info.gestureTarget.x, info.gestureTarget.y, info.gestureTarget.z));
  }
  EXPECT_EQ(events(), expected);
}

TEST_F(ScenarioTest, GestureNavTestRunsItsFixedSequence) {
  startWorld("yes");
  auto tree = treeFromFile(dataPath("dec_GestureNavTest.xml"));
  StatusRecorder recorder(tree);

  ASSERT_EQ(tickUntilDone(tree, milliseconds(30000)), NodeStatus::SUCCESS)
    << "Leaf nodes that failed:\n" << recorder.failedLeaves();
  EXPECT_EQ(
    events(),
    (Events{"gesture welcome", "say I will now navigate to the exhibit.",
      describeNavigation(4.0, 6.8, 90.0),   // dec_GestureNavTest.xml's own goal
      describePoint(5.0, 6.8, 1.2), "say This is the exhibit.",
      describeNavigation(0.0, 0.0, 0.0), "gesture wave"}));
}

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}

// At every stop Pepper looks for its visitors around the stop's heading and
// turns to them (SeekVisitors): where it points, once it has turned back from
// the exhibit, before the closing message; elsewhere as soon as it arrives,
// before it says anything there.
TEST_F(ScenarioTest, LooksForTheVisitorsAtEveryStop) {
  ASSERT_NO_FATAL_FAILURE(loadKnowledgeBase(labGreetingAtStandby()));
  startWorld("yes please", /*turns=*/ 1);
  auto tree = treeFromFile(dataPath("lab_tour.xml"), tourBlackboard());
  ASSERT_EQ(tickUntilDone(tree, milliseconds(120000)), NodeStatus::SUCCESS) << eventLog();

  auto & knowledge = KnowledgeManager::instance();
  const auto & stops = knowledge.getTourSpecification().locationIds;
  EXPECT_EQ(events("seek visitors").size(), stops.size()) << eventLog();

  const Events all = events();
  for (const auto & id : stops) {
    const LocationInfo info = knowledge.getLocationInfo(id);
    const auto & target = info.gestureTarget;
    const bool points = info.pointAtExhibit &&
      (target.x != 0.0 || target.y != 0.0 || target.z != 0.0);
    const auto said = std::find(all.begin(), all.end(), "say " + info.gestureMessage);
    ASSERT_NE(said, all.end()) << info.gestureMessage << eventLog();
    if (points) {
      // pointing, turning back, then seeking, before the closing message.
      // Pointing and the description start together: either may come first.
      const auto arrived = std::find(
        all.begin(), said, describeNavigation(
          info.robotPose.x, info.robotPose.y, info.robotPose.theta));
      const auto pointed = std::find(
        arrived, all.end(), describePoint(target.x, target.y, target.z));
      ASSERT_NE(pointed, all.end()) << "stop " << id << eventLog();
      const auto sought = std::find(pointed, all.end(), "seek visitors");
      const auto closing = std::find(said, all.end(), "say " + info.closingMessage);
      EXPECT_LT(pointed, sought) << "stop " << id << eventLog();
      EXPECT_LT(sought, closing) << "stop " << id << eventLog();
    } else {
      // the seek comes right before the stop's first words
      const auto before = std::make_reverse_iterator(said);
      const auto sought = std::find(before, all.rend(), "seek visitors");
      const auto other = std::find_if(
        before, all.rend(), [](const std::string & e) {
          return e.rfind("say ", 0) == 0;
        });
      EXPECT_LT(sought, other) << "stop " << id << eventLog();
    }
  }
}
