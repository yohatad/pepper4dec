/* test_bt_nodes.cpp
 *
 * Tests each custom BehaviorTree node class on its own, ticked in a small
 * tree against stub servers (see bt_test_harness.hpp):
 *
 *   - ROS action wrappers (BT::RosActionNode): the goal each builds from its
 *     ports, the outputs it writes from feedback and results, how it maps
 *     success, failure, abort, rejection and a missing server to a node
 *     status, and that halting it cancels its goal;
 *   - ROS service wrappers (BT::RosServiceNode): the request built from the
 *     ports and the response mapped to a status;
 *   - topic-driven stateful nodes: what they wait for on /face_detection/data
 *     and /speech_event/text, their timeouts, and that speech heard before
 *     they start is ignored;
 *   - tour-loop and blackboard nodes: walking the exhibit queue of the
 *     knowledge base in test/fixtures.
 *
 * KnowledgeManager is a process-wide singleton; the tests that need it load
 * the same fixture, so their order does not matter.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Date: October 11, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 */

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "bt_test_harness.hpp"

namespace
{

using bt_test::BtRosTest;
using bt_test::Outcome;
using bt_test::Reply;
using BT::NodeStatus;
using std::chrono::milliseconds;

using AnimateBehavior = dec_interfaces::action::AnimateBehavior;
using ConversationManager = dec_interfaces::action::ConversationManager;
using Gesture = dec_interfaces::action::Gesture;
using NavigateToPose = nav2_msgs::action::NavigateToPose;
using Spin = nav2_msgs::action::Spin;
using SpeechRecognition = dec_interfaces::action::SpeechRecognition;
using SpeechWithFeedback = naoqi_bridge_msgs::action::SpeechWithFeedback;
using TTS = dec_interfaces::action::TTS;
using SetBool = std_srvs::srv::SetBool;
using Trigger = std_srvs::srv::Trigger;
using FaceDetection = dec_interfaces::msg::FaceDetection;
using PersonDetection = dec_interfaces::msg::PersonDetection;
using DiagnosticArray = diagnostic_msgs::msg::DiagnosticArray;
using StringMsg = std_msgs::msg::String;

const char kFixtureDir[] = TEST_FIXTURE_DIR;

/// Reply for the dec_interfaces actions whose result has success + message.
template<typename ActionT>
Reply<ActionT> withMessage(bool success, const std::string & message)
{
  Reply<ActionT> reply;
  reply.result.success = success;
  reply.result.message = message;
  return reply;
}

void loadFixtureKnowledgeBase()
{
  ASSERT_TRUE(
    ConfigManager::instance().loadFromFile(std::string(kFixtureDir) + "/config_good.yaml"));
  ASSERT_TRUE(KnowledgeManager::instance().loadFromPackage(kFixtureDir));
}


//=============================================================================
// Visitor adaptation: GetVisitorProfile, and TTS's {title} and volume
//=============================================================================

using AgeGender = dec_interfaces::msg::AgeGender;

AgeGender estimate(
  const std::string & id, float age, const std::string & gender, float confidence,
  uint32_t count)
{
  AgeGender msg;
  msg.person_label_id = id;
  msg.age = age;
  msg.gender = gender;
  msg.gender_confidence = confidence;
  msg.estimation_count = count;
  return msg;
}

VisitorAdaptation titlesOn()
{
  VisitorAdaptation rules;
  rules.genderedAddress = true;
  return rules;
}

TEST(VisitorProfile, NoEstimateIsNeutral) {
  const auto profile = behavior_controller::visitorProfile(
    std::nullopt, titlesOn(), "sir", "madam");
  EXPECT_EQ(profile.ageGroup, "");
  EXPECT_EQ(profile.title, "");
  EXPECT_DOUBLE_EQ(profile.volumeScale, 1.0);
}

// The bands the user chose: child under 13, older from 60.
TEST(VisitorProfile, AgeGroupsAtTheirBounds) {
  const VisitorAdaptation rules;
  auto group = [&rules](float age) {
      return behavior_controller::visitorProfile(
        estimate("1", age, "male", 0.5f, 1), rules, "sir", "madam").ageGroup;
    };
  EXPECT_EQ(group(12.9f), "child");
  EXPECT_EQ(group(13.0f), "adult");
  EXPECT_EQ(group(59.9f), "adult");
  EXPECT_EQ(group(60.0f), "older");
}

// Off by default (1.0); an older_volume_scale below 1 applies to older
// visitors only.
TEST(VisitorProfile, OlderVisitorIsSpokenToMoreQuietly) {
  EXPECT_DOUBLE_EQ(
    behavior_controller::visitorProfile(
      estimate("1", 70.0f, "female", 0.6f, 1), VisitorAdaptation{}, "sir", "madam").volumeScale,
    1.0);
  VisitorAdaptation rules;
  rules.olderVolumeScale = 0.8;
  EXPECT_DOUBLE_EQ(
    behavior_controller::visitorProfile(
      estimate("1", 70.0f, "female", 0.6f, 1), rules, "sir", "madam").volumeScale,
    rules.olderVolumeScale);
  EXPECT_DOUBLE_EQ(
    behavior_controller::visitorProfile(
      estimate("1", 30.0f, "female", 0.6f, 1), rules, "sir", "madam").volumeScale, 1.0);
}

TEST(VisitorProfile, TitleOnlyWhenOnSureAndRepeated) {
  auto title = [](const VisitorAdaptation & rules, const AgeGender & e) {
      return behavior_controller::visitorProfile(e, rules, "sir", "madam").title;
    };
  EXPECT_EQ(title(titlesOn(), estimate("1", 30.0f, "male", 0.995f, 3)), "sir");
  EXPECT_EQ(title(titlesOn(), estimate("1", 70.0f, "female", 0.99f, 5)), "madam");
  // Off by default.
  EXPECT_EQ(title(VisitorAdaptation{}, estimate("1", 30.0f, "male", 0.995f, 3)), "");
  // Not sure enough, or not estimated often enough.
  EXPECT_EQ(title(titlesOn(), estimate("1", 30.0f, "male", 0.98f, 5)), "");
  EXPECT_EQ(title(titlesOn(), estimate("1", 30.0f, "male", 0.997f, 2)), "");
  // Never for a child.
  EXPECT_EQ(title(titlesOn(), estimate("1", 9.0f, "male", 0.997f, 5)), "");
}

TEST(FillTitle, InsertsOrLeavesOutTheTitle) {
  using behavior_controller::fillTitle;
  EXPECT_EQ(fillTitle("Hello {title}!", "madam"), "Hello madam!");
  EXPECT_EQ(fillTitle("Hello {title}!", ""), "Hello!");
  EXPECT_EQ(fillTitle("Hello {title}, and welcome!", ""), "Hello, and welcome!");
  EXPECT_EQ(fillTitle("Thank you, {title}.", ""), "Thank you.");
  EXPECT_EQ(fillTitle("Goodbye {title}", ""), "Goodbye");
  EXPECT_EQ(fillTitle("{title} {title}", "sir"), "sir sir");
  EXPECT_EQ(fillTitle("No placeholder here", "sir"), "No placeholder here");
}

TEST(PhraseForAgeGroup, UsesTheVariantWhenThereIsOne) {
  const std::unordered_map<std::string, std::string> phrases{
    {"welcome_speech", "Hello!"}, {"welcome_speech_child", "Hi there!"},
    {"follow_me_speech", "Please follow me"}};
  using behavior_controller::phraseForAgeGroup;
  EXPECT_EQ(phraseForAgeGroup(phrases, "welcome_speech", "child"), "Hi there!");
  EXPECT_EQ(phraseForAgeGroup(phrases, "welcome_speech", "older"), "Hello!");
  EXPECT_EQ(phraseForAgeGroup(phrases, "welcome_speech", ""), "Hello!");
  EXPECT_EQ(phraseForAgeGroup(phrases, "follow_me_speech", "child"), "Please follow me");
}

/// Points ConfigManager at a configuration with gendered_address @p on.
void setGenderedAddress(bool on, double older_volume_scale = 1.0)
{
  const std::string config = ::testing::TempDir() + "behavior_controller_titles.yaml";
  std::ofstream(config) << "gendered_address: " << (on ? "true" : "false") << "\n"
                        << "older_volume_scale: " << older_volume_scale << "\n"
                        << "tour_log_directory: \"\"\n";
  ASSERT_TRUE(ConfigManager::instance().loadFromFile(config));
}

// Nothing publishes estimates (age_gender:=false): no waiting, neutral
// speech at the configured volume.
TEST_F(BtRosTest, WithoutEstimatesPepperSpeaksNeutrally) {
  auto tts = serveAction<TTS>(
    "/text_to_speech", [](const TTS::Goal &) {return withMessage<TTS>(true, "spoken");});
  auto tree = treeFromText(
    R"(<Sequence>
         <GetVisitorProfile timeout="5.0"/>
         <TTS text="Hello {title}!"/>
       </Sequence>)");
  const auto start = std::chrono::steady_clock::now();
  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(4));
  ASSERT_EQ(tts->goals().size(), 1u);
  EXPECT_EQ(tts->goals()[0].text, "Hello!");
  EXPECT_FLOAT_EQ(tts->goals()[0].volume_scale, 1.0f);
  EXPECT_EQ(tts->goals()[0].age_group, "");
  EXPECT_EQ(tts->goals()[0].language, "");
  EXPECT_EQ(tree.rootBlackboard()->get<std::string>("visitor_age_group"), "");
}

// A Kinyarwanda line is marked as such, for text_to_speech (Kokoro skips it).
TEST_F(BtRosTest, KinyarwandaLineCarriesItsLanguage) {
  auto tts = serveAction<TTS>(
    "/text_to_speech", [](const TTS::Goal &) {return withMessage<TTS>(true, "spoken");});
  auto tree = treeFromText(R"(<TTS text="Muraho!" language="rw"/>)");
  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  ASSERT_EQ(tts->goals().size(), 1u);
  EXPECT_EQ(tts->goals()[0].text, "Muraho!");
  EXPECT_EQ(tts->goals()[0].language, "rw");
}

// The visitor is the face holding Pepper's gaze; an older woman, estimated
// surely three times, with titles on and older_volume_scale 0.8: "madam",
// and quieter.
TEST_F(BtRosTest, EstimatedVisitorGetsTitleAndVolume) {
  setGenderedAddress(true, 0.8);
  auto tts = serveAction<TTS>(
    "/text_to_speech", [](const TTS::Goal &) {return withMessage<TTS>(true, "spoken");});
  // face_1 holds the gaze; face_0, first in the list, does not. face_0 is 5 m
  // away: a passer-by, not part of a group (which would get the group's title).
  publishEvery<FaceDetection>(
    "/face_detection/data", milliseconds(50), []() {
      auto faces = bt_test::faces({false, true});
      faces.centroids[0].z = 5.0;
      return faces;
    });
  publishEvery<AgeGender>(
    "/face_detection/age_gender_results", milliseconds(50), [n = 0]() mutable {
      ++n;
      return n % 2 ? estimate("face_0", 30.0f, "male", 0.997f, 5) :
      estimate("face_1", 71.0f, "female", 0.995f, 3);
    });
  auto tree = treeFromText(
    R"(<Sequence>
         <GetVisitorProfile timeout="5.0"/>
         <TTS text="Hello {title}!"/>
       </Sequence>)");
  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  setGenderedAddress(false);
  ASSERT_EQ(tts->goals().size(), 1u);
  EXPECT_EQ(tts->goals()[0].text, "Hello madam!");
  EXPECT_FLOAT_EQ(tts->goals()[0].volume_scale, 0.8f);
  EXPECT_EQ(tts->goals()[0].age_group, "older");   // the voice for an older visitor
  EXPECT_EQ(tree.rootBlackboard()->get<std::string>("visitor_age_group"), "older");
}

// Titles off (the default): the same visitor is addressed neutrally.
TEST_F(BtRosTest, TitlesOffKeepsTheAddressNeutral) {
  auto tts = serveAction<TTS>(
    "/text_to_speech", [](const TTS::Goal &) {return withMessage<TTS>(true, "spoken");});
  publishEvery<FaceDetection>(
    "/face_detection/data", milliseconds(50), []() {return bt_test::faces({true});});
  publishEvery<AgeGender>(
    "/face_detection/age_gender_results", milliseconds(50), []() {
      return estimate("face_0", 35.0f, "male", 0.997f, 5);
    });
  auto tree = treeFromText(
    R"(<Sequence>
         <GetVisitorProfile timeout="5.0"/>
         <TTS text="Goodbye {title}"/>
       </Sequence>)");
  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  ASSERT_EQ(tts->goals().size(), 1u);
  EXPECT_EQ(tts->goals()[0].text, "Goodbye");
  EXPECT_FLOAT_EQ(tts->goals()[0].volume_scale, 1.0f);
  EXPECT_EQ(tts->goals()[0].age_group, "adult");
  EXPECT_EQ(tree.rootBlackboard()->get<std::string>("visitor_age_group"), "adult");
}

// An estimator that never reaches the visitor: GetVisitorProfile gives up at
// its timeout and the tour goes on, neutrally.
TEST_F(BtRosTest, GetVisitorProfileGivesUpAtItsTimeout) {
  publishEvery<FaceDetection>(
    "/face_detection/data", milliseconds(50), []() {return bt_test::faces({true});});
  publishEvery<AgeGender>(
    "/face_detection/age_gender_results", milliseconds(50), []() {
      return estimate("someone_else", 35.0f, "male", 0.997f, 5);
    });
  auto tree = treeFromText(R"(<GetVisitorProfile timeout="0.5"/>)");
  const auto start = std::chrono::steady_clock::now();
  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  EXPECT_GE(std::chrono::steady_clock::now() - start, milliseconds(450));
  EXPECT_EQ(tree.rootBlackboard()->get<std::string>("visitor_title"), "");
  EXPECT_EQ(tree.rootBlackboard()->get<std::string>("visitor_age_group"), "");
}

}  // namespace

// The tests sit outside the anonymous namespace: cppcheck 2.7 (Humble's, run
// in CI) reports a syntax error on a TEST_F that follows a definition inside one.

//=============================================================================
// ROS action wrappers
//=============================================================================

TEST_F(BtRosTest, AnimateBehaviorSendsPortsAndWritesFeedback) {
  auto server = serveAction<AnimateBehavior>(
    "/animate_behavior", [](const AnimateBehavior::Goal &) {
      auto reply = withMessage<AnimateBehavior>(true, "animation done");
      AnimateBehavior::Feedback feedback;
      feedback.current_limb = "left_arm";
      feedback.gestures_completed = 3;
      feedback.is_running = true;
      reply.feedback = feedback;
      reply.delay = milliseconds(300);  // feedback lands well before the result
      return reply;
    });
  auto tree = treeFromText(
    R"(<AnimateBehavior behavior_type="hands" selected_range="0.8" duration_seconds="5"
         message="{message}" current_limb="{limb}" gestures_completed="{count}"/>)");

  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  const auto goals = server->goals();
  ASSERT_EQ(goals.size(), 1u);
  EXPECT_EQ(goals[0].behavior_type, "hands");
  EXPECT_FLOAT_EQ(goals[0].selected_range, 0.8f);
  EXPECT_EQ(goals[0].duration_seconds, 5);
  auto bb = tree.rootBlackboard();
  EXPECT_EQ(bb->get<std::string>("message"), "animation done");
  EXPECT_EQ(bb->get<std::string>("limb"), "left_arm");
  EXPECT_EQ(bb->get<int>("count"), 3);
}

TEST_F(BtRosTest, AnimateBehaviorFailsWhenServerReportsFailure) {
  serveAction<AnimateBehavior>(
    "/animate_behavior", [](const AnimateBehavior::Goal &) {
      return withMessage<AnimateBehavior>(false, "motors stiff");
    });
  auto tree = treeFromText(R"(<AnimateBehavior message="{message}"/>)");

  EXPECT_EQ(tickUntilDone(tree), NodeStatus::FAILURE);
  EXPECT_EQ(tree.rootBlackboard()->get<std::string>("message"), "motors stiff");
}

// The tour runs AnimateBehavior (duration 0 = until canceled) beside another
// branch in a Parallel; when that branch finishes, the Parallel halts it.
TEST_F(BtRosTest, HaltingAnimateBehaviorCancelsItsGoal) {
  auto server = serveAction<AnimateBehavior>(
    "/animate_behavior", [](const AnimateBehavior::Goal &) {
      Reply<AnimateBehavior> reply;
      reply.outcome = Outcome::kRunUntilCanceled;
      return reply;
    });
  auto tree = treeFromText(
    R"(<Parallel success_count="1" failure_count="1">
         <AnimateBehavior duration_seconds="0"/>
         <Sleep msec="300"/>
       </Parallel>)");

  EXPECT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  EXPECT_EQ(server->goals().size(), 1u);
  EXPECT_TRUE(waitFor([&]() {return server->canceledCount() == 1;}));
}

// The tours' DetectVisitor runs AnimateBehavior beside IsVisitorDiscovered in
// a Parallel. With a visitor already in view, IsVisitorDiscovered succeeds on
// the first tick and the Parallel halts AnimateBehavior before the server has
// answered its goal. On the node's second run (the next tour, as the node
// re-ticks the tree after it succeeds), BT::RosActionNode still holds the
// goal handle of the first run, and cancelGoal() asks rclcpp_action for that
// finished goal's result, which throws UnknownGoalHandleError out of halt().
// Run as a death test: if halt() throws, only this test fails. Swallowing
// that error is not enough: the second goal must be canceled too, or the
// robot keeps animating.
TEST_F(BtRosTest, HaltingAnActionNodeBeforeItsSecondGoalIsAnsweredIsSafe) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
  {
    auto server = serveAction<AnimateBehavior>(
      "/animate_behavior", [](const AnimateBehavior::Goal &) {
        Reply<AnimateBehavior> reply;
        reply.outcome = Outcome::kRunUntilCanceled;
        return reply;
      });
    auto tree = treeFromText(
      R"(<Parallel success_count="1" failure_count="1">
           <AnimateBehavior duration_seconds="0"/>
           <AlwaysSuccess/>
         </Parallel>)");
    for (int run = 0; run < 2; ++run) {
      if (tickUntilDone(tree) != NodeStatus::SUCCESS) {
        std::_Exit(1);
      }
    }
    const bool both_canceled = waitFor([&]() {return server->canceledCount() == 2;});
    std::_Exit(server->goals().size() == 2u && both_canceled ? 0 : 1);
  }, ::testing::ExitedWithCode(0), "");
}

// On Pepper (2026-11-29) behavior_controller crashed (SIGSEGV) on the first
// tick of an AnimateBehavior goal. animate_behavior answered every cancel only
// after the node's server_timeout, so the cancelled goal's result arrived
// while the node was not being ticked and waited in its executor. The next
// goal's first tick processed it while goal_handle_ was still null (it is
// reset when a goal is sent, until the server answers), and BT.ROS2's result
// callback dereferenced the null handle. The late result must be ignored.
TEST_F(BtRosTest, ALateResultOfACanceledGoalDoesNotCrashTheNextGoal) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
  {
    auto server = serveAction<AnimateBehavior>(
      "/animate_behavior", [](const AnimateBehavior::Goal &) {
        Reply<AnimateBehavior> reply;
        reply.outcome = Outcome::kRunUntilCanceled;
        reply.cancel_delay = std::chrono::milliseconds(2500);   // server_timeout is 2 s
        return reply;
      });
    auto tree = treeFromText(
      R"(<Parallel success_count="1" failure_count="1">
           <AnimateBehavior duration_seconds="0"/>
           <Sleep msec="300"/>
         </Parallel>)");
    if (tickUntilDone(tree) != NodeStatus::SUCCESS) {   // halts the goal; its result is late
      std::_Exit(1);
    }
    // Not ticked meanwhile, as between two tour stops: the late result queues up.
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    // The crash needs that result processed before the server accepts the
    // next goal; a server slow to accept holds that window open every time.
    server->setAcceptDelay(std::chrono::milliseconds(500));
    if (tickUntilDone(tree) != NodeStatus::SUCCESS) {   // the second goal
      std::_Exit(1);
    }
    std::_Exit(server->goals().size() == 2u ? 0 : 1);
  }, ::testing::ExitedWithCode(0), "");
}

// A server that finishes a goal in the same instant it accepts it: its result
// can arrive before tick() has stored the goal handle, and must still count.
TEST_F(BtRosTest, AResultArrivingWithTheGoalAcceptanceIsNotLost) {
  auto server = serveAction<AnimateBehavior>(
    "/animate_behavior", [](const AnimateBehavior::Goal &) {
      auto reply = withMessage<AnimateBehavior>(true, "instant");
      reply.delay = std::chrono::milliseconds(0);
      return reply;
    });
  auto tree = treeFromText(R"(<AnimateBehavior duration_seconds="1" message="{message}"/>)");
  for (int run = 0; run < 20; ++run) {
    ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS) << "run " << run;
  }
}

TEST_F(BtRosTest, GestureSendsEveryPort) {
  auto server = serveAction<Gesture>(
    "/gesture_execution", [](const Gesture::Goal &) {
      return withMessage<Gesture>(true, "pointed");
    });
  auto tree = treeFromText(
    R"(<Gesture gesture_type="deictic" gesture_name="exhibit" gesture_duration="3000"
         bow_nod_angle="15" location_x="1.5" location_y="-2.0" location_z="0.75"
         message="{message}"/>)");

  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  const auto goals = server->goals();
  ASSERT_EQ(goals.size(), 1u);
  EXPECT_EQ(goals[0].gesture_type, "deictic");
  EXPECT_EQ(goals[0].gesture_name, "exhibit");
  EXPECT_EQ(goals[0].gesture_duration, 3000);
  EXPECT_EQ(goals[0].bow_nod_angle, 15);
  EXPECT_DOUBLE_EQ(goals[0].location_x, 1.5);
  EXPECT_DOUBLE_EQ(goals[0].location_y, -2.0);
  EXPECT_DOUBLE_EQ(goals[0].location_z, 0.75);
  EXPECT_EQ(tree.rootBlackboard()->get<std::string>("message"), "pointed");
}

TEST_F(BtRosTest, GestureFailsWhenServerReportsFailure) {
  serveAction<Gesture>(
    "/gesture_execution", [](const Gesture::Goal &) {
      return withMessage<Gesture>(false, "unknown gesture");
    });
  auto tree = treeFromText(R"(<Gesture gesture_type="wave"/>)");

  EXPECT_EQ(tickUntilDone(tree), NodeStatus::FAILURE);
}

TEST_F(BtRosTest, NavigateBuildsMapPoseFromGoalPorts) {
  auto server = serveAction<NavigateToPose>(
    "/navigate_to_pose", [](const NavigateToPose::Goal &) {
      return Reply<NavigateToPose>();
    });
  auto tree = treeFromText(R"(<Navigate goal_x="1.5" goal_y="-2.0" goal_theta="1.5708"/>)");

  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  const auto goals = server->goals();
  ASSERT_EQ(goals.size(), 1u);
  const auto & pose = goals[0].pose;
  EXPECT_EQ(pose.header.frame_id, "map");
  EXPECT_DOUBLE_EQ(pose.pose.position.x, 1.5);
  EXPECT_DOUBLE_EQ(pose.pose.position.y, -2.0);
  EXPECT_DOUBLE_EQ(pose.pose.position.z, 0.0);
  // goal_theta is a heading in radians: yaw-only quaternion.
  EXPECT_DOUBLE_EQ(pose.pose.orientation.x, 0.0);
  EXPECT_DOUBLE_EQ(pose.pose.orientation.y, 0.0);
  EXPECT_NEAR(pose.pose.orientation.z, std::sin(1.5708 / 2.0), 1e-12);
  EXPECT_NEAR(pose.pose.orientation.w, std::cos(1.5708 / 2.0), 1e-12);
  EXPECT_TRUE(goals[0].behavior_tree.empty());
}

TEST_F(BtRosTest, NavigateFailsWhenNav2Aborts) {
  serveAction<NavigateToPose>(
    "/navigate_to_pose", [](const NavigateToPose::Goal &) {
      Reply<NavigateToPose> reply;
      reply.outcome = Outcome::kAbort;
      return reply;
    });
  auto tree = treeFromText(R"(<Navigate goal_x="1.0" goal_y="1.0"/>)");

  EXPECT_EQ(tickUntilDone(tree), NodeStatus::FAILURE);
}

TEST_F(BtRosTest, NavigateWithoutGoalSendsNothing) {
  auto server = serveAction<NavigateToPose>(
    "/navigate_to_pose", [](const NavigateToPose::Goal &) {
      return Reply<NavigateToPose>();
    });
  auto tree = treeFromText(R"(<Navigate goal_y="1.0"/>)");

  EXPECT_EQ(tickUntilDone(tree), NodeStatus::FAILURE);
  EXPECT_TRUE(server->goals().empty());
}

TEST(TurnNeeded, TurnsTheShortWayAndOnlyAsFarAsNeeded) {
  constexpr double deg = M_PI / 180.0;
  const auto turn = [deg](double heading, double bearing, double within) {
      return turnNeeded(heading * deg, bearing * deg, within * deg) / deg;
    };
  EXPECT_NEAR(turn(0, 90, 0), 90, 1e-9);
  EXPECT_NEAR(turn(350, 10, 0), 20, 1e-9);     // across 0
  EXPECT_NEAR(turn(10, 350, 0), -20, 1e-9);
  EXPECT_NEAR(turn(293.7, 51.8, 70), 48.1, 1e-9);
  EXPECT_NEAR(turn(77.6, 263.1, 70), -104.5, 1e-9);
  EXPECT_EQ(turn(127.5, 138, 70), 0);          // already in reach
  EXPECT_EQ(turn(0, 2, 0), 0);                 // too little to bother
  EXPECT_EQ(turn(0, -71, 70), 0);
}

// For the right hand (D1.2 2-8): the target ends up 10 to 70 degrees right.
TEST(TurnNeeded, BringsTheTargetToTheRightForTheRightHand) {
  constexpr double deg = M_PI / 180.0;
  const auto turn = [deg](double heading, double bearing) {
      return turnNeeded(heading * deg, bearing * deg, 70 * deg, true) / deg;
    };
  EXPECT_EQ(turn(0, -40), 0);                  // already on the right
  EXPECT_NEAR(turn(0, 30), 45, 1e-9);          // on the left: turn left past it, to -15
  EXPECT_NEAR(turn(0, 0), 15, 1e-9);           // straight ahead
  EXPECT_NEAR(turn(0, -100), -35, 1e-9);       // too far right: to -65
  EXPECT_NEAR(turn(0, 170), -175, 1e-9);       // behind: the short way, clockwise
  EXPECT_EQ(turn(0, -12), 0);
}

/// TurnTo tests: /spin recorded, Pepper at (1, 2) facing 90 deg, the pose known to the tree.
class TurnToTest : public BtRosTest
{
protected:
  BT::Tree turnTree(const std::string & ports, Outcome outcome = Outcome::kSucceed)
  {
    server_ = serveAction<Spin>(
      "/spin", [outcome](const Spin::Goal &) {
        Reply<Spin> reply;
        reply.outcome = outcome;
        return reply;
      });
    setRobotPose(1.0, 2.0, M_PI / 2.0);
    auto tree = treeFromText("<TurnTo " + ports + "/>");
    std::this_thread::sleep_for(milliseconds(500));   // the pose arrives
    return tree;
  }

  std::shared_ptr<bt_test::StubActionServer<Spin>> server_;
};

TEST_F(TurnToTest, TurnsToAHeading) {
  auto tree = turnTree(R"(heading="3.14159265")");
  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  const auto goals = server_->goals();
  ASSERT_EQ(goals.size(), 1u);
  EXPECT_NEAR(goals[0].target_yaw, M_PI / 2.0, 1e-4);
  // Nav2 turns at 0.15 to 0.3 rad/s: at least 10 s for this one.
  EXPECT_GT(goals[0].time_allowance.sec, 15);
}

TEST_F(TurnToTest, TurnsUntilAPointIsWithinReach) {
  // Straight behind and a little to the right: turns right, to 70 deg from it.
  auto tree = turnTree(R"(target_x="1.5" target_y="0.0" within_deg="70")");
  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  const auto goals = server_->goals();
  ASSERT_EQ(goals.size(), 1u);
  const double off = std::atan2(-2.0, 0.5) - M_PI / 2.0;
  EXPECT_NEAR(goals[0].target_yaw, off + 70.0 * M_PI / 180.0, 1e-4);
}

TEST_F(TurnToTest, SucceedsWithoutTurningWhenThePointIsInReach) {
  auto tree = turnTree(R"(target_x="2.0" target_y="3.0" within_deg="70")");
  EXPECT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  EXPECT_TRUE(server_->goals().empty());
}

TEST_F(TurnToTest, FailsWhenNav2StopsTheTurn) {
  auto tree = turnTree(R"(heading="0.0")", Outcome::kAbort);
  EXPECT_EQ(tickUntilDone(tree), NodeStatus::FAILURE);
  EXPECT_EQ(server_->goals().size(), 1u);
}

TEST_F(TurnToTest, FailsWithoutADirection) {
  auto tree = turnTree(R"(target_x="2.0")");
  EXPECT_EQ(tickUntilDone(tree), NodeStatus::FAILURE);
  EXPECT_TRUE(server_->goals().empty());
}

TEST_F(BtRosTest, TurnToFailsWhenThePoseIsUnknown) {
  auto server = serveAction<Spin>("/spin", [](const Spin::Goal &) {return Reply<Spin>();});
  auto tree = treeFromText(R"(<TurnTo heading="1.0"/>)");
  EXPECT_EQ(tickUntilDone(tree), NodeStatus::FAILURE);
  EXPECT_TRUE(server->goals().empty());
}

TEST_F(BtRosTest, SpeechRecognitionWritesTranscription) {
  auto server = serveAction<SpeechRecognition>(
    "/speech_recognition", [](const SpeechRecognition::Goal &) {
      Reply<SpeechRecognition> reply;
      reply.result.transcription = "where is the robot lab";
      return reply;
    });
  auto tree = treeFromText(R"(<SpeechRecognition wait="3.5" transcription="{heard}"/>)");

  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  ASSERT_EQ(server->goals().size(), 1u);
  EXPECT_FLOAT_EQ(server->goals()[0].wait, 3.5f);
  EXPECT_EQ(tree.rootBlackboard()->get<std::string>("heard"), "where is the robot lab");
}

TEST_F(BtRosTest, SpeechRecognitionFailsWhenNothingWasHeard) {
  serveAction<SpeechRecognition>(
    "/speech_recognition", [](const SpeechRecognition::Goal &) {
      return Reply<SpeechRecognition>();  // empty transcription
    });
  auto tree = treeFromText(R"(<SpeechRecognition transcription="{heard}"/>)");

  EXPECT_EQ(tickUntilDone(tree), NodeStatus::FAILURE);
}

TEST_F(BtRosTest, ConversationManagerWritesResponseIntentAndConfidence) {
  auto server = serveAction<ConversationManager>(
    "/conversation_manager", [](const ConversationManager::Goal &) {
      Reply<ConversationManager> reply;
      reply.result.success = true;
      reply.result.response = "It is a humanoid robot.";
      reply.result.intent = "ASK_EXHIBIT_QUESTION";
      reply.result.confidence = 0.9f;
      return reply;
    });
  auto tree = treeFromText(
    R"(<ConversationManager prompt="what is this" response="{response}" intent="{intent}"
         confidence="{confidence}"/>)");

  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  ASSERT_EQ(server->goals().size(), 1u);
  EXPECT_EQ(server->goals()[0].prompt, "what is this");
  auto bb = tree.rootBlackboard();
  EXPECT_EQ(bb->get<std::string>("response"), "It is a humanoid robot.");
  EXPECT_EQ(bb->get<std::string>("intent"), "ASK_EXHIBIT_QUESTION");
  EXPECT_NEAR(bb->get<double>("confidence"), 0.9, 1e-6);
}

TEST_F(BtRosTest, ConversationManagerWithEmptyPromptSendsNothing) {
  auto server = serveAction<ConversationManager>(
    "/conversation_manager", [](const ConversationManager::Goal &) {
      return Reply<ConversationManager>();
    });
  auto tree = treeFromText(R"(<ConversationManager prompt=""/>)");

  EXPECT_EQ(tickUntilDone(tree), NodeStatus::FAILURE);
  EXPECT_TRUE(server->goals().empty());
}

TEST_F(BtRosTest, SpeechWithFeedbackSaysTextInContextualModeByDefault) {
  auto server = serveAction<SpeechWithFeedback>(
    "/naoqi_driver/speech_with_feedback", [](const SpeechWithFeedback::Goal &) {
      Reply<SpeechWithFeedback> reply;
      reply.result.success = true;
      return reply;
    });
  auto tree = treeFromText(
    R"(<Sequence>
         <SpeechWithFeedback say="Hello there"/>
         <SpeechWithFeedback say="Quietly now" body_language_mode="disabled"/>
       </Sequence>)");

  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  const auto goals = server->goals();
  ASSERT_EQ(goals.size(), 2u);
  EXPECT_EQ(goals[0].say, "Hello there");
  EXPECT_EQ(goals[0].body_language_mode, "contextual");
  EXPECT_EQ(goals[1].say, "Quietly now");
  EXPECT_EQ(goals[1].body_language_mode, "disabled");
}

// The environment knowledge base validator accepts an empty
// gesture_message_english, but the node refuses to say nothing.
TEST_F(BtRosTest, SpeechWithFeedbackRefusesEmptyText) {
  auto server = serveAction<SpeechWithFeedback>(
    "/naoqi_driver/speech_with_feedback", [](const SpeechWithFeedback::Goal &) {
      Reply<SpeechWithFeedback> reply;
      reply.result.success = true;
      return reply;
    });
  auto tree = treeFromText(R"(<SpeechWithFeedback say=""/>)");

  EXPECT_EQ(tickUntilDone(tree), NodeStatus::FAILURE);
  EXPECT_TRUE(server->goals().empty());
}

TEST_F(BtRosTest, SpeechWithFeedbackFailsWhenNaoqiReportsFailure) {
  serveAction<SpeechWithFeedback>(
    "/naoqi_driver/speech_with_feedback", [](const SpeechWithFeedback::Goal &) {
      return Reply<SpeechWithFeedback>();  // success = false
    });
  auto tree = treeFromText(R"(<SpeechWithFeedback say="Hello"/>)");

  EXPECT_EQ(tickUntilDone(tree), NodeStatus::FAILURE);
}

TEST_F(BtRosTest, TtsSendsTextAndMapsResult) {
  auto server = serveAction<TTS>(
    "/text_to_speech", [](const TTS::Goal & goal) {
      return withMessage<TTS>(goal.text != "fail", "spoken");
    });
  auto tree = treeFromText(
    R"(<Sequence>
         <TTS text="Welcome to the lab" message="{message}"/>
         <Inverter><TTS text="fail"/></Inverter>
       </Sequence>)");

  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  ASSERT_EQ(server->goals().size(), 2u);
  EXPECT_EQ(server->goals()[0].text, "Welcome to the lab");
  EXPECT_EQ(tree.rootBlackboard()->get<std::string>("message"), "spoken");
}

TEST(VisitorAnswer, ComesFromTheIntentNotTheReplyText) {
  using behavior_controller::classifyVisitorAnswer;
  EXPECT_EQ(classifyVisitorAnswer("AFFIRMATIVE", "yes"), "yes");
  EXPECT_EQ(classifyVisitorAnswer("NEGATIVE", "no"), "no");
  // The chat reply from Pepper's test tour: unclear, however it is worded.
  EXPECT_EQ(
    classifyVisitorAnswer("OFF_TOPIC", "Sure, \\pau=150\\ enjoy the next video."), "unclear");
  EXPECT_EQ(classifyVisitorAnswer("SOCIAL_SMALL_TALK", "yes"), "unclear");
  EXPECT_EQ(classifyVisitorAnswer("AFFIRMATIVE", "Sure, let's go!"), "yes");
  // Intent not parsed: a bare yes/no reply still counts, anything else is unclear.
  EXPECT_EQ(classifyVisitorAnswer("UNKNOWN", " Yes. "), "yes");
  EXPECT_EQ(classifyVisitorAnswer("", "no"), "no");
  EXPECT_EQ(classifyVisitorAnswer("UNKNOWN", "Yes, the cafe is open."), "unclear");
}

TEST(VisitorAnswer, PlainYesAndNoNeedNoLlm) {
  using behavior_controller::plainVisitorAnswer;
  for (const char * s : {"Yes.", "Yes please!", "Yeah, sure.", "Um, okay", "Of course", "Sure",
      "I'd love to.", "I\u2019d love a tour", "Why not?", "Yes, I would like a tour please."})
  {
    EXPECT_EQ(plainVisitorAnswer(s), "yes") << s;
  }
  for (const char * s : {"No.", "No thank you.", "No, thank you.", "Nope", "Not now.",
      "I don't want to.", "Maybe later.", "Uh, no", "Sorry, not today."})
  {
    EXPECT_EQ(plainVisitorAnswer(s), "no") << s;
  }
  // Doubtful, or overheard: ask again rather than drive off.
  for (const char * s : {"", "Thank you.", "I don't know.", "I'm not sure.", "Yes, no, wait.",
      "Of course not.", "What is this?", "I'm sure you know the way.", "No problem.", "Maybe",
      "Yesterday we went there", "Yes and then I told them we should go to the office"})
  {
    EXPECT_EQ(plainVisitorAnswer(s), "unclear") << s;
  }
}

TEST_F(BtRosTest, IsVisitorResponseYesWorksWhenTheLlmDoesNot) {
  // conversation_manager without API credit: an apology, intent UNKNOWN.
  serveAction<ConversationManager>(
    "/conversation_manager", [](const ConversationManager::Goal &) {
      Reply<ConversationManager> reply;
      reply.result.success = true;
      reply.result.intent = "UNKNOWN";
      reply.result.response = "I'm sorry, I couldn't generate a response. Please try again.";
      return reply;
    });
  const std::vector<std::vector<std::string>> cases{
    {"Yes please.", "yes"}, {"No thank you.", "no"}, {"What is this?", "unclear"}};
  for (const auto & c : cases) {
    SCOPED_TRACE(c[0]);
    auto tree = treeFromText(
      R"(<IsVisitorResponseYes visitor_response="{visitor_response}" answer="{answer}"/>)");
    tree.rootBlackboard()->set("visitor_response", c[0]);
    EXPECT_EQ(
      tickUntilDone(tree), c[1] == "yes" ? NodeStatus::SUCCESS : NodeStatus::FAILURE);
    EXPECT_EQ(tree.rootBlackboard()->get<std::string>("answer"), c[1]);
  }
}

TEST_F(BtRosTest, APlainYesBeatsAWrongClassification) {
  serveAction<ConversationManager>(
    "/conversation_manager", [](const ConversationManager::Goal &) {
      Reply<ConversationManager> reply;
      reply.result.success = true;
      reply.result.intent = "ASK_EXHIBIT_QUESTION";   // deepseek-chat, 2026-12-09
      return reply;
    });
  auto tree = treeFromText(R"(<IsVisitorResponseYes visitor_response="Yes please."/>)");
  EXPECT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
}

TEST_F(BtRosTest, IsVisitorResponseYesFollowsTheClassifiedAnswer) {
  auto server = serveAction<ConversationManager>(
    "/conversation_manager", [](const ConversationManager::Goal & goal) {
      Reply<ConversationManager> reply;
      reply.result.success = true;
      // As conversation_manager answers: an intent, and "yes"/"no" as the reply.
      const bool yes = goal.prompt.rfind("yes", 0) == 0;
      reply.result.intent = yes ? "AFFIRMATIVE" : "NEGATIVE";
      reply.result.response = yes ? "Yes" : "no";
      return reply;
    });

  for (const auto & [utterance, expected] : std::vector<std::pair<std::string, NodeStatus>>{
    {"yes please", NodeStatus::SUCCESS}, {"no thank you", NodeStatus::FAILURE}})
  {
    SCOPED_TRACE(utterance);
    auto tree = treeFromText(R"(<IsVisitorResponseYes visitor_response="{visitor_response}"/>)");
    tree.rootBlackboard()->set("visitor_response", utterance);
    EXPECT_EQ(tickUntilDone(tree), expected);
    EXPECT_EQ(server->goals().back().prompt, utterance);
    // The classified answer, lowercase, for the tours to tell "no" from unclear.
    std::string answer;
    ASSERT_TRUE(tree.rootBlackboard()->get("visitor_answer", answer));
    EXPECT_EQ(answer, expected == NodeStatus::SUCCESS ? "yes" : "no");
  }
}

// What happened on Pepper: an overheard sentence, classified OFF_TOPIC, came
// back with a chat reply. The answer must be "unclear", so the tour asks again.
TEST_F(BtRosTest, IsVisitorResponseYesTreatsAChatReplyAsUnclear) {
  serveAction<ConversationManager>(
    "/conversation_manager", [](const ConversationManager::Goal &) {
      Reply<ConversationManager> reply;
      reply.result.success = true;
      reply.result.intent = "OFF_TOPIC";
      reply.result.response = "Sure, \\pau=150\\ enjoy the next video.";
      return reply;
    });
  auto tree = treeFromText(R"(<IsVisitorResponseYes visitor_response="{visitor_response}"/>)");
  tree.rootBlackboard()->set("visitor_response", std::string("I'm going to go to the next video."));
  EXPECT_EQ(tickUntilDone(tree), NodeStatus::FAILURE);
  std::string answer;
  ASSERT_TRUE(tree.rootBlackboard()->get("visitor_answer", answer));
  EXPECT_EQ(answer, "unclear");
}

TEST_F(BtRosTest, ActionNodeFailsWhenItsServerIsMissing) {
  params_.wait_for_server_timeout = milliseconds(100);
  auto tree = treeFromText(R"(<Gesture gesture_type="wave"/>)");

  EXPECT_EQ(tickUntilDone(tree, milliseconds(3000)), NodeStatus::FAILURE);
}

TEST_F(BtRosTest, ActionNodeFailsWhenTheServerRejectsTheGoal) {
  auto server = serveAction<Gesture>(
    "/gesture_execution", [](const Gesture::Goal &) {
      return withMessage<Gesture>(true, "");
    });
  server->rejectGoals();
  auto tree = treeFromText(R"(<Gesture gesture_type="wave"/>)");

  EXPECT_EQ(tickUntilDone(tree), NodeStatus::FAILURE);
}

//=============================================================================
// ROS service wrappers
//=============================================================================

TEST_F(BtRosTest, StopAnimateBehaviorMapsTheResponse) {
  auto server = serveService<Trigger>(
    "/animate_behavior/stop", [](const Trigger::Request &, Trigger::Response & response) {
      response.success = true;
      response.message = "stopped";
    });
  auto tree = treeFromText(R"(<StopAnimateBehavior message="{message}"/>)");

  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  EXPECT_EQ(server->requests().size(), 1u);
  EXPECT_EQ(tree.rootBlackboard()->get<std::string>("message"), "stopped");

  server->setHandler(
    [](const Trigger::Request &, Trigger::Response & response) {
      response.success = false;
      response.message = "nothing running";
    });
  auto failing = treeFromText(R"(<StopAnimateBehavior/>)");
  EXPECT_EQ(tickUntilDone(failing), NodeStatus::FAILURE);
}

TEST_F(BtRosTest, SetOvertAttentionSendsTheEnabledFlag) {
  auto server = serveService<SetBool>("/overt_attention/set_enabled");
  auto tree = treeFromText(
    R"(<Sequence>
         <SetOvertAttention enabled="false"/>
         <SetOvertAttention enabled="true" message="{message}"/>
       </Sequence>)");

  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  const auto requests = server->requests();
  ASSERT_EQ(requests.size(), 2u);
  EXPECT_FALSE(requests[0].data);
  EXPECT_TRUE(requests[1].data);
  EXPECT_EQ(tree.rootBlackboard()->get<std::string>("message"), "ok");
}

TEST_F(BtRosTest, SetBodyTurnCallsItsOwnService) {
  auto attention = serveService<SetBool>("/overt_attention/set_enabled");
  auto server = serveService<SetBool>("/overt_attention/set_base_turn_enabled");
  auto tree = treeFromText(
    R"(<Sequence>
         <SetBodyTurn enabled="true"/>
         <SetBodyTurn enabled="false"/>
       </Sequence>)");

  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  const auto requests = server->requests();
  ASSERT_EQ(requests.size(), 2u);
  EXPECT_TRUE(requests[0].data);
  EXPECT_FALSE(requests[1].data);
  EXPECT_TRUE(attention->requests().empty());
}

TEST_F(BtRosTest, SetSpeechListeningSendsTheFlagAndMapsFailure) {
  auto server = serveService<SetBool>(
    "/speech_event/set_enabled",
    [](const SetBool::Request & request, SetBool::Response & response) {
      response.success = !request.data;  // muting works, unmuting fails
    });
  auto tree = treeFromText(
    R"(<Sequence>
         <SetSpeechListening enabled="false"/>
         <Inverter><SetSpeechListening enabled="true"/></Inverter>
       </Sequence>)");

  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  const auto requests = server->requests();
  ASSERT_EQ(requests.size(), 2u);
  EXPECT_FALSE(requests[0].data);
  EXPECT_TRUE(requests[1].data);
}

TEST_F(BtRosTest, ServiceNodeFailsWhenItsServiceIsMissing) {
  params_.wait_for_server_timeout = milliseconds(100);
  auto tree = treeFromText(R"(<SetOvertAttention enabled="true"/>)");

  EXPECT_EQ(tickUntilDone(tree, milliseconds(3000)), NodeStatus::FAILURE);
}

//=============================================================================
// Topic-driven stateful nodes
//=============================================================================

TEST_F(BtRosTest, CheckFaceDetectedWaitsForMutualGaze) {
  auto gaze = std::make_shared<std::atomic<bool>>(false);
  publishEvery<FaceDetection>(
    "/face_detection/data", milliseconds(50),
    [gaze]() {return bt_test::faces({false, gaze->load()});});
  auto tree = treeFromText(
    R"(<CheckFaceDetected require_mutual_gaze="true" face_count="{count}"
         mutual_gaze="{gaze}" face_id="{id}" face_depth="{depth}"/>)");

  EXPECT_EQ(tickFor(tree, milliseconds(400)), NodeStatus::RUNNING);
  *gaze = true;
  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  auto bb = tree.rootBlackboard();
  EXPECT_EQ(bb->get<int>("count"), 2);
  EXPECT_TRUE(bb->get<bool>("gaze"));
  EXPECT_EQ(bb->get<std::string>("id"), "face_0");
  EXPECT_DOUBLE_EQ(bb->get<double>("depth"), 1.5);
}

TEST_F(BtRosTest, CheckFaceDetectedWaitsWhileNoFaceIsVisible) {
  auto visible = std::make_shared<std::atomic<bool>>(false);
  publishEvery<FaceDetection>(
    "/face_detection/data", milliseconds(50),
    [visible]() {
      return visible->load() ? bt_test::faces({false}) : bt_test::faces({});
    });
  auto tree = treeFromText(R"(<CheckFaceDetected require_mutual_gaze="false"/>)");

  EXPECT_EQ(tickFor(tree, milliseconds(400)), NodeStatus::RUNNING);
  *visible = true;
  EXPECT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
}

TEST_F(BtRosTest, IsVisitorDiscoveredSucceedsWhenAFaceAppears) {
  publishEvery<FaceDetection>(
    "/face_detection/data", milliseconds(50), []() {return bt_test::faces({false});});
  auto tree = treeFromText(R"(<IsVisitorDiscovered timeout="5.0"/>)");

  EXPECT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
}

TEST_F(BtRosTest, IsVisitorDiscoveredTimesOutWithoutAFace) {
  publishEvery<FaceDetection>(
    "/face_detection/data", milliseconds(50), []() {return bt_test::faces({});});
  auto tree = treeFromText(R"(<IsVisitorDiscovered timeout="0.3"/>)");

  EXPECT_EQ(tickUntilDone(tree, milliseconds(3000)), NodeStatus::FAILURE);
}

TEST_F(BtRosTest, IsMutualGazeDiscoveredNeedsSustainedGaze) {
  publishEvery<FaceDetection>(
    "/face_detection/data", milliseconds(50), []() {return bt_test::faces({true});});
  auto tree = treeFromText(R"(<IsMutualGazeDiscovered timeout="5.0" min_duration="0.4"/>)");

  const auto start = std::chrono::steady_clock::now();
  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  EXPECT_GE(std::chrono::steady_clock::now() - start, milliseconds(400));
}

TEST_F(BtRosTest, IsMutualGazeDiscoveredTimesOutWithoutGaze) {
  publishEvery<FaceDetection>(
    "/face_detection/data", milliseconds(50), []() {return bt_test::faces({false});});
  auto tree = treeFromText(R"(<IsMutualGazeDiscovered timeout="0.3" min_duration="0.1"/>)");

  EXPECT_EQ(tickUntilDone(tree, milliseconds(3000)), NodeStatus::FAILURE);
}

// Pepper's camera has no depth: z = 0 and distance comes from the box width.
// 525 * 0.31 / 30 px = 5.4 m (passer-by); / 120 px = 1.4 m (visitor).
TEST_F(BtRosTest, IsMutualGazeDiscoveredIgnoresEyeContactFromFarAway) {
  publishEvery<FaceDetection>(
    "/face_detection/data", milliseconds(50), []() {
      auto msg = bt_test::faces({true});
      msg.centroids[0].z = 0.0;
      msg.width[0] = 30.0f;
      return msg;
    });
  auto tree = treeFromText(
    R"(<IsMutualGazeDiscovered timeout="0.6" min_duration="0.1" max_distance="2.0"/>)");

  EXPECT_EQ(tickUntilDone(tree, milliseconds(3000)), NodeStatus::FAILURE);
}

TEST_F(BtRosTest, IsMutualGazeDiscoveredAcceptsAVisitorWithinRange) {
  publishEvery<FaceDetection>(
    "/face_detection/data", milliseconds(50), []() {
      auto msg = bt_test::faces({true});
      msg.centroids[0].z = 0.0;
      msg.width[0] = 120.0f;
      return msg;
    });
  auto tree = treeFromText(
    R"(<IsMutualGazeDiscovered timeout="3.0" min_duration="0.1" max_distance="2.0"/>)");

  EXPECT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
}

TEST_F(BtRosTest, IsMutualGazeDiscoveredPrefersMeasuredDepthOverSize) {
  // A small box, but the depth camera says 1.2 m: in range.
  publishEvery<FaceDetection>(
    "/face_detection/data", milliseconds(50), []() {
      auto msg = bt_test::faces({true});
      msg.centroids[0].z = 1.2;
      msg.width[0] = 30.0f;
      return msg;
    });
  auto tree = treeFromText(
    R"(<IsMutualGazeDiscovered timeout="3.0" min_duration="0.1" max_distance="2.0"/>)");

  EXPECT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
}

TEST_F(BtRosTest, GetVisitorResponseIgnoresSpeechFromBeforeItStarted) {
  auto tree = treeFromText(
    R"(<GetVisitorResponse timeout="5.0" visitor_response="{visitor_response}"/>)");
  auto speech = connectedPublisher<StringMsg>("/speech_event/text");
  StringMsg msg;
  msg.data = "stale words";
  speech->publish(msg);
  std::this_thread::sleep_for(milliseconds(300));  // delivered before the node starts

  EXPECT_EQ(tickFor(tree, milliseconds(300)), NodeStatus::RUNNING);
  msg.data = "yes please";
  speech->publish(msg);
  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  EXPECT_EQ(tree.rootBlackboard()->get<std::string>("visitor_response"), "yes please");
}

TEST_F(BtRosTest, GetVisitorResponseTimesOutWithoutSpeech) {
  auto tree = treeFromText(R"(<GetVisitorResponse timeout="0.3"/>)");

  EXPECT_EQ(tickUntilDone(tree, milliseconds(3000)), NodeStatus::FAILURE);
}

TEST_F(BtRosTest, ListenForSpeechIgnoresSpeechFromBeforeItStarted) {
  auto tree = treeFromText(R"(<ListenForSpeech transcription="{heard}"/>)");
  auto speech = connectedPublisher<StringMsg>("/speech_event/text");
  StringMsg msg;
  msg.data = "stale words";
  speech->publish(msg);
  std::this_thread::sleep_for(milliseconds(300));

  EXPECT_EQ(tickFor(tree, milliseconds(300)), NodeStatus::RUNNING);
  msg.data = "tell me about the lab";
  speech->publish(msg);
  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  EXPECT_EQ(tree.rootBlackboard()->get<std::string>("heard"), "tell me about the lab");
}

// A tree is destroyed while the executor's threads deliver messages to its
// nodes: at the end of every test here, and in behavior_controller when
// on_configure replaces the tree. rclcpp does not wait for a subscription's
// running callback when the subscription goes, so a callback must not reach
// a node that is gone (CallbackGuard). Messages arrive every millisecond on
// every topic a node subscribes to while trees holding all those nodes are
// built and destroyed. Before CallbackGuard, AddressSanitizer reported a heap
// use after free here within seconds (IsVisitorDiscovered storing a face
// message into a node being destroyed), and the scenario tests failed now and
// then with "free(): corrupted unsorted chunks".
TEST_F(BtRosTest, NodesCanBeDestroyedWhileTheirMessagesArrive) {
  publishEvery<FaceDetection>(
    "/face_detection/data", milliseconds(1), []() {return bt_test::faces({true});});
  publishEvery<PersonDetection>(
    "/person_detection/data", milliseconds(1), []() {return PersonDetection{};});
  publishEvery<AgeGender>(
    "/face_detection/age_gender_results", milliseconds(1),
    []() {return estimate("face_0", 70.0f, "female", 0.99f, 3);});
  const auto words = []() {
      StringMsg msg;
      msg.data = "yes";
      return msg;
    };
  publishEvery<StringMsg>("/speech_event/text", milliseconds(1), words);
  publishEvery<StringMsg>("/naoqi_driver/tablet/answer", milliseconds(1), words);
  publishEvery<DiagnosticArray>(
    "/diagnostics", milliseconds(1), []() {return DiagnosticArray{};});

  int trees = 0;
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < until) {
    auto tree = treeFromText(
      R"(<Sequence>
           <CheckFaceDetected/>
           <IsVisitorDiscovered/>
           <IsMutualGazeDiscovered/>
           <GetVisitorProfile/>
           <GetVisitorResponse/>
           <ListenForSpeech/>
           <TabletAnswer/>
           <IsBatteryOk/>
         </Sequence>)");
    std::this_thread::sleep_for(milliseconds(20));   // its nodes receiving
    ++trees;
  }
  EXPECT_GT(trees, 50);
}

//=============================================================================
// Tour-loop and blackboard nodes (no ROS traffic; fixture knowledge base:
// tour [1, booth])
//=============================================================================

TEST_F(BtRosTest, TourLoopNodesWalkTheExhibitQueueInOrder) {
  ASSERT_NO_FATAL_FAILURE(loadFixtureKnowledgeBase());
  auto tree = treeFromText(
    R"(<Sequence>
         <RetrieveListOfExhibits exhibit_list="{exhibit_queue}"/>
         <IsListWithExhibit/>
         <SelectExhibit exhibit_speech="{first_speech}"
           exhibit_closing_speech="{first_closing}" exhibit_goal_x="{first_x}"
           exhibit_second_speech="{first_second}" exhibit_second_image="{first_second_image}"
           exhibit_bridge_speech="{first_bridge}" exhibit_point="{first_point}"
           exhibit_goal_y="{first_y}" exhibit_location_x="{first_target_x}"
           exhibit_location_y="{first_target_y}" exhibit_location_z="{first_target_z}"/>
         <PopExhibitFromList remaining_count="{after_first}"/>
         <IsListWithExhibit/>
         <SelectExhibit exhibit_closing_speech="{second_closing}"
           exhibit_second_speech="{second_second}" exhibit_second_image="{second_second_image}"
           exhibit_bridge_speech="{second_bridge}" exhibit_point="{second_point}"
           exhibit_goal_x="{second_x}" exhibit_goal_y="{second_y}"
           exhibit_location_x="{second_target_x}"/>
         <PopExhibitFromList remaining_count="{after_second}"/>
         <Inverter><IsListWithExhibit/></Inverter>
       </Sequence>)");

  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  auto bb = tree.rootBlackboard();
  EXPECT_EQ(bb->get<std::string>("first_speech"), "This is the test start.");
  EXPECT_EQ(bb->get<std::string>("first_closing"), "That was the test start.");
  EXPECT_EQ(bb->get<std::string>("second_closing"), "");
  EXPECT_EQ(bb->get<std::string>("first_second"), "And here is a second project.");
  EXPECT_EQ(bb->get<std::string>("first_second_image"), "images/second.png");
  EXPECT_EQ(bb->get<std::string>("second_second"), "");
  EXPECT_EQ(bb->get<std::string>("second_second_image"), "");
  EXPECT_EQ(bb->get<std::string>("first_bridge"), "Let us go to the start.");
  EXPECT_EQ(bb->get<std::string>("second_bridge"), "");
  EXPECT_TRUE(bb->get<bool>("first_point"));
  EXPECT_FALSE(bb->get<bool>("second_point"));
  EXPECT_DOUBLE_EQ(bb->get<double>("first_x"), 4.0);
  EXPECT_DOUBLE_EQ(bb->get<double>("first_y"), 0.5);
  EXPECT_DOUBLE_EQ(bb->get<double>("first_target_x"), 1.0);
  EXPECT_DOUBLE_EQ(bb->get<double>("first_target_y"), 2.0);
  EXPECT_DOUBLE_EQ(bb->get<double>("first_target_z"), 0.75);
  EXPECT_EQ(bb->get<int>("after_first"), 1);
  EXPECT_DOUBLE_EQ(bb->get<double>("second_x"), -1.5);
  EXPECT_DOUBLE_EQ(bb->get<double>("second_y"), 8.0);
  EXPECT_DOUBLE_EQ(bb->get<double>("second_target_x"), 6.0);
  EXPECT_EQ(bb->get<int>("after_second"), 0);
  EXPECT_TRUE(bb->get<std::vector<std::string>>("exhibit_queue").empty());
}

// A child hears the stop's messages for children; an older visitor, for
// whom the stop has none, the usual ones.
TEST_F(BtRosTest, SelectExhibitGivesTheMessagesForTheAgeGroup) {
  ASSERT_NO_FATAL_FAILURE(loadFixtureKnowledgeBase());
  auto tree = treeFromText(
    R"(<Sequence>
         <RetrieveListOfExhibits exhibit_list="{exhibit_queue}"/>
         <SelectExhibit age_group="child" exhibit_speech="{child_speech}"
           exhibit_closing_speech="{child_closing}" exhibit_second_speech="{child_second}"
           exhibit_bridge_speech="{child_bridge}"/>
         <SelectExhibit age_group="older" exhibit_speech="{older_speech}"
           exhibit_closing_speech="{older_closing}" exhibit_second_speech="{older_second}"
           exhibit_bridge_speech="{older_bridge}"/>
       </Sequence>)");

  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  auto bb = tree.rootBlackboard();
  EXPECT_EQ(bb->get<std::string>("child_speech"), "This is where we start!");
  EXPECT_EQ(bb->get<std::string>("child_closing"), "That was the start!");
  EXPECT_EQ(bb->get<std::string>("older_speech"), "This is the test start.");
  EXPECT_EQ(bb->get<std::string>("older_closing"), "That was the test start.");
  EXPECT_EQ(bb->get<std::string>("child_second"), "And here is another one!");
  EXPECT_EQ(bb->get<std::string>("older_second"), "And here is a second project.");
  EXPECT_EQ(bb->get<std::string>("child_bridge"), "Off we go!");
  EXPECT_EQ(bb->get<std::string>("older_bridge"), "Let us go to the start.");
}

// The knowledge base gives robot_location_pose.theta in degrees (the
// validator enforces [0, 360]); exhibit_goal_theta feeds Navigate's
// goal_theta, which is in radians.
TEST_F(BtRosTest, SelectExhibitGivesTheHeadingInRadians) {
  ASSERT_NO_FATAL_FAILURE(loadFixtureKnowledgeBase());
  auto tree = treeFromText(
    R"(<Sequence>
         <RetrieveListOfExhibits exhibit_list="{exhibit_queue}"/>
         <SelectExhibit exhibit_goal_theta="{theta}"/>
       </Sequence>)");

  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  // Fixture location 1: theta 90.0 degrees.
  EXPECT_NEAR(tree.rootBlackboard()->get<double>("theta"), M_PI / 2.0, 1e-9);
}

TEST_F(BtRosTest, BlackboardNodesSetAndCompareStrings) {
  auto tree = treeFromText(
    R"(<Sequence>
         <SetBlackboardValue key="tour_declined" value="true"/>
         <CheckBlackboard key="tour_declined" expected="true"/>
         <Inverter><CheckBlackboard key="tour_declined" expected="false"/></Inverter>
         <Inverter><CheckBlackboard key="never_set" expected="true"/></Inverter>
       </Sequence>)");

  EXPECT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
}

//=============================================================================
// Tour flow (section 1): the visitor's requests, drive lines, distances,
// battery, time limits and the tour record
//=============================================================================

TEST(TourRequest, WhatTheVisitorAsksForBetweenStops) {
  using behavior_controller::tourRequest;
  EXPECT_EQ(tourRequest(""), "continue");
  EXPECT_EQ(tourRequest("No thanks."), "thanks");   // a thank you, and on
  EXPECT_EQ(tourRequest("let's move on"), "continue");
  EXPECT_EQ(tourRequest("Next!"), "continue");
  EXPECT_EQ(tourRequest("Stop, please."), "stop");
  EXPECT_EQ(tourRequest("That's enough, thank you"), "stop");
  EXPECT_EQ(tourRequest("Sorry, I have to go"), "stop");
  EXPECT_EQ(tourRequest("don't stop"), "continue");
  EXPECT_EQ(tourRequest("Skip the next one"), "skip");
  EXPECT_EQ(tourRequest("Could you repeat that?"), "repeat");
  EXPECT_EQ(tourRequest("Say that again"), "repeat");
  EXPECT_EQ(tourRequest("Yes"), "yes");
  EXPECT_EQ(tourRequest("yes I do"), "yes");
  EXPECT_EQ(tourRequest("What is it made of?"), "question");
  EXPECT_EQ(tourRequest("Is that enough?"), "question");
  EXPECT_EQ(tourRequest("Who built this robot"), "question");
  // Longer sentences go to conversation_manager, whatever words they hold.
  EXPECT_EQ(tourRequest("where do I have to go next to see the robots"), "question");
  // Thanks, and on to the next stop; a stop or a question wins over it
  EXPECT_EQ(tourRequest("Thank you"), "thanks");
  EXPECT_EQ(tourRequest("No thanks"), "thanks");
  EXPECT_EQ(tourRequest("Murakoze"), "thanks");
  EXPECT_EQ(tourRequest("That's enough, thank you"), "stop");
  EXPECT_EQ(tourRequest("Thanks, what is that?"), "question");
}

TEST(DriveCommentary, OnTheWayOnceAfterAFewSeconds) {
  behavior_controller::DriveCommentary commentary;
  EXPECT_EQ(commentary.update(0.0, 10.0, 0, 0.0, 0.0, 0.0), "");
  EXPECT_EQ(commentary.update(2.0, 9.0, 0, 1.0, 0.0, 0.0), "");
  EXPECT_EQ(commentary.update(4.5, 7.0, 0, 3.0, 0.0, 0.0), "on_the_way");
  EXPECT_EQ(commentary.update(20.0, 4.0, 0, 6.0, 0.0, 0.0), "");
}

TEST(DriveCommentary, NoLineOnAShortDrive) {
  behavior_controller::DriveCommentary commentary;
  commentary.update(0.0, 1.5, 0, 0.0, 0.0, 0.0);
  EXPECT_EQ(commentary.update(5.0, 1.0, 0, 0.5, 0.0, 0.0), "");
}

TEST(DriveCommentary, RecoveryAndBlocked) {
  behavior_controller::DriveCommentary commentary;
  // A recovery already in the first feedback is announced.
  EXPECT_EQ(commentary.update(0.0, 1.0, 1, 0.0, 0.0, 0.0), "recovery");
  // Standing still: blocked after blockedAfter (6 s) of no progress, and
  // only once minGap (10 s) has passed since the last line.
  EXPECT_EQ(commentary.update(7.0, 1.0, 1, 0.0, 0.0, 0.0), "");
  EXPECT_EQ(commentary.update(10.5, 1.0, 1, 0.0, 0.0, 0.0), "blocked");
}

TEST(DriveCommentary, TurningOnTheSpotIsNotBlocked) {
  behavior_controller::DriveCommentary commentary;
  // A short drive, so no "on the way" line either.
  commentary.update(0.0, 1.5, 0, 0.0, 0.0, 0.0);
  for (int second = 1; second <= 9; ++second) {
    // 0.3 rad a second on the spot: no closer, but moving.
    EXPECT_EQ(commentary.update(second, 1.5, 0, 0.0, 0.0, 0.3 * second), "")
      << "at " << second << " s";
  }
}

// The tablet page's message: empty fields left out, text escaped, buttons
// as label and answer.
TEST(TabletMessage, JsonForThePage) {
  using behavior_controller::tabletMessage;
  EXPECT_EQ(tabletMessage("idle", "", "", "", ""), R"({"view":"idle"})");
  EXPECT_EQ(
    tabletMessage("exhibit", "Roomba", "", "images/roomba.jpg", ""),
    R"({"view":"exhibit","title":"Roomba","image":"images/roomba.jpg"})");
  EXPECT_EQ(
    tabletMessage("", "", "He said \"hi\"\n\\", "", ""),
    R"({"text":"He said \"hi\"\n\\"})");
  EXPECT_EQ(
    tabletMessage("question", "", "", "", "Yes=yes|No=no|Maybe"),
    R"({"view":"question","buttons":[{"label":"Yes","answer":"yes"},)"
    R"({"label":"No","answer":"no"},{"label":"Maybe","answer":"Maybe"}]})");
  EXPECT_EQ(tabletMessage("", "Murakaza neza!", "", "", ""), R"({"title":"Murakaza neza!"})");
}

// The visitors Pepper talks to: faces within 3 m, or of unknown distance.
TEST(VisitorCount, FacesCloseEnough) {
  auto faces = bt_test::faces({true, false, true});
  faces.centroids[0].z = 1.5;
  faces.centroids[1].z = 5.0;
  faces.centroids[2].z = 0.0;
  faces.width = {0.0F, 0.0F, 0.0F};
  EXPECT_EQ(behavior_controller::visitorCount(faces, 3.0), 2);
  EXPECT_EQ(behavior_controller::visitorCount(bt_test::faces({}), 3.0), 0);
}

// D1.2 2-21: a formal title when no other is said; a group's own.
TEST(AddressTitle, FormalWhenNoOtherTitle) {
  using behavior_controller::addressTitle;
  const std::string guest = "honoured guest", guests = "honoured guests";
  EXPECT_EQ(addressTitle("", "", 1, true, guest, guests), guest);
  EXPECT_EQ(addressTitle("", "older", 1, true, guest, guests), guest);
  EXPECT_EQ(addressTitle("madam", "adult", 1, true, guest, guests), "madam");
  EXPECT_EQ(addressTitle("", "child", 1, true, guest, guests), "");
  EXPECT_EQ(addressTitle("sir", "adult", 3, true, guest, guests), guests);
  EXPECT_EQ(addressTitle("", "", 1, false, guest, guests), "");
  EXPECT_EQ(addressTitle("sir", "adult", 1, false, guest, guests), "sir");
  EXPECT_EQ(addressTitle("sir", "adult", 2, false, guest, guests), "");
}

TEST(FaceDistance, DepthElseBoxWidth) {
  auto msg = bt_test::faces({true, true});
  msg.centroids[1].z = 0.0;
  EXPECT_DOUBLE_EQ(behavior_controller::faceDistance(msg, 0, 525.0, 0.31), 1.5);
  EXPECT_DOUBLE_EQ(behavior_controller::faceDistance(msg, 1, 525.0, 0.31), 525.0 * 0.31 / 80.0);
  EXPECT_DOUBLE_EQ(behavior_controller::faceDistance(msg, 5, 525.0, 0.31), 0.0);
}

TEST(BatteryPercent, ReadFromNaoqiDriversDiagnostics) {
  DiagnosticArray diagnostics;
  EXPECT_FALSE(behavior_controller::batteryPercent(diagnostics));
  diagnostic_msgs::msg::DiagnosticStatus other;
  other.name = "naoqi_driver_joints:Status";
  diagnostics.status.push_back(other);
  diagnostic_msgs::msg::DiagnosticStatus battery;
  battery.name = "naoqi_driver_battery:Status";
  battery.hardware_id = "battery";
  diagnostic_msgs::msg::KeyValue value;
  value.key = "Percentage";
  value.value = "37";
  battery.values.push_back(value);
  diagnostics.status.push_back(battery);
  EXPECT_EQ(behavior_controller::batteryPercent(diagnostics), 37);
}

TEST(TourRecord, OneLinePerTourWithAHeader) {
  behavior_controller::TourRecord record;
  record.start = 1797880000.0;
  record.duration = 412.4;
  record.outcome = "stopped";
  record.exhibitsShown = 2;
  record.exhibitsSkipped = 1;
  record.questions = 3;
  const std::string line = behavior_controller::tourRecordLine(record);
  EXPECT_NE(line.find(",412,stopped,2,1,0,3"), std::string::npos) << line;

  const std::string dir = ::testing::TempDir() + "tour_record_test";
  std::filesystem::remove_all(dir);
  std::string error;
  ASSERT_TRUE(behavior_controller::appendTourRecord(dir, record, error)) << error;
  ASSERT_TRUE(behavior_controller::appendTourRecord(dir, record, error)) << error;
  std::ifstream file(dir + "/tours.csv");
  std::vector<std::string> lines;
  for (std::string l; std::getline(file, l); ) {
    lines.push_back(l);
  }
  ASSERT_EQ(lines.size(), 3u);
  EXPECT_EQ(lines[0], behavior_controller::kTourRecordHeader);
  EXPECT_EQ(lines[1], line);
  EXPECT_EQ(lines[2], line);
}

// The tours' wait at a stop: only someone within max_distance counts; with
// include_persons a person does too (someone looking at an exhibit shows no
// face).
TEST_F(BtRosTest, IsVisitorDiscoveredCountsOnlySomeoneCloseEnough) {
  // Shared: the timer can outlive the test body.
  auto distance = std::make_shared<std::atomic<double>>(3.0);
  publishEvery<FaceDetection>(
    "/face_detection/data", milliseconds(50), [distance]() {
      auto msg = bt_test::faces({false});
      msg.centroids[0].z = *distance;
      return msg;
    });
  auto tree = treeFromText(R"(<IsVisitorDiscovered timeout="0.6" max_distance="1.5"/>)");
  EXPECT_EQ(tickUntilDone(tree), NodeStatus::FAILURE);
  *distance = 1.2;
  EXPECT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
}

TEST_F(BtRosTest, IsVisitorDiscoveredCanCountAPersonWithoutAFace) {
  publishEvery<FaceDetection>(
    "/face_detection/data", milliseconds(50), []() {return FaceDetection{};});
  publishEvery<PersonDetection>(
    "/person_detection/data", milliseconds(50), []() {
      PersonDetection msg;
      msg.person_label_id.push_back("1");
      geometry_msgs::msg::Point centroid;
      centroid.z = 2.0;
      msg.centroids.push_back(centroid);
      return msg;
    });
  auto faces_only = treeFromText(R"(<IsVisitorDiscovered timeout="0.6"/>)");
  EXPECT_EQ(tickUntilDone(faces_only), NodeStatus::FAILURE);
  auto with_persons =
    treeFromText(R"(<IsVisitorDiscovered timeout="2.0" include_persons="true"/>)");
  EXPECT_EQ(tickUntilDone(with_persons), NodeStatus::SUCCESS);
}

// Pepper's own camera gives no depth: a body tall in the image is close.
TEST(PersonIsClose, ByDepthElseByBoxHeight) {
  PersonDetection msg;
  geometry_msgs::msg::Point centroid;
  for (double z : {1.2, 2.5, 0.0, 0.0}) {
    msg.person_label_id.push_back("p");
    centroid.z = z;
    msg.centroids.push_back(centroid);
  }
  msg.height = {100.0F, 470.0F, 400.0F, 300.0F};
  using behavior_controller::personIsClose;
  EXPECT_TRUE(personIsClose(msg, 0, 1.5, 480.0, 0.8));   // depth 1.2 m, small box
  EXPECT_FALSE(personIsClose(msg, 1, 1.5, 480.0, 0.8));  // depth 2.5 m, tall box
  EXPECT_TRUE(personIsClose(msg, 2, 1.5, 480.0, 0.8));   // no depth, 83% of the image
  EXPECT_FALSE(personIsClose(msg, 3, 1.5, 480.0, 0.8));  // no depth, 63%
  EXPECT_TRUE(personIsClose(msg, 3, 0.0, 480.0, 0.8));   // no distance limit
}

// A detector that stops publishing does not leave a visitor behind.
TEST_F(BtRosTest, IsVisitorDiscoveredIgnoresAnOldDetection) {
  auto tree = treeFromText(R"(<IsVisitorDiscovered timeout="0.5"/>)");
  auto publisher = connectedPublisher<FaceDetection>("/face_detection/data");
  publisher->publish(bt_test::faces({true}));
  std::this_thread::sleep_for(milliseconds(1500));
  EXPECT_EQ(tickUntilDone(tree), NodeStatus::FAILURE);
}

TEST_F(BtRosTest, IsBatteryOkFollowsNaoqiDriversDiagnostics) {
  auto percent = std::make_shared<std::atomic<int>>(50);
  publishEvery<DiagnosticArray>(
    "/diagnostics", milliseconds(50), [percent]() {
      DiagnosticArray msg;
      diagnostic_msgs::msg::DiagnosticStatus battery;
      battery.name = "naoqi_driver_battery:Status";
      diagnostic_msgs::msg::KeyValue value;
      value.key = "Percentage";
      value.value = std::to_string(percent->load());
      battery.values.push_back(value);
      msg.status.push_back(battery);
      return msg;
    });
  auto tree = treeFromText(R"(<IsBatteryOk min_percent="20"/>)");
  // No report yet (or no driver): OK.
  EXPECT_EQ(tree.tickOnce(), NodeStatus::SUCCESS);
  *percent = 10;
  EXPECT_TRUE(waitFor([&]() {return tree.tickOnce() == NodeStatus::FAILURE;}));
  *percent = 21;
  EXPECT_TRUE(waitFor([&]() {return tree.tickOnce() == NodeStatus::SUCCESS;}));
}

TEST_F(BtRosTest, IsTimeLeftUntilTheLimit) {
  auto tree = treeFromText(
    R"(<Sequence>
         <StartTimer time="{start}"/>
         <IsTimeLeft since="{start}" limit="0"/>
         <IsTimeLeft since="{start}" limit="60"/>
         <Sleep msec="50"/>
         <Inverter><IsTimeLeft since="{start}" limit="0.01"/></Inverter>
       </Sequence>)");
  EXPECT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
}

// The answer waits until pause_duration has passed since the visitor spoke.
TEST_F(BtRosTest, WaitSinceWaitsOnlyForWhatIsLeft) {
  auto tree = treeFromText(
    R"(<Sequence>
         <StartTimer time="{heard_at}"/>
         <Sleep msec="100"/>
         <StartTimer time="{before}"/>
         <WaitSince since="{heard_at}" seconds="0.3"/>
         <Inverter><IsTimeLeft since="{heard_at}" limit="0.3"/></Inverter>
         <IsTimeLeft since="{before}" limit="0.29"/>
         <WaitSince since="{heard_at}" seconds="0"/>
       </Sequence>)");
  EXPECT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
}

// A tablet button's answer, or FAILURE after the timeout without one.
TEST_F(BtRosTest, TabletAnswerTakesAButtonOrTimesOut) {
  auto silent = treeFromText(R"(<TabletAnswer timeout="0.3" answer="{a}"/>)");
  EXPECT_EQ(tickUntilDone(silent), NodeStatus::FAILURE);

  publishEvery<std_msgs::msg::String>(
    "/naoqi_driver/tablet/answer", milliseconds(50), []() {
      std_msgs::msg::String msg;
      msg.data = "no";
      return msg;
    });
  auto pressed = treeFromText(R"(<TabletAnswer timeout="5.0" answer="{a}"/>)");
  ASSERT_EQ(tickUntilDone(pressed), NodeStatus::SUCCESS);
  EXPECT_EQ(pressed.rootBlackboard()->get<std::string>("a"), "no");
}

TEST_F(BtRosTest, IsListWithExhibitCanAskForMoreThanOne) {
  auto tree = treeFromText(
    R"(<Sequence>
         <RetrieveListOfExhibits exhibit_list="{exhibit_queue}"/>
         <IsListWithExhibit min_count="2"/>
         <Inverter><IsListWithExhibit min_count="1000"/></Inverter>
       </Sequence>)");
  EXPECT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
}

TEST_F(BtRosTest, ClassifyTourRequestWritesTheRequest) {
  auto tree = treeFromText(
    R"(<ClassifyTourRequest utterance="skip it" request="{request}"/>)");
  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  EXPECT_EQ(tree.rootBlackboard()->get<std::string>("request"), "skip");
}

// Pepper turns round to look for a visitor who has gone (FindVisitor).
TEST_F(TurnToTest, TurnsAroundByTurnDeg) {
  auto tree = turnTree(R"(turn_deg="180")");
  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  const auto goals = server_->goals();
  ASSERT_EQ(goals.size(), 1u);
  EXPECT_NEAR(goals[0].target_yaw, M_PI, 1e-4);
}

// Nav2 starts a recovery: Pepper says recovery_speech, and the drive goes on
// without waiting for it.
TEST_F(BtRosTest, NavigateSaysALineWhenNav2StartsARecovery) {
  auto tts = serveAction<TTS>(
    "/text_to_speech", [](const TTS::Goal &) {return withMessage<TTS>(true, "spoken");});
  serveAction<NavigateToPose>(
    "/navigate_to_pose", [](const NavigateToPose::Goal &) {
      Reply<NavigateToPose> reply;
      NavigateToPose::Feedback feedback;
      feedback.number_of_recoveries = 1;
      feedback.distance_remaining = 3.0f;
      reply.feedback = feedback;
      reply.delay = milliseconds(800);
      return reply;
    });
  auto tree = treeFromText(
    R"(<Navigate goal_x="1.0" goal_y="0.0" recovery_speech="Excuse me, I need to find my way."
                 drive_speech="Please stay close to me."/>)");
  ASSERT_EQ(tickUntilDone(tree), NodeStatus::SUCCESS);
  ASSERT_TRUE(waitFor([&]() {return tts->goals().size() == 1u;}));
  EXPECT_EQ(tts->goals()[0].text, "Excuse me, I need to find my way.");
}

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
