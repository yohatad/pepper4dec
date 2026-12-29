/* test_behavior_controller_utilities.cpp
 *
 * Unit tests for the non-ROS-runtime utilities in
 * behavior_controller_utilities.cpp: TextUtils, the environment knowledge
 * base validator, ConfigManager, and KnowledgeManager. YAML fixtures live in
 * test/fixtures/ (the path is injected at compile time as TEST_FIXTURE_DIR).
 *
 * Ordering: ConfigManager and KnowledgeManager are process-wide singletons,
 * so their state persists across tests in this binary. Every test touching
 * them lives in the single `Singletons` suite below, in a deliberate
 * declaration order — do not run this binary with --gtest_shuffle.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Date: Jul 18, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 */

#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <fstream>

#include <string>
#include <vector>

#include "behavior_controller/behavior_controller_interface.h"

namespace
{
const char kFixtureDir[] = TEST_FIXTURE_DIR;
}

//=============================================================================
// TextUtils — pure functions, no ordering concerns
//=============================================================================

TEST(TextUtils, ToLowerCase) {
  EXPECT_EQ(TextUtils::toLowerCase("HeLLo World"), "hello world");
  EXPECT_EQ(TextUtils::toLowerCase("already lower"), "already lower");
  EXPECT_EQ(TextUtils::toLowerCase("MIXED 123 !?"), "mixed 123 !?");
  EXPECT_EQ(TextUtils::toLowerCase(""), "");
}

TEST(TextUtils, SplitSkipsEmptyTokens) {
  EXPECT_EQ(
    TextUtils::split("a,b,c", ','),
    (std::vector<std::string>{"a", "b", "c"}));
  // Consecutive/leading/trailing delimiters produce no empty tokens.
  EXPECT_EQ(
    TextUtils::split(",a,,b,", ','),
    (std::vector<std::string>{"a", "b"}));
  EXPECT_EQ(TextUtils::split("", ','), (std::vector<std::string>{}));
  EXPECT_EQ(
    TextUtils::split("single", ','),
    (std::vector<std::string>{"single"}));
}

TEST(TextUtils, Trim) {
  EXPECT_EQ(TextUtils::trim("  hello  "), "hello");
  EXPECT_EQ(TextUtils::trim("\t\n hi \r\n"), "hi");
  EXPECT_EQ(TextUtils::trim("no-trim"), "no-trim");
  EXPECT_EQ(TextUtils::trim("   "), "");
  EXPECT_EQ(TextUtils::trim(""), "");
  // Interior whitespace is preserved.
  EXPECT_EQ(TextUtils::trim("  a b  "), "a b");
}

// containsAnyWord uses \b word boundaries and lowercases both sides — this is
// what gates yes/no style intent matching in the behavior tree, so pin the
// semantics: substrings inside larger words must NOT match.
TEST(TextUtils, ContainsAnyWordUsesWordBoundaries) {
  const std::vector<std::string> words{"yes", "sure"};
  EXPECT_TRUE(TextUtils::containsAnyWord("Yes please", words));
  EXPECT_TRUE(TextUtils::containsAnyWord("oh SURE, why not", words));
  EXPECT_TRUE(TextUtils::containsAnyWord("yes", words));
  // "eyes" contains "yes" as a substring but not as a word.
  EXPECT_FALSE(TextUtils::containsAnyWord("my eyes hurt", words));
  EXPECT_FALSE(TextUtils::containsAnyWord("measure twice", words));
  EXPECT_FALSE(TextUtils::containsAnyWord("", words));
  EXPECT_FALSE(TextUtils::containsAnyWord("anything", {}));
}

//=============================================================================
// validateEnvironmentKnowledgeBase — stateless, takes a full file path
//=============================================================================

TEST(KnowledgeBaseValidator, AcceptsValidFixture) {
  EXPECT_TRUE(
    behavior_controller::validateEnvironmentKnowledgeBase(
      std::string(kFixtureDir) + "/data/testEnvKB.yaml"));
}

TEST(KnowledgeBaseValidator, AcceptsShippedKnowledgeBases) {
  // The KBs actually deployed on the robot must always validate — this
  // catches accidental edits to the production data files.
  EXPECT_TRUE(
    behavior_controller::validateEnvironmentKnowledgeBase(
      std::string(kFixtureDir) + "/../../data/decEnvironmentKnowledgeBase.yaml"));
  EXPECT_TRUE(
    behavior_controller::validateEnvironmentKnowledgeBase(
      std::string(kFixtureDir) + "/../../data/labEnvironmentKnowledgeBase.yaml"));
  EXPECT_TRUE(
    behavior_controller::validateEnvironmentKnowledgeBase(
      std::string(kFixtureDir) + "/../../data/decEnvironmentKnowledgeBase_short.yaml"));
}

TEST(KnowledgeBaseValidator, RejectsTourReferencingUndefinedLocation) {
  EXPECT_FALSE(
    behavior_controller::validateEnvironmentKnowledgeBase(
      std::string(kFixtureDir) + "/data/invalid_tour_ref.yaml"));
}

TEST(KnowledgeBaseValidator, RejectsThetaOutOfRange) {
  EXPECT_FALSE(
    behavior_controller::validateEnvironmentKnowledgeBase(
      std::string(kFixtureDir) + "/data/theta_out_of_range.yaml"));
}

TEST(KnowledgeBaseValidator, RejectsTargetHigherThanThreeMetres) {
  EXPECT_FALSE(
    behavior_controller::validateEnvironmentKnowledgeBase(
      std::string(kFixtureDir) + "/data/target_too_high.yaml"));
}

TEST(KnowledgeBaseValidator, RejectsMissingFile) {
  EXPECT_FALSE(
    behavior_controller::validateEnvironmentKnowledgeBase(
      std::string(kFixtureDir) + "/data/does_not_exist.yaml"));
}

//=============================================================================
// Singletons — order-dependent, see file header note
//=============================================================================

// Declared FIRST among singleton tests: must run before any loadFromPackage.
TEST(Singletons, KnowledgeManagerThrowsBeforeLoad) {
  EXPECT_THROW(
    KnowledgeManager::instance().getUtilityPhrase("1"),
    std::runtime_error);
  EXPECT_THROW(
    KnowledgeManager::instance().getLocationInfo("1"),
    std::runtime_error);
  EXPECT_THROW(
    KnowledgeManager::instance().getTourSpecification(),
    std::runtime_error);
}

TEST(Singletons, ConfigManagerLoadsGoodConfig) {
  auto & config = ConfigManager::instance();
  ASSERT_TRUE(config.loadFromFile(std::string(kFixtureDir) + "/config_good.yaml"));
  EXPECT_EQ(config.getScenarioSpecification(), "test_tour");
  EXPECT_EQ(config.getCultureKnowledgeBasePath(), "testCultureKB.yaml");
  EXPECT_EQ(config.getEnvironmentKnowledgeBasePath(), "testEnvKB.yaml");
  EXPECT_FALSE(config.isVerbose());
  EXPECT_DOUBLE_EQ(config.getVisitorCooldown(), 2.5);
}

TEST(Singletons, ConfigManagerAppliesDefaultsForMissingKeys) {
  auto & config = ConfigManager::instance();
  ASSERT_TRUE(config.loadFromFile(std::string(kFixtureDir) + "/config_minimal.yaml"));
  EXPECT_TRUE(config.isVerbose());
  // Absent keys fall back to the documented defaults, replacing whatever
  // the previous load set.
  EXPECT_EQ(config.getScenarioSpecification(), "lab_tour");
  EXPECT_EQ(config.getCultureKnowledgeBasePath(), "cultureKnowledgeBase.yaml");
  EXPECT_EQ(
    config.getEnvironmentKnowledgeBasePath(),
    "labEnvironmentKnowledgeBase.yaml");
  EXPECT_DOUBLE_EQ(config.getVisitorCooldown(), 15.0);
}

TEST(Singletons, ConfigManagerRejectsMissingFile) {
  EXPECT_FALSE(
    ConfigManager::instance().loadFromFile(
      std::string(kFixtureDir) + "/no_such_config.yaml"));
}

TEST(Singletons, KnowledgeManagerLoadsFixturePackage) {
  // Point the config at the test KBs, then load the fixture "package"
  // (loadFromPackage appends /data/<filename> itself).
  ASSERT_TRUE(
    ConfigManager::instance().loadFromFile(
      std::string(kFixtureDir) + "/config_good.yaml"));
  ASSERT_TRUE(KnowledgeManager::instance().loadFromPackage(kFixtureDir));

  auto & km = KnowledgeManager::instance();

  // Utility phrases: integer and string keys both usable as string IDs.
  EXPECT_EQ(km.getUtilityPhrase("1"), "Hello from the test fixture");
  EXPECT_EQ(km.getUtilityPhrase("greeting"), "Welcome to the test lab");
  // A list of wordings is kept together, and said in turn
  const std::string onward = km.getUtilityPhrase("onward");
  EXPECT_EQ(
    behavior_controller::phraseVariants(onward),
    (std::vector<std::string>{"Shall we go on?", "Ready for the next one?", "Let's move on."}));
  EXPECT_EQ(behavior_controller::nextVariant(onward), "Shall we go on?");
  EXPECT_EQ(behavior_controller::nextVariant(onward), "Ready for the next one?");
  EXPECT_EQ(behavior_controller::nextVariant(onward), "Let's move on.");
  EXPECT_EQ(behavior_controller::nextVariant(onward), "Shall we go on?");
  behavior_controller::resetVariants();
  EXPECT_EQ(behavior_controller::nextVariant(onward), "Shall we go on?");
  // One wording: as it is
  EXPECT_EQ(behavior_controller::nextVariant("Here we are."), "Here we are.");
  EXPECT_THROW(km.getUtilityPhrase("nonexistent"), std::runtime_error);

  // Locations: full field round trip from YAML to LocationInfo.
  auto start = km.getLocationInfo("1");
  EXPECT_EQ(start.description, "Test starting location");
  EXPECT_DOUBLE_EQ(start.robotPose.x, 4.0);
  EXPECT_DOUBLE_EQ(start.robotPose.y, 0.5);
  EXPECT_DOUBLE_EQ(start.robotPose.theta, 90.0);
  EXPECT_DOUBLE_EQ(start.gestureTarget.x, 1.0);
  EXPECT_DOUBLE_EQ(start.gestureTarget.y, 2.0);
  EXPECT_DOUBLE_EQ(start.gestureTarget.z, 0.75);
  EXPECT_EQ(start.gestureMessage, "This is the test start.");
  EXPECT_EQ(start.closingMessage, "That was the test start.");
  EXPECT_EQ(start.secondMessage, "And here is a second project.");
  EXPECT_EQ(start.secondMessageByAge.at("child"), "And here is another one!");
  EXPECT_EQ(start.secondImage, "images/second.png");
  EXPECT_EQ(start.bridgeMessage, "Let us go to the start.");
  EXPECT_EQ(start.bridgeMessageByAge.at("child"), "Off we go!");
  EXPECT_TRUE(start.pointAtExhibit);      // absent: point

  auto booth = km.getLocationInfo("booth");
  EXPECT_EQ(booth.description, "Test booth");
  EXPECT_EQ(booth.gestureMessage, "");    // empty message is allowed
  EXPECT_EQ(booth.closingMessage, "");    // optional, absent here
  EXPECT_EQ(booth.secondMessage, "");     // optional, absent here
  EXPECT_EQ(booth.secondImage, "");
  EXPECT_EQ(booth.bridgeMessage, "");     // optional, absent here
  EXPECT_FALSE(booth.pointAtExhibit);
  EXPECT_EQ(booth.culturalKnowledge, (std::vector<std::string>{"TestNorm", "OtherNorm"}));

  // The culture knowledge base's values, as text; utility_phrases is not one
  const auto & values = km.getCultureValues();
  EXPECT_EQ(values.at("bow_extent_greeting"), "10");
  EXPECT_EQ(values.at("deictic_shape"), "PALM_UPWARDS");
  EXPECT_EQ(values.count("utility_phrases"), 0u);

  EXPECT_THROW(km.getLocationInfo("ghost"), std::runtime_error);

  // The optional greeting pose, theta in degrees as written
  ASSERT_TRUE(km.getGreetingPose().has_value());
  EXPECT_DOUBLE_EQ(km.getGreetingPose()->x, 3.5);
  EXPECT_DOUBLE_EQ(km.getGreetingPose()->y, 1.0);
  EXPECT_DOUBLE_EQ(km.getGreetingPose()->theta, 180.0);

  // Tour specification preserves order and coerces integer IDs to strings.
  auto tour = km.getTourSpecification();
  ASSERT_EQ(tour.getLocationCount(), 2u);
  EXPECT_EQ(tour.locationIds[0], "1");
  EXPECT_EQ(tour.locationIds[1], "booth");
}

// The environment knowledge base's utility_phrases replace the culture's: the
// lab and the DEC each name themselves in the welcome and the tour question.
// Loading another environment must not keep the previous one's phrases.
TEST(Singletons, EnvironmentPhrasesReplaceTheCultureDefaults) {
  const std::string package = std::string(kFixtureDir) + "/../..";
  const auto load = [&package](const std::string & environment) {
      const std::string config = ::testing::TempDir() + "behavior_controller_phrases.yaml";
      std::ofstream(config) <<
        "culture_knowledge_base: \"cultureKnowledgeBase.yaml\"\n"
        "environment_knowledge_base: \"" << environment << "\"\n";
      return ConfigManager::instance().loadFromFile(config) &&
             KnowledgeManager::instance().loadFromPackage(package);
    };
  auto & km = KnowledgeManager::instance();

  ASSERT_TRUE(load("labEnvironmentKnowledgeBase.yaml"));
  EXPECT_NE(
    km.getUtilityPhrase("query_tour_speech").find("Robotics and AI Lab"), std::string::npos);
  const std::string culture_default = km.getUtilityPhrase("follow_me_speech");

  ASSERT_TRUE(load("decEnvironmentKnowledgeBase.yaml"));
  EXPECT_NE(
    km.getUtilityPhrase("query_tour_speech").find("Digital Experience Center"),
    std::string::npos);
  EXPECT_EQ(km.getUtilityPhrase("welcome_speech"), "Welcome, {title}!");
  EXPECT_EQ(km.getUtilityPhrase("follow_me_speech"), culture_default);  // not overridden
  // No greeting_pose: none, not one left over from a knowledge base before
  EXPECT_FALSE(km.getGreetingPose().has_value());
}

// point_at_exhibit must be true or false.
TEST(KnowledgeBaseValidator, RejectsAPointAtExhibitThatIsNotABool) {
  const std::string fixture = std::string(kFixtureDir) + "/data/testEnvKB.yaml";
  const std::string bad = ::testing::TempDir() + "behavior_controller_bad_point.yaml";
  YAML::Node kb = YAML::LoadFile(fixture);
  kb["locations"]["booth"]["point_at_exhibit"] = "sometimes";
  std::ofstream(bad) << kb;
  EXPECT_FALSE(behavior_controller::validateEnvironmentKnowledgeBase(bad));
}

// greeting_pose is checked like standby_pose: x, y, theta in [0, 360].
TEST(KnowledgeBaseValidator, RejectsABadGreetingPose) {
  const std::string fixture = std::string(kFixtureDir) + "/data/testEnvKB.yaml";
  const std::string bad = ::testing::TempDir() + "behavior_controller_bad_greeting.yaml";
  YAML::Node kb = YAML::LoadFile(fixture);
  kb["greeting_pose"]["theta"] = 400.0;
  std::ofstream(bad) << kb;
  EXPECT_FALSE(behavior_controller::validateEnvironmentKnowledgeBase(bad));
  kb["greeting_pose"] = "the front";
  std::ofstream(bad) << kb;
  EXPECT_FALSE(behavior_controller::validateEnvironmentKnowledgeBase(bad));
}

// A phrase an environment replaces loses the culture's age variants of it:
// they would greet a child with the culture's text, not the place's.
TEST(KnowledgeManager, ReplacedPhraseDropsItsVariants) {
  const std::string package = ::testing::TempDir() + "behavior_controller_variants";
  std::filesystem::create_directories(package + "/data");
  std::ofstream(package + "/data/culture.yaml") <<
    "utility_phrases:\n"
    "  english:\n"
    "    welcome_speech: \"Hello!\"\n"
    "    welcome_speech_child: \"Hi!\"\n"
    "    follow_me_speech: \"Please follow me\"\n"
    "    follow_me_speech_child: \"Come with me!\"\n";
  {
    std::ifstream fixture(std::string(kFixtureDir) + "/data/testEnvKB.yaml");
    std::ofstream env(package + "/data/env.yaml");
    env << fixture.rdbuf() << "\nutility_phrases:\n  english:\n"
      "    welcome_speech: \"Welcome to the test lab!\"\n";
  }
  const std::string config = ::testing::TempDir() + "behavior_controller_variants.yaml";
  std::ofstream(config) <<
    "culture_knowledge_base: \"culture.yaml\"\n"
    "environment_knowledge_base: \"env.yaml\"\n";
  ASSERT_TRUE(ConfigManager::instance().loadFromFile(config));
  auto & km = KnowledgeManager::instance();
  ASSERT_TRUE(km.loadFromPackage(package));

  const auto & phrases = km.getUtilityPhrases();
  EXPECT_EQ(phrases.at("welcome_speech"), "Welcome to the test lab!");
  EXPECT_EQ(phrases.count("welcome_speech_child"), 0u);
  EXPECT_EQ(phrases.at("follow_me_speech_child"), "Come with me!");
  std::filesystem::remove_all(package);
}

TEST(ConfigManager, VisitorAdaptationDefaultsAndOverrides) {
  const std::string config = ::testing::TempDir() + "behavior_controller_adaptation.yaml";
  std::ofstream(config) << "verbose_mode: false\n";
  ASSERT_TRUE(ConfigManager::instance().loadFromFile(config));
  const VisitorAdaptation defaults;
  const auto & loaded = ConfigManager::instance().getVisitorAdaptation();
  EXPECT_FALSE(loaded.genderedAddress);
  EXPECT_DOUBLE_EQ(loaded.titleMinConfidence, 0.99);
  EXPECT_EQ(loaded.titleMinEstimates, 3);
  EXPECT_DOUBLE_EQ(loaded.childMaxAge, 13.0);
  EXPECT_DOUBLE_EQ(loaded.olderMinAge, 60.0);
  EXPECT_DOUBLE_EQ(loaded.olderVolumeScale, defaults.olderVolumeScale);

  std::ofstream(config) <<
    "gendered_address: true\ntitle_min_confidence: 0.95\ntitle_min_estimates: 2\n"
    "child_max_age: 18.0\nolder_min_age: 65.0\nolder_volume_scale: 0.7\n";
  ASSERT_TRUE(ConfigManager::instance().loadFromFile(config));
  const auto & set = ConfigManager::instance().getVisitorAdaptation();
  EXPECT_TRUE(set.genderedAddress);
  EXPECT_DOUBLE_EQ(set.titleMinConfidence, 0.95);
  EXPECT_EQ(set.titleMinEstimates, 2);
  EXPECT_DOUBLE_EQ(set.childMaxAge, 18.0);
  EXPECT_DOUBLE_EQ(set.olderMinAge, 65.0);
  EXPECT_DOUBLE_EQ(set.olderVolumeScale, 0.7);
  std::ofstream(config) << "verbose_mode: false\n";
  ASSERT_TRUE(ConfigManager::instance().loadFromFile(config));
}

TEST(ConfigManager, TourFlowDefaultsAndOverrides) {
  const std::string config = ::testing::TempDir() + "behavior_controller_tour_flow.yaml";
  std::ofstream(config) << "verbose_mode: false\n";
  ASSERT_TRUE(ConfigManager::instance().loadFromFile(config));
  const auto & loaded = ConfigManager::instance().getTourFlow();
  EXPECT_DOUBLE_EQ(loaded.greetDistance, 2.0);
  EXPECT_DOUBLE_EQ(loaded.noticeDistance, 6.0);
  EXPECT_DOUBLE_EQ(loaded.followDistance, 1.5);
  EXPECT_DOUBLE_EQ(loaded.visitorWait, 10.0);
  EXPECT_DOUBLE_EQ(loaded.tourTimeLimit, 1200.0);
  EXPECT_DOUBLE_EQ(loaded.stopTimeLimit, 300.0);
  EXPECT_EQ(loaded.minBatteryPercent, 20);
  EXPECT_EQ(loaded.tourLogDirectory, "~/.ros/tours");

  std::ofstream(config) <<
    "greet_distance: 2.5\nnotice_distance: 4.0\nfollow_distance: 1.0\nvisitor_wait: 5.0\n"
    "tour_time_limit: 0.0\n"
    "stop_time_limit: 60.0\nmin_battery_percent: 0\ntour_log_directory: \"\"\n";
  ASSERT_TRUE(ConfigManager::instance().loadFromFile(config));
  const auto & set = ConfigManager::instance().getTourFlow();
  EXPECT_DOUBLE_EQ(set.greetDistance, 2.5);
  EXPECT_DOUBLE_EQ(set.noticeDistance, 4.0);
  EXPECT_DOUBLE_EQ(set.followDistance, 1.0);
  EXPECT_DOUBLE_EQ(set.visitorWait, 5.0);
  EXPECT_DOUBLE_EQ(set.tourTimeLimit, 0.0);
  EXPECT_DOUBLE_EQ(set.stopTimeLimit, 60.0);
  EXPECT_EQ(set.minBatteryPercent, 0);
  EXPECT_EQ(set.tourLogDirectory, "");
}

TEST(ConfigManager, CulturalNormsAreOnUnlessSwitchedOffButTitleAndRightHand) {
  const std::string config = ::testing::TempDir() + "behavior_controller_norms.yaml";
  std::ofstream(config) << "verbose_mode: false\n";
  ASSERT_TRUE(ConfigManager::instance().loadFromFile(config));
  const auto & on = ConfigManager::instance().getCulturalNorms();
  EXPECT_TRUE(on.greetingBow);
  EXPECT_TRUE(on.gratitudeBow);
  EXPECT_TRUE(on.respectBow);
  EXPECT_TRUE(on.nod);
  EXPECT_TRUE(on.visitorGreetsFirst);
  EXPECT_FALSE(on.rightHandPointing);   // off by default: the nearer hand
  EXPECT_TRUE(on.socialPhrases);
  EXPECT_FALSE(on.formalTitle);   // off by default: no title
  EXPECT_TRUE(on.answerPause);

  std::ofstream(config) <<
    "norm_greeting_bow: false\nnorm_gratitude_bow: false\nnorm_respect_bow: false\n"
    "norm_nod: false\nnorm_visitor_greets_first: false\n"
    "norm_right_hand_pointing: false\nnorm_social_phrases: false\nnorm_formal_title: false\n"
    "norm_answer_pause: false\n";
  ASSERT_TRUE(ConfigManager::instance().loadFromFile(config));
  const auto & off = ConfigManager::instance().getCulturalNorms();
  EXPECT_FALSE(off.greetingBow);
  EXPECT_FALSE(off.gratitudeBow);
  EXPECT_FALSE(off.respectBow);
  EXPECT_FALSE(off.nod);
  EXPECT_FALSE(off.visitorGreetsFirst);
  EXPECT_FALSE(off.rightHandPointing);
  EXPECT_FALSE(off.socialPhrases);
  EXPECT_FALSE(off.formalTitle);
  EXPECT_FALSE(off.answerPause);

  std::ofstream(config) << "norm_formal_title: true\n";
  ASSERT_TRUE(ConfigManager::instance().loadFromFile(config));
  EXPECT_TRUE(ConfigManager::instance().getCulturalNorms().formalTitle);
}

// language: "en" by default, "rw" for the Kinyarwanda greeting and thanks;
// anything else is English.
TEST(ConfigManager, LanguageIsEnglishUnlessKinyarwanda) {
  const std::string config = ::testing::TempDir() + "behavior_controller_language.yaml";
  std::ofstream(config) << "verbose_mode: false\n";
  ASSERT_TRUE(ConfigManager::instance().loadFromFile(config));
  EXPECT_EQ(ConfigManager::instance().getLanguage(), "en");
  std::ofstream(config) << "language: \"rw\"\n";
  ASSERT_TRUE(ConfigManager::instance().loadFromFile(config));
  EXPECT_EQ(ConfigManager::instance().getLanguage(), "rw");
  std::ofstream(config) << "language: \"fr\"\n";
  ASSERT_TRUE(ConfigManager::instance().loadFromFile(config));
  EXPECT_EQ(ConfigManager::instance().getLanguage(), "en");
}
