/* test_age_gender_profile.cpp
 *
 * Unit tests for the temporal-smoothing logic in AgeGenderPersonProfile
 * (median age + mean gender probability over a sliding 5-estimate window),
 * its conversion to dec_interfaces/AgeGender, the EstimateLog,
 * and AgeGenderBoundingBox's centroid-to-corners conversion.
 *
 * Pure data structures — no ROS graph, no MiVOLO model, no camera. Expected
 * values are hand-computed medians and means, invariants that must hold
 * (window bounding, tie-break direction), or the documented CSV layout.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Date: Aug 16, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 */

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "face_detection/age_gender_detection_interface.h"

//=============================================================================
// AgeGenderBoundingBox::fromCentroid
//=============================================================================

// (a) Hand-derived: the centroid sits at the box centre, so the corners are
// the centroid plus/minus half the extents, and z carries through as depth.
TEST(AgeGenderBoundingBox, FromCentroidComputesCorners) {
  geometry_msgs::msg::Point centroid;
  centroid.x = 100.0;
  centroid.y = 200.0;
  centroid.z = 1.5;    // metres

  auto bbox = AgeGenderBoundingBox::fromCentroid(centroid, 40.0f, 60.0f, true);
  EXPECT_DOUBLE_EQ(bbox.x1, 80.0);
  EXPECT_DOUBLE_EQ(bbox.x2, 120.0);
  EXPECT_DOUBLE_EQ(bbox.y1, 170.0);
  EXPECT_DOUBLE_EQ(bbox.y2, 230.0);
  EXPECT_DOUBLE_EQ(bbox.depth, 1.5);
  EXPECT_TRUE(bbox.mutual_gaze);
}

// mutual_gaze defaults to false — it is only meaningful for face detections,
// and person boxes must not claim eye contact they never measured.
TEST(AgeGenderBoundingBox, MutualGazeDefaultsToFalse) {
  geometry_msgs::msg::Point centroid;
  auto bbox = AgeGenderBoundingBox::fromCentroid(centroid, 10.0f, 10.0f);
  EXPECT_FALSE(bbox.mutual_gaze);
}

// (b) Property: corners stay correctly ordered (x1 < x2, y1 < y2) for any
// positive extent — downstream crop extraction assumes this ordering.
TEST(AgeGenderBoundingBox, CornersStayOrdered) {
  geometry_msgs::msg::Point centroid;
  for (double cx : {-50.0, 0.0, 640.0}) {
    centroid.x = cx;
    centroid.y = cx;
    auto bbox = AgeGenderBoundingBox::fromCentroid(centroid, 1.0f, 1.0f);
    EXPECT_LT(bbox.x1, bbox.x2) << "cx=" << cx;
    EXPECT_LT(bbox.y1, bbox.y2) << "cx=" << cx;
  }
}

//=============================================================================
// AgeGenderPersonProfile::addEstimate — age median
//=============================================================================

TEST(AgeGenderProfile, StartsEmpty) {
  AgeGenderPersonProfile profile;
  EXPECT_FALSE(profile.has_valid_estimate);
  EXPECT_FALSE(profile.age.has_value());
  EXPECT_FALSE(profile.gender.has_value());
  EXPECT_EQ(profile.estimation_count, 0);
}

// (a) Hand-computed: a single estimate is its own median.
TEST(AgeGenderProfile, FirstEstimateBecomesTheMedian) {
  AgeGenderPersonProfile profile;
  profile.addEstimate(30.0, 0.9);
  ASSERT_TRUE(profile.age.has_value());
  EXPECT_DOUBLE_EQ(*profile.age, 30.0);
  EXPECT_TRUE(profile.has_valid_estimate);
  EXPECT_EQ(profile.estimation_count, 1);
}

// (a) Hand-computed: odd count takes the middle element, even count averages
// the two middle elements. Median (not mean) is what makes a single wild
// outlier frame unable to move the reported age much.
TEST(AgeGenderProfile, AgeIsMedianNotMean) {
  AgeGenderPersonProfile profile;
  profile.addEstimate(20.0, 0.9);
  profile.addEstimate(30.0, 0.9);
  // Two values -> mean of the middle pair.
  EXPECT_DOUBLE_EQ(*profile.age, 25.0);

  profile.addEstimate(100.0, 0.9);    // outlier
  // Sorted {20, 30, 100} -> median 30, not the mean of 50.
  EXPECT_DOUBLE_EQ(*profile.age, 30.0);
}

// (a) Hand-computed: insertion order must not matter to the median.
TEST(AgeGenderProfile, MedianIgnoresInsertionOrder) {
  AgeGenderPersonProfile ascending;
  for (double a : {10.0, 20.0, 30.0, 40.0, 50.0}) {
    ascending.addEstimate(a, 0.9);
  }

  AgeGenderPersonProfile shuffled;
  for (double a : {30.0, 50.0, 10.0, 40.0, 20.0}) {
    shuffled.addEstimate(a, 0.9);
  }

  EXPECT_DOUBLE_EQ(*ascending.age, 30.0);
  EXPECT_DOUBLE_EQ(*shuffled.age, *ascending.age);
}

// (b) Property: the window holds at most kHistoryMaxLen entries, so old
// estimates age out. Without this the profile would drift toward whatever the
// person looked like when first seen and never recover.
TEST(AgeGenderProfile, HistoryIsBoundedAndOldEstimatesAgeOut) {
  AgeGenderPersonProfile profile;
  // Five estimates at 10, then five at 80 — the window should hold only 80s.
  for (int i = 0; i < 5; ++i) {
    profile.addEstimate(10.0, 0.9);
  }
  EXPECT_DOUBLE_EQ(*profile.age, 10.0);
  EXPECT_EQ(profile.age_history.size(), AgeGenderPersonProfile::kHistoryMaxLen);

  for (int i = 0; i < 5; ++i) {
    profile.addEstimate(80.0, 0.9);
  }
  EXPECT_EQ(profile.age_history.size(), AgeGenderPersonProfile::kHistoryMaxLen);
  EXPECT_DOUBLE_EQ(*profile.age, 80.0);

  // estimation_count is a lifetime counter, NOT the window size.
  EXPECT_EQ(profile.estimation_count, 10);
}

//=============================================================================
// addEstimate — mean gender probability
//=============================================================================

// The fault this replaced: the old vote gave every estimate's winning label
// its own confidence and reported the winner's share, so one estimate at
// 0.8, or five at 0.51, came out as 1.0. The mean keeps what the model said.
TEST(AgeGenderProfile, OneEstimateKeepsItsProbability) {
  AgeGenderPersonProfile profile;
  profile.addEstimate(30.0, 0.8);
  ASSERT_TRUE(profile.gender.has_value());
  EXPECT_EQ(*profile.gender, "male");
  ASSERT_TRUE(profile.gender_confidence.has_value());
  EXPECT_NEAR(*profile.gender_confidence, 0.8, 1e-12);
}

TEST(AgeGenderProfile, FiveUnsureEstimatesStayUnsure) {
  AgeGenderPersonProfile profile;
  for (int i = 0; i < 5; ++i) {
    profile.addEstimate(30.0, 0.51);
  }
  EXPECT_EQ(*profile.gender, "male");
  EXPECT_NEAR(*profile.gender_confidence, 0.51, 1e-12);
}

// (a) Hand-computed: P(male) 0.6, 0.6, 0.1 has mean 1.3 / 3 < 0.5, so
// female with 1 - 1.3 / 3. A vote by count would have said male.
TEST(AgeGenderProfile, GenderFollowsTheMeanNotTheCount) {
  AgeGenderPersonProfile profile;
  profile.addEstimate(30.0, 0.6);
  profile.addEstimate(30.0, 0.6);
  profile.addEstimate(30.0, 0.1);
  EXPECT_EQ(*profile.gender, "female");
  EXPECT_NEAR(*profile.gender_confidence, 1.0 - 1.3 / 3.0, 1e-12);
}

TEST(AgeGenderProfile, FemaleConfidenceIsOneMinusMaleProbability) {
  AgeGenderPersonProfile profile;
  profile.addEstimate(30.0, 0.2);
  EXPECT_EQ(*profile.gender, "female");
  EXPECT_NEAR(*profile.gender_confidence, 0.8, 1e-12);
}

// (b) Property: confidence is the probability of the reported gender, so it
// is always in [0.5, 1.0], whatever goes in.
TEST(AgeGenderProfile, ConfidenceStaysBetweenHalfAndOne) {
  AgeGenderPersonProfile profile;
  for (double p : {0.0, 0.3, 0.5, 0.51, 0.99, 1.0, 0.7, 0.05}) {
    profile.addEstimate(30.0, p);
    EXPECT_GE(*profile.gender_confidence, 0.5) << "after " << p;
    EXPECT_LE(*profile.gender_confidence, 1.0) << "after " << p;
  }
}

// (b) Documented tie-break: a mean of exactly 0.5 gives FEMALE, as the old
// vote did. Pinned so the bias is a deliberate choice.
TEST(AgeGenderProfile, ExactTieResolvesToFemale) {
  AgeGenderPersonProfile profile;
  profile.addEstimate(30.0, 0.7);
  profile.addEstimate(30.0, 0.3);
  EXPECT_EQ(*profile.gender, "female");
  EXPECT_NEAR(*profile.gender_confidence, 0.5, 1e-12);
}

// Probabilities outside [0, 1] (a broken model output) are clamped, so they
// cannot drag the mean outside it.
TEST(AgeGenderProfile, ProbabilityIsClamped) {
  AgeGenderPersonProfile profile;
  profile.addEstimate(30.0, 7.0);
  EXPECT_EQ(*profile.gender, "male");
  EXPECT_DOUBLE_EQ(*profile.gender_confidence, 1.0);
  profile.addEstimate(30.0, -3.0);
  EXPECT_NEAR(*profile.gender_confidence, 0.5, 1e-12);
}

// A person re-estimated as the other gender flips once the old estimates
// leave the 5-entry window, as age does.
TEST(AgeGenderProfile, GenderFlipsAfterWindowTurnsOver) {
  AgeGenderPersonProfile profile;
  for (int i = 0; i < 5; ++i) {
    profile.addEstimate(30.0, 0.9);
  }
  EXPECT_EQ(*profile.gender, "male");

  for (int i = 0; i < 5; ++i) {
    profile.addEstimate(30.0, 0.1);
  }
  EXPECT_EQ(*profile.gender, "female");
  EXPECT_NEAR(*profile.gender_confidence, 0.9, 1e-12);
  EXPECT_EQ(profile.male_probability_history.size(), AgeGenderPersonProfile::kHistoryMaxLen);
}

//=============================================================================
// wantsEstimate
//=============================================================================

// Until the window is full, every chance (the node keeps them 0.5 s apart):
// behavior_controller needs several estimates soon after eye contact.
TEST(AgeGenderProfile, EstimatesUntilTheWindowIsFull) {
  AgeGenderPersonProfile profile;
  const auto now = std::chrono::steady_clock::now();
  EXPECT_TRUE(profile.wantsEstimate(now, 30.0));
  for (size_t i = 1; i < AgeGenderPersonProfile::kHistoryMaxLen; ++i) {
    profile.addEstimate(30.0, 0.9);
    EXPECT_TRUE(profile.wantsEstimate(profile.last_updated, 30.0)) << "after " << i;
  }
}

// Then only every re_estimate_interval_sec.
TEST(AgeGenderProfile, FullWindowWaitsForTheInterval) {
  AgeGenderPersonProfile profile;
  for (size_t i = 0; i < AgeGenderPersonProfile::kHistoryMaxLen; ++i) {
    profile.addEstimate(30.0, 0.9);
  }
  EXPECT_FALSE(profile.wantsEstimate(profile.last_updated + std::chrono::seconds(29), 30.0));
  EXPECT_TRUE(profile.wantsEstimate(profile.last_updated + std::chrono::seconds(31), 30.0));
}

//=============================================================================
// toMessage
//=============================================================================

TEST(AgeGenderProfileMessage, CarriesTheSmoothedProfile) {
  AgeGenderPersonProfile profile;
  profile.label_id = "12";
  profile.addEstimate(20.0, 0.8);
  profile.addEstimate(40.0, 0.6);
  const auto msg = profile.toMessage();
  EXPECT_EQ(msg.person_label_id, "12");
  EXPECT_FLOAT_EQ(msg.age, 30.0f);
  EXPECT_EQ(msg.gender, "male");
  EXPECT_FLOAT_EQ(msg.gender_confidence, 0.7f);
  EXPECT_EQ(msg.estimation_count, 2u);
}

// Never published, but defined: an unestimated profile gives zeros and an
// empty gender, not a guess.
TEST(AgeGenderProfileMessage, EmptyProfileHasNoGender) {
  AgeGenderPersonProfile profile;
  profile.label_id = "3";
  const auto msg = profile.toMessage();
  EXPECT_EQ(msg.person_label_id, "3");
  EXPECT_EQ(msg.gender, "");
  EXPECT_FLOAT_EQ(msg.gender_confidence, 0.0f);
  EXPECT_EQ(msg.estimation_count, 0u);
}

//=============================================================================
// EstimateLog
//=============================================================================

namespace
{

std::filesystem::path freshDirectory(const std::string & name)
{
  const auto dir = std::filesystem::temp_directory_path() /
    ("test_age_gender_" + name + "_" + std::to_string(::getpid()));
  std::filesystem::remove_all(dir);
  return dir;
}

std::vector<std::string> lines(const std::string & path)
{
  std::ifstream in(path);
  std::vector<std::string> out;
  for (std::string line; std::getline(in, line); ) {
    out.push_back(line);
  }
  return out;
}

}  // namespace

TEST(EstimateLog, CreatesTheDirectoryAndWritesTheHeader) {
  const auto dir = freshDirectory("header") / "nested";
  EstimateLog log;
  std::string error;
  ASSERT_TRUE(log.open(dir.string(), "20261221_203000", error)) << error;
  EXPECT_EQ(log.path(), (dir / "age_gender_20261221_203000.csv").string());
  const auto content = lines(log.path());
  ASSERT_EQ(content.size(), 1u);
  EXPECT_EQ(content[0], EstimateLog::kHeader);
  std::filesystem::remove_all(dir.parent_path());
}

// (a) Hand-built line: raw estimate first, then the smoothed profile, at the
// documented precision.
TEST(EstimateLog, WritesRawAndSmoothedEstimates) {
  const auto dir = freshDirectory("rows");
  EstimateLog log;
  std::string error;
  ASSERT_TRUE(log.open(dir.string(), "x", error)) << error;

  AgeGenderPersonProfile profile;
  profile.addEstimate(31.04, 0.25);
  MiVOLOONNX::Estimate raw;
  raw.age = 31.04;
  raw.male_probability = 0.25;
  log.write("2026-12-21T20:30:00.123", "7", 1.456, raw, profile);

  const auto content = lines(log.path());
  ASSERT_EQ(content.size(), 2u);
  EXPECT_EQ(content[1], "2026-12-21T20:30:00.123,7,1.46,31.0,0.250,31.0,female,0.750,1");
  std::filesystem::remove_all(dir);
}

// A second node start with the same stamp appends, without a second header.
TEST(EstimateLog, ReopeningAppends) {
  const auto dir = freshDirectory("append");
  AgeGenderPersonProfile profile;
  profile.addEstimate(30.0, 0.9);
  MiVOLOONNX::Estimate raw;
  std::string error;
  std::string path;
  for (int i = 0; i < 2; ++i) {
    EstimateLog log;
    ASSERT_TRUE(log.open(dir.string(), "same", error)) << error;
    log.write("t", "1", 0.0, raw, profile);
    path = log.path();
  }
  const auto content = lines(path);
  ASSERT_EQ(content.size(), 3u);
  EXPECT_EQ(content[0], EstimateLog::kHeader);
  std::filesystem::remove_all(dir);
}

// A comma in the label would shift every later column.
TEST(EstimateLog, CommaInLabelDoesNotShiftColumns) {
  const auto dir = freshDirectory("comma");
  EstimateLog log;
  std::string error;
  ASSERT_TRUE(log.open(dir.string(), "x", error)) << error;
  AgeGenderPersonProfile profile;
  profile.addEstimate(30.0, 0.9);
  log.write("t", "a,b", 0.0, MiVOLOONNX::Estimate{}, profile);
  const auto row = lines(log.path()).at(1);
  EXPECT_EQ(std::count(row.begin(), row.end(), ','), 8) << row;
  EXPECT_NE(row.find("a;b"), std::string::npos) << row;
  std::filesystem::remove_all(dir);
}

TEST(EstimateLog, UnwritableDirectoryFailsWithAReason) {
  const auto blocker = freshDirectory("blocked");
  std::ofstream(blocker.string()) << "a file, not a directory";
  EstimateLog log;
  std::string error;
  EXPECT_FALSE(log.open((blocker / "sub").string(), "x", error));
  EXPECT_FALSE(log.isOpen());
  EXPECT_FALSE(error.empty());
  // Writing to a log that never opened is a no-op, not a crash.
  log.write("t", "1", 0.0, MiVOLOONNX::Estimate{}, AgeGenderPersonProfile{});
  std::filesystem::remove(blocker);
}

// faceTriggersEstimate: who gets estimated

TEST(FaceTriggersEstimate, MutualGazeWithinRange) {
  AgeGenderDetectionConfig config;   // require_mutual_gaze true, max_depth_m 4
  EXPECT_TRUE(faceTriggersEstimate(true, 2.0, config));
  EXPECT_FALSE(faceTriggersEstimate(false, 2.0, config));   // not looking at Pepper
  EXPECT_FALSE(faceTriggersEstimate(true, 4.5, config));    // too far
  EXPECT_TRUE(faceTriggersEstimate(true, 0.0, config));     // depth unknown: allowed
}

TEST(FaceTriggersEstimate, WithoutMutualGazeForNavigation) {
  AgeGenderDetectionConfig config;
  config.require_mutual_gaze = false;
  EXPECT_TRUE(faceTriggersEstimate(false, 2.0, config));
  EXPECT_TRUE(faceTriggersEstimate(true, 2.0, config));
  EXPECT_FALSE(faceTriggersEstimate(false, 4.5, config));   // still only within range
}
