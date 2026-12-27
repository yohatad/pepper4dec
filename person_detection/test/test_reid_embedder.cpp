/* test_reid_embedder.cpp
 *
 * Unit tests for ReidEmbedder: the network input it builds from a crop
 * (size, colour order, normalisation), L2 normalisation, and, when the ONNX
 * model is present (models/person_reid_osnet_x1_0_msmt17.onnx, see
 * MODELS.md), the embeddings themselves. The model tests skip without it.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Date: December 21, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 */

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include "person_detection/identity_gallery.h"
#include "person_detection/reid_embedder.h"

using person_detection::IdentityGallery;
using person_detection::ReidEmbedder;

namespace
{

constexpr std::size_t kPlane =
  static_cast<std::size_t>(ReidEmbedder::kInputWidth) * ReidEmbedder::kInputHeight;

double norm(const std::vector<float> & v)
{
  double sum = 0.0;
  for (float x : v) {
    sum += static_cast<double>(x) * x;
  }
  return std::sqrt(sum);
}

// A synthetic "person": coloured shirt over darker trousers, with stripes,
// so crops have structure for the network to describe.
cv::Mat figure(const cv::Scalar & shirt, const cv::Scalar & trousers, int stripes)
{
  cv::Mat img(240, 320, CV_8UC3, cv::Scalar(200, 200, 200));
  cv::rectangle(img, cv::Rect(120, 30, 80, 90), shirt, cv::FILLED);
  cv::rectangle(img, cv::Rect(125, 120, 70, 100), trousers, cv::FILLED);
  for (int i = 0; i < stripes; ++i) {
    cv::line(img, {120, 40 + i * 12}, {200, 40 + i * 12}, cv::Scalar(255, 255, 255), 2);
  }
  return img;
}

}  // namespace

TEST(ReidEmbedder, InputIsRgbAndImageNetNormalised) {
  // BGR (10, 128, 250): red 250, green 128, blue 10.
  cv::Mat img(300, 200, CV_8UC3, cv::Scalar(10, 128, 250));
  std::vector<float> input(3 * kPlane);
  ReidEmbedder::preprocess(img, cv::Rect(20, 30, 60, 120), input.data());
  EXPECT_NEAR(input[0], (250 / 255.0 - 0.485) / 0.229, 1e-4);           // R plane
  EXPECT_NEAR(input[kPlane], (128 / 255.0 - 0.456) / 0.224, 1e-4);      // G plane
  EXPECT_NEAR(input[2 * kPlane], (10 / 255.0 - 0.406) / 0.225, 1e-4);   // B plane
}

TEST(ReidEmbedder, OnlyTheBoxIsUsed) {
  cv::Mat img(200, 200, CV_8UC3, cv::Scalar(0, 0, 0));
  cv::rectangle(img, cv::Rect(100, 0, 100, 200), cv::Scalar(255, 255, 255), cv::FILLED);
  std::vector<float> input(3 * kPlane);
  ReidEmbedder::preprocess(img, cv::Rect(100, 0, 100, 200), input.data());  // white half
  for (std::size_t i = 0; i < kPlane; i += 997) {
    EXPECT_NEAR(input[i], (1.0 - 0.485) / 0.229, 1e-4);
  }
}

TEST(ReidEmbedder, L2NormaliseMakesUnitLength) {
  std::vector<float> v = {3.0f, 4.0f};
  ReidEmbedder::l2Normalise(v);
  EXPECT_NEAR(v[0], 0.6f, 1e-6);
  EXPECT_NEAR(v[1], 0.8f, 1e-6);
  std::vector<float> zero = {0.0f, 0.0f};
  ReidEmbedder::l2Normalise(zero);  // left alone, no division by zero
  EXPECT_EQ(zero[0], 0.0f);
}

TEST(ReidEmbedder, WithoutAModelEmbeddingsAreEmpty) {
  ReidEmbedder embedder;
  std::string error;
  EXPECT_FALSE(embedder.load("/nonexistent/model.onnx", false, error));
  EXPECT_FALSE(error.empty());
  auto out = embedder.embed(cv::Mat(100, 100, CV_8UC3), {cv::Rect(0, 0, 50, 90)});
  ASSERT_EQ(out.size(), 1u);
  EXPECT_TRUE(out[0].empty());
}

class ReidModel : public ::testing::Test
{
protected:
  void SetUp() override
  {
    if (!std::filesystem::exists(REID_MODEL_PATH)) {
      GTEST_SKIP() << "no re-ID model at " << REID_MODEL_PATH;
    }
    std::string error;
    ASSERT_TRUE(embedder_.load(REID_MODEL_PATH, false, error)) << error;
  }
  ReidEmbedder embedder_;
};

TEST_F(ReidModel, EmbeddingsAreUnitLengthAndRepeatable) {
  cv::Mat img = figure(cv::Scalar(0, 0, 200), cv::Scalar(60, 40, 20), 3);
  const cv::Rect box(110, 20, 100, 210);
  auto a = embedder_.embed(img, {box});
  auto b = embedder_.embed(img, {box});
  ASSERT_EQ(a.size(), 1u);
  ASSERT_FALSE(a[0].empty());
  EXPECT_NEAR(norm(a[0]), 1.0, 1e-4);
  EXPECT_NEAR(IdentityGallery::similarity(a[0], b[0]), 1.0, 1e-4);
}

// Batching must not change the result: crops are embedded together per frame.
TEST_F(ReidModel, BatchedAndSingleCropsAgree) {
  cv::Mat img = figure(cv::Scalar(0, 0, 200), cv::Scalar(60, 40, 20), 3);
  const cv::Rect person(110, 20, 100, 210);
  const cv::Rect background(0, 0, 100, 200);
  auto both = embedder_.embed(img, {person, background, cv::Rect(500, 500, 10, 10)});
  auto alone = embedder_.embed(img, {person});
  ASSERT_EQ(both.size(), 3u);
  EXPECT_TRUE(both[2].empty());  // entirely outside the image
  EXPECT_NEAR(IdentityGallery::similarity(both[0], alone[0]), 1.0, 1e-3);
}

// Not a test of re-ID accuracy (synthetic figures are not people), only that
// a slightly shifted crop of the same figure stays closer than a different one.
TEST_F(ReidModel, TheSameFigureIsCloserThanADifferentOne) {
  cv::Mat red = figure(cv::Scalar(0, 0, 200), cv::Scalar(60, 40, 20), 3);
  cv::Mat green = figure(cv::Scalar(0, 180, 0), cv::Scalar(200, 200, 230), 0);
  auto a = embedder_.embed(red, {cv::Rect(110, 20, 100, 210)});
  auto b = embedder_.embed(red, {cv::Rect(114, 24, 98, 206)});
  auto c = embedder_.embed(green, {cv::Rect(110, 20, 100, 210)});
  EXPECT_GT(
    IdentityGallery::similarity(a[0], b[0]),
    IdentityGallery::similarity(a[0], c[0]));
}

// More crops than one network run takes are split into several runs.
TEST_F(ReidModel, MoreThanOneBatchOfCropsMatchesSingleCrops) {
  cv::Mat img = figure(cv::Scalar(0, 0, 200), cv::Scalar(60, 40, 20), 3);
  std::vector<cv::Rect> boxes;
  for (int k = 0; k < ReidEmbedder::kMaxBatch + 2; ++k) {
    boxes.emplace_back(100 + 4 * k, 15 + 2 * k, 100, 205);
  }
  auto all = embedder_.embed(img, boxes);
  ASSERT_EQ(all.size(), boxes.size());
  for (std::size_t k = 0; k < boxes.size(); ++k) {
    auto alone = embedder_.embed(img, {boxes[k]});
    EXPECT_NEAR(IdentityGallery::similarity(all[k], alone[0]), 1.0, 1e-3) << "crop " << k;
  }
}
