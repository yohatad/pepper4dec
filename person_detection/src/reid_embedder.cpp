/* reid_embedder.cpp
 *
 * Implements ReidEmbedder (see reid_embedder.h).
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Date: December 21, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 */

#include "person_detection/reid_embedder.h"

#include <dec_common/onnx_session.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>

namespace person_detection
{

namespace
{
// ImageNet statistics, as OSNet was trained with (torchreid defaults).
constexpr std::array<float, 3> kMean = {0.485f, 0.456f, 0.406f};
constexpr std::array<float, 3> kStd = {0.229f, 0.224f, 0.225f};
}  // namespace

bool ReidEmbedder::load(const std::string & model_path, bool try_cuda, std::string & error)
{
  error.clear();
  reset();
  if (!std::filesystem::exists(model_path)) {
    error = "model file not found: " + model_path;
    return false;
  }
  try {
    env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "person_reid");
    std::string cuda_error;
    session_ = dec_common::createSession(*env_, model_path, try_cuda, cuda_enabled_, cuda_error);
    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_->GetInputNameAllocated(0, allocator).get();
    output_name_ = session_->GetOutputNameAllocated(0, allocator).get();
    // Warm-up: the first runs allocate and tune, which would stall the first
    // frames of a tour.
    cv::Mat blank(kInputHeight, kInputWidth, CV_8UC3, cv::Scalar(0, 0, 0));
    for (int round = 0; round < 3; ++round) {
      embed(blank, {cv::Rect(0, 0, kInputWidth, kInputHeight)});
    }
    return true;
  } catch (const std::exception & e) {
    session_.reset();
    error = e.what();
    return false;
  }
}

void ReidEmbedder::preprocess(const cv::Mat & bgr, const cv::Rect & box, float * dst)
{
  cv::Mat crop;
  cv::resize(bgr(box), crop, cv::Size(kInputWidth, kInputHeight), 0, 0, cv::INTER_LINEAR);
  const std::size_t plane = static_cast<std::size_t>(kInputWidth) * kInputHeight;
  for (int y = 0; y < kInputHeight; ++y) {
    const cv::Vec3b * row = crop.ptr<cv::Vec3b>(y);
    for (int x = 0; x < kInputWidth; ++x) {
      const std::size_t i = static_cast<std::size_t>(y) * kInputWidth + x;
      for (int c = 0; c < 3; ++c) {
        // BGR in, RGB out.
        const float value = row[x][2 - c] / 255.0f;
        dst[c * plane + i] = (value - kMean[c]) / kStd[c];
      }
    }
  }
}

void ReidEmbedder::l2Normalise(std::vector<float> & v)
{
  double sum = 0.0;
  for (float x : v) {
    sum += static_cast<double>(x) * x;
  }
  if (sum <= 0.0) {return;}
  const float scale = static_cast<float>(1.0 / std::sqrt(sum));
  for (float & x : v) {
    x *= scale;
  }
}

std::vector<std::vector<float>> ReidEmbedder::embed(
  const cv::Mat & bgr, const std::vector<cv::Rect> & boxes)
{
  std::vector<std::vector<float>> result(boxes.size());
  if (!session_ || bgr.empty()) {return result;}

  const cv::Rect image(0, 0, bgr.cols, bgr.rows);
  std::vector<std::size_t> used;
  std::vector<cv::Rect> clipped;
  for (std::size_t i = 0; i < boxes.size(); ++i) {
    const cv::Rect box = boxes[i] & image;
    if (box.width > 1 && box.height > 1) {
      used.push_back(i);
      clipped.push_back(box);
    }
  }
  if (used.empty()) {return result;}

  const std::size_t per_crop = 3u * kInputWidth * kInputHeight;
  const char * in_names[] = {input_name_.c_str()};
  const char * out_names[] = {output_name_.c_str()};
  Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  // Every run has exactly kMaxBatch crops, padded with zeros. On CUDA a run
  // with a new batch size took about 100 ms instead of 5 ms, again and again
  // when the number of people changed from frame to frame (bag replay,
  // 2026-12-21), even after warming every size up; one fixed shape avoids it.
  for (std::size_t start = 0; start < clipped.size(); start += kMaxBatch) {
    const std::size_t n = std::min<std::size_t>(kMaxBatch, clipped.size() - start);
    std::vector<float> input(per_crop * kMaxBatch, 0.0f);
    for (std::size_t k = 0; k < n; ++k) {
      preprocess(bgr, clipped[start + k], input.data() + k * per_crop);
    }
    const std::array<int64_t, 4> shape = {kMaxBatch, 3, kInputHeight, kInputWidth};
    Ort::Value tensor = Ort::Value::CreateTensor<float>(
      memory, input.data(), input.size(), shape.data(), shape.size());
    auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, &tensor, 1, out_names, 1);

    const auto out_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    const std::size_t dim = static_cast<std::size_t>(out_shape.back());
    const float * data = outputs[0].GetTensorData<float>();
    for (std::size_t k = 0; k < n; ++k) {
      std::vector<float> v(data + k * dim, data + (k + 1) * dim);
      l2Normalise(v);
      result[used[start + k]] = std::move(v);
    }
  }
  return result;
}

}  // namespace person_detection
