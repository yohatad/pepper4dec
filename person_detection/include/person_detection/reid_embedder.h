/* reid_embedder.h
 *
 * Person re-identification embeddings from an ONNX model (OSNet, trained on
 * MSMT17; see MODELS.md). Each person crop becomes a 512-value vector,
 * L2-normalised, that depends mostly on clothing and build: two crops of the
 * same person, even from different sides, give similar vectors (cosine
 * similarity near 1), different people give lower ones. IdentityGallery uses
 * them to recognise a person who comes back into view.
 *
 * Input: N x 3 x 256 x 128 (height x width), RGB, ImageNet mean/std
 * normalisation. Output: N x D features.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Date: December 21, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 */

#pragma once

#include <onnxruntime_cxx_api.h>

#include <memory>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

namespace person_detection
{

class ReidEmbedder
{
public:
  static constexpr int kInputWidth = 128;
  static constexpr int kInputHeight = 256;
  // Crops per network run, always (padded); larger requests are split.
  static constexpr int kMaxBatch = 4;

  /**
   * @brief Load the ONNX model (GPU if available, else CPU).
   * @return false, with @p error set, if the model cannot be loaded.
   */
  bool load(const std::string & model_path, bool try_cuda, std::string & error);

  bool loaded() const {return session_ != nullptr;}

  /// Release the model (the session before the environment it belongs to).
  void reset()
  {
    session_.reset();
    env_.reset();
    cuda_enabled_ = false;
  }
  bool usingCuda() const {return cuda_enabled_;}

  /**
   * @brief One L2-normalised embedding per box (boxes are clipped to the
   *        image; an empty box gives an empty vector).
   */
  std::vector<std::vector<float>> embed(const cv::Mat & bgr, const std::vector<cv::Rect> & boxes);

  /// Write the crop's network input (3 x 256 x 128, CHW) to @p dst.
  static void preprocess(const cv::Mat & bgr, const cv::Rect & box, float * dst);

  /// Scale @p v to unit length (left unchanged if it is all zeros).
  static void l2Normalise(std::vector<float> & v);

private:
  std::unique_ptr<Ort::Env> env_;
  std::unique_ptr<Ort::Session> session_;
  std::string input_name_;
  std::string output_name_;
  bool cuda_enabled_ = false;
};

}  // namespace person_detection
