/* age_gender_detection_interface.h
 *
 * Lifecycle node for age/gender estimation of tracked persons exhibiting
 * mutual gaze: MiVOLOONNX (an ONNX Runtime wrapper around the MiVOLO
 * face+body age/gender classifier) and AgeGenderDetectionNode, which caches
 * recent /face_detection/data and /person_detection/data detections plus
 * the latest camera frame, and whenever a tracked person exhibits mutual
 * gaze within a configurable depth range, queues that person's track ID for
 * inference. A single worker thread runs MiVOLO on the cached face+body
 * crop, smooths each person's estimates (median age, mean gender
 * probability), publishes the result as dec_interfaces/AgeGender and, unless
 * turned off, logs every estimate to a CSV file, so the estimates can be
 * checked against what visitors report.
 *
 * The node's complete ROS2 interface (subscribers, publishers,
 * services, actions, parameters, and lifecycle transitions) is
 * documented in age_gender_detection_application.cpp.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Email: yohatad123@gmail.com
 * Date: July 29, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 * This software is provided 'as-is' for research and educational purposes
 * within the DEC project.
 */

#pragma once

#include <onnxruntime_cxx_api.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <dec_interfaces/msg/age_gender.hpp>
#include <dec_interfaces/msg/face_detection.hpp>
#include <dec_interfaces/msg/person_detection.hpp>
#include <opencv2/opencv.hpp>

/** @brief Tunable settings for the age/gender node (see the YAML config). */
struct AgeGenderDetectionConfig
{
  std::string mivolo_model_path;
  std::string device = "cuda";
  // Only the exported face+body (6-channel) MiVOLO model is currently
  // packaged; a face-only (3-channel) model would need its own ONNX
  // export before this flag does anything.
  bool face_only = false;
  bool verbose_mode = false;
  std::string face_topic = "/face_detection/data";
  std::string person_topic = "/person_detection/data";
  std::string image_topic = "/camera/color/image_raw_custom";
  // Subscribe to image_topic + "/compressed" (sensor_msgs/CompressedImage).
  bool use_compressed = false;
  std::string output_topic = "/face_detection/age_gender_results";
  double max_cache_age_sec = 2.0;
  double min_estimate_interval_sec = 0.5;
  double re_estimate_interval_sec = 30.0;
  std::string person_class_name = "person";
  double max_depth_m = 4.0;
  // Estimate only people looking at Pepper (mutual gaze). false: anyone whose
  // face is seen within max_depth_m, which social navigation needs to know
  // who is older among the people Pepper drives past.
  bool require_mutual_gaze = true;
  // Directory of the estimate log (see EstimateLog); empty turns it off.
  std::string estimate_log_directory = "~/.ros/age_gender";
};

// Declares and reads this node's ROS2 parameters (see param_loader.h),
// falling back to the AgeGenderDetectionConfig defaults above for any
// parameter not set by the launch file's YAML.
AgeGenderDetectionConfig loadAgeGenderConfiguration(rclcpp_lifecycle::LifecycleNode * node);

/**
 * Whether a face seen at depth (m; 0 or less = unknown, allowed) may trigger
 * an estimate: within max_depth_m, and looking at Pepper unless
 * require_mutual_gaze is false.
 */
bool faceTriggersEstimate(
  bool mutual_gaze, double depth, const AgeGenderDetectionConfig & config);

//=============================================================================
// MiVOLOONNX
//
// Thin wrapper around the MiVOLO face+body age/gender ONNX model (exported
// from the original MiVOLO TorchScript checkpoint). Input is a single
// 6-channel [1, 6, 224, 224] tensor: face crop channels 0-2, body crop
// channels 3-5, each letterboxed to 224x224 and ImageNet-normalized. Output
// is [1, 3]: (gender_male_logit, gender_female_logit, age_normalized).
//=============================================================================

/**
 * @class MiVOLOONNX
 * @brief ONNX Runtime wrapper around the MiVOLO face+body age/gender model.
 *
 * Input is a single 6-channel [1, 6, 224, 224] tensor (face crop in channels
 * 0-2, body crop in channels 3-5, each letterboxed and ImageNet-normalized);
 * output is [1, 3]: (gender_male_logit, gender_female_logit, age_normalized).
 */
class MiVOLOONNX
{
public:
  /** @brief One age/gender estimate returned by the model. */
  struct Estimate
  {
    double age = 0.0;
    double male_probability = 0.5;   // softmax of the two gender logits
  };

  MiVOLOONNX(const std::string & model_path, bool use_cuda);

  // face_crop and body_crop must both be non-empty BGR images (the
  // packaged model requires face+body). Returns std::nullopt on invalid
  // input.
  std::optional<Estimate> predict(const cv::Mat & face_crop, const cv::Mat & body_crop);

  /// Whether the session runs on CUDA; if not, why CUDA was given up.
  bool usesCuda() const {return cuda_enabled_;}
  const std::string & cudaError() const {return cuda_error_;}

private:
  // Letterbox-resizes `crop` to kInputSize^2, normalizes, and writes 3
  // planes of CHW float32 into dst. Writes zeros if crop is empty.
  void writeCropPlanes(const cv::Mat & crop, float * dst) const;

  static constexpr int kInputSize = 224;

  bool cuda_enabled_ = false;
  std::string cuda_error_;
  std::unique_ptr<Ort::Env> ort_env_;
  std::unique_ptr<Ort::Session> session_;
  std::vector<std::string> input_names_;
  std::vector<std::string> output_names_;

  cv::Scalar mean_{0.485, 0.456, 0.406};
  cv::Scalar std_{0.229, 0.224, 0.225};

  // Age decoding parameters (see MiVOLOInference in age_gender_detection.py).
  double min_age_ = 0.0;
  double max_age_ = 95.0;
  double avg_age_ = 48.0;
};

//=============================================================================
// Data structures
//=============================================================================

/**
 * @brief Snapshot of a face or person detection, cached for later crop extraction.
 */
struct AgeGenderBoundingBox
{
  double x1 = 0.0, y1 = 0.0, x2 = 0.0, y2 = 0.0;
  double depth = 0.0;          // metres (z of centroid), 0.0 if unavailable
  bool mutual_gaze = false;    // only meaningful for face detections
  std::chrono::steady_clock::time_point timestamp;

  static AgeGenderBoundingBox fromCentroid(
    const geometry_msgs::msg::Point & centroid, float width, float height,
    bool mutual_gaze = false);
};

/**
 * @brief Stores age/gender estimates with temporal smoothing over the last 5
 *        estimates: the median age, and the mean probability that the person
 *        is male, from which gender and gender_confidence follow.
 */
struct AgeGenderPersonProfile
{
  static constexpr size_t kHistoryMaxLen = 5;

  std::string label_id;

  std::deque<double> age_history;
  std::deque<double> male_probability_history;

  std::optional<double> age;
  std::optional<std::string> gender;
  std::optional<double> gender_confidence;

  std::chrono::steady_clock::time_point last_updated{std::chrono::steady_clock::now()};
  int estimation_count = 0;
  bool has_valid_estimate = false;

  /// male_probability is clamped to [0, 1]. A mean of exactly 0.5 gives
  /// "female", as before.
  void addEstimate(double age_val, double male_probability);

  /// The smoothed profile as a message; the caller sets the header.
  dec_interfaces::msg::AgeGender toMessage() const;

  /// Whether to estimate again: always until the window holds
  /// kHistoryMaxLen estimates (the node spaces them min_estimate_interval_sec
  /// apart), so behavior_controller has several within seconds of eye
  /// contact; after that every re_estimate_interval_sec.
  bool wantsEstimate(
    std::chrono::steady_clock::time_point now, double re_estimate_interval_sec) const;
};

/**
 * @brief Estimate log: one CSV line per age/gender estimate.
 *
 * Records the raw estimate next to the smoothed profile, so the estimates can
 * be compared with what visitors report. Numbers only: no images, no names.
 */
class EstimateLog
{
public:
  static constexpr const char * kHeader =
    "time,person_label_id,depth_m,age,male_probability,"
    "smoothed_age,smoothed_gender,gender_confidence,estimation_count";

  /// Create directory (a leading ~ is the home directory) and open
  /// age_gender_<stamp>.csv in it, stamp being e.g. 20261221_203000.
  /// False, with the reason in error, if that fails.
  bool open(const std::string & directory, const std::string & stamp, std::string & error);

  bool isOpen() const {return file_.is_open();}
  const std::string & path() const {return path_;}

  /// Append one estimate; flushed at once, so a crash loses nothing.
  void write(
    const std::string & time, const std::string & label_id, double depth_m,
    const MiVOLOONNX::Estimate & raw, const AgeGenderPersonProfile & smoothed);

private:
  std::ofstream file_;
  std::string path_;
};

//=============================================================================
// AgeGenderDetectionNode
//=============================================================================

/**
 * @class AgeGenderDetectionNode
 * @brief ROS2 lifecycle node estimating age and gender of engaged visitors.
 *
 * Caches recent face/person detections and camera frames, queues a track ID
 * for inference whenever that person shows mutual gaze within range, and
 * publishes the smoothed per-person profile as dec_interfaces/AgeGender.
 */
class AgeGenderDetectionNode : public rclcpp_lifecycle::LifecycleNode
{
public:
  using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

  explicit AgeGenderDetectionNode(const std::string & node_name = "age_gender_detection");
  ~AgeGenderDetectionNode() override;

  /** @brief Load the MiVOLO ONNX model and reset the detection caches. */
  CallbackReturn on_configure(const rclcpp_lifecycle::State & state) override;

  /** @brief Create the publisher and subscriptions and start the estimation
   *         worker thread and the cleanup timers. */
  CallbackReturn on_activate(const rclcpp_lifecycle::State & state) override;

  /** @brief Destroy the subscriptions and stop and join the worker thread. */
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State & state) override;

  /** @brief Release the ONNX session and clear the caches. */
  CallbackReturn on_cleanup(const rclcpp_lifecycle::State & state) override;

  /** @brief Log that the node is shutting down. */
  CallbackReturn on_shutdown(const rclcpp_lifecycle::State & state) override;

  /** @brief Stop the estimation worker thread before the process exits. */
  void cleanup();

private:
  void imageCallback(const sensor_msgs::msg::Image::ConstSharedPtr & msg);
  void compressedImageCallback(const sensor_msgs::msg::CompressedImage::ConstSharedPtr & msg);
  void storeImage(const cv::Mat & image);
  void personCallback(const dec_interfaces::msg::PersonDetection::ConstSharedPtr & msg);
  void faceCallback(const dec_interfaces::msg::FaceDetection::ConstSharedPtr & msg);

  void cleanupStaleData();
  void debugStatus();

  void scheduleEstimation(const std::string & label_id);
  void estimationWorker();
  void estimateForPerson(const std::string & label_id);

  std::optional<cv::Mat> extractCrop(
    const cv::Mat & image,
    const AgeGenderBoundingBox & bbox) const;

  AgeGenderDetectionConfig config_;
  std::unique_ptr<MiVOLOONNX> mivolo_;

  // Detection caches and per-person profiles, guarded by data_mutex_.
  std::mutex data_mutex_;
  std::unordered_map<std::string, AgeGenderBoundingBox> recent_persons_;
  std::unordered_map<std::string, AgeGenderBoundingBox> recent_faces_;
  std::unordered_map<std::string, AgeGenderPersonProfile> person_profiles_;
  std::set<std::string> known_label_ids_;

  // Latest camera frame, guarded by image_mutex_.
  std::mutex image_mutex_;
  cv::Mat latest_image_;
  std::chrono::steady_clock::time_point image_timestamp_;
  bool has_image_ = false;

  // Single worker thread with a dedup'd queue (mirrors the Python node's
  // Queue + pending-set pattern, avoiding unbounded thread creation).
  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::queue<std::string> estimation_queue_;
  std::set<std::string> pending_estimates_;
  std::thread worker_thread_;
  std::atomic<bool> running_{false};

  rclcpp::Subscription<dec_interfaces::msg::PersonDetection>::SharedPtr person_sub_;
  rclcpp::Subscription<dec_interfaces::msg::FaceDetection>::SharedPtr face_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr compressed_image_sub_;
  rclcpp_lifecycle::LifecyclePublisher<dec_interfaces::msg::AgeGender>::SharedPtr result_pub_;

  EstimateLog estimate_log_;   // only written from the worker thread

  rclcpp::TimerBase::SharedPtr cleanup_timer_;
  rclcpp::TimerBase::SharedPtr debug_timer_;
};
