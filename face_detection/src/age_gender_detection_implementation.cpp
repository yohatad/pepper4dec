/* age_gender_detection_implementation.cpp
 *
 * Implements MiVOLOONNX (the MiVOLO age/gender ONNX wrapper) and
 * AgeGenderDetectionNode (caching, mutual-gaze-triggered estimation worker,
 * temporal smoothing, publishing) and EstimateLog (the estimate CSV). See age_gender_detection_interface.h
 * for the full subscriber/publisher/parameter reference and the lifecycle
 * state-machine diagram.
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

#include "face_detection/age_gender_detection_interface.h"

#include <dec_common/onnx_session.h>
#include <cv_bridge/cv_bridge.h>
#include <dec_common/param_loader.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <thread>

#include <ament_index_cpp/get_package_share_directory.hpp>

namespace
{

// A leading ~ is the home directory, as in the YAML default.
std::string expandHome(const std::string & path)
{
  if (path.empty() || path[0] != '~') {return path;}
  const char * home = std::getenv("HOME");
  return std::string(home ? home : "") + path.substr(1);
}

// Local wall-clock time, strftime format plus milliseconds when with_ms.
std::string localTime(const char * format, bool with_ms)
{
  const auto now = std::chrono::system_clock::now();
  const std::time_t t = std::chrono::system_clock::to_time_t(now);
  std::tm tm{};
  localtime_r(&t, &tm);
  std::ostringstream out;
  out << std::put_time(&tm, format);
  if (with_ms) {
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      now.time_since_epoch()).count() % 1000;
    out << '.' << std::setw(3) << std::setfill('0') << ms;
  }
  return out.str();
}

}  // namespace

AgeGenderDetectionConfig loadAgeGenderConfiguration(rclcpp_lifecycle::LifecycleNode * node)
{
  AgeGenderDetectionConfig config;

  std::string default_model_path;
  try {
    default_model_path =
      ament_index_cpp::get_package_share_directory("face_detection") +
      "/models/face_detection_mivolo_agegender.onnx";
  } catch (const std::exception &) {
    default_model_path = "";
  }

  config.mivolo_model_path = dec_common::declareAndGetParameter(
    node, "mivolo_model_path",
    default_model_path);
  config.device = dec_common::declareAndGetParameter(node, "device", config.device);
  config.face_only = dec_common::declareAndGetParameter(node, "face_only", config.face_only);
  config.verbose_mode =
    dec_common::declareAndGetParameter(node, "verbose_mode", config.verbose_mode);
  config.face_topic = dec_common::declareAndGetParameter(node, "face_topic", config.face_topic);
  config.person_topic =
    dec_common::declareAndGetParameter(node, "person_topic", config.person_topic);
  config.image_topic = dec_common::declareAndGetParameter(node, "image_topic", config.image_topic);
  config.use_compressed =
    dec_common::declareAndGetParameter(node, "use_compressed", config.use_compressed);
  config.output_topic =
    dec_common::declareAndGetParameter(node, "output_topic", config.output_topic);
  config.max_cache_age_sec =
    dec_common::declareAndGetParameter(node, "max_cache_age_sec", config.max_cache_age_sec);
  config.min_estimate_interval_sec =
    dec_common::declareAndGetParameter(
    node, "min_estimate_interval_sec",
    config.min_estimate_interval_sec);
  config.re_estimate_interval_sec =
    dec_common::declareAndGetParameter(
    node, "re_estimate_interval_sec",
    config.re_estimate_interval_sec);
  config.person_class_name =
    dec_common::declareAndGetParameter(node, "person_class_name", config.person_class_name);
  config.max_depth_m = dec_common::declareAndGetParameter(node, "max_depth_m", config.max_depth_m);
  config.require_mutual_gaze = dec_common::declareAndGetParameter(
    node, "require_mutual_gaze", config.require_mutual_gaze);
  config.estimate_log_directory = dec_common::declareAndGetParameter(
    node, "estimate_log_directory", config.estimate_log_directory);
  return config;
}

bool faceTriggersEstimate(
  bool mutual_gaze, double depth, const AgeGenderDetectionConfig & config)
{
  // Unknown depth (Pepper's camera has none) is allowed.
  const bool depth_ok = depth <= 0.0 || depth < config.max_depth_m;
  return depth_ok && (mutual_gaze || !config.require_mutual_gaze);
}

// ── AgeGenderBoundingBox ─────────────────────────────────────────────────────

AgeGenderBoundingBox AgeGenderBoundingBox::fromCentroid(
  const geometry_msgs::msg::Point & centroid, float width,
  float height, bool mutual_gaze)
{
  AgeGenderBoundingBox bbox;
  bbox.x1 = centroid.x - width / 2.0;
  bbox.y1 = centroid.y - height / 2.0;
  bbox.x2 = centroid.x + width / 2.0;
  bbox.y2 = centroid.y + height / 2.0;
  bbox.depth = centroid.z;
  bbox.mutual_gaze = mutual_gaze;
  bbox.timestamp = std::chrono::steady_clock::now();
  return bbox;
}

// ── AgeGenderPersonProfile ───────────────────────────────────────────────────

void AgeGenderPersonProfile::addEstimate(double age_val, double male_probability)
{
  if (age_history.size() >= kHistoryMaxLen) {age_history.pop_front();}
  age_history.push_back(age_val);
  if (male_probability_history.size() >= kHistoryMaxLen) {
    male_probability_history.pop_front();
  }
  male_probability_history.push_back(std::clamp(male_probability, 0.0, 1.0));

  estimation_count++;
  last_updated = std::chrono::steady_clock::now();
  has_valid_estimate = true;

  std::vector<double> sorted_ages(age_history.begin(), age_history.end());
  std::sort(sorted_ages.begin(), sorted_ages.end());
  size_t n = sorted_ages.size();
  age = (n % 2 == 1) ? sorted_ages[n / 2] : (sorted_ages[n / 2 - 1] + sorted_ages[n / 2]) / 2.0;

  // The mean probability, not a vote: five frames at 0.51 stay at 0.51.
  double sum = 0.0;
  for (double p : male_probability_history) {
    sum += p;
  }
  const double mean_male = sum / static_cast<double>(male_probability_history.size());
  if (mean_male > 0.5) {
    gender = "male";
    gender_confidence = mean_male;
  } else {
    gender = "female";
    gender_confidence = 1.0 - mean_male;
  }
}

bool AgeGenderPersonProfile::wantsEstimate(
  std::chrono::steady_clock::time_point now, double re_estimate_interval_sec) const
{
  if (age_history.size() < kHistoryMaxLen) {return true;}
  double elapsed = std::chrono::duration<double>(now - last_updated).count();
  return elapsed > re_estimate_interval_sec;
}

dec_interfaces::msg::AgeGender AgeGenderPersonProfile::toMessage() const
{
  dec_interfaces::msg::AgeGender msg;
  msg.person_label_id = label_id;
  msg.age = static_cast<float>(age.value_or(0.0));
  msg.gender = gender.value_or("");
  msg.gender_confidence = static_cast<float>(gender_confidence.value_or(0.0));
  msg.estimation_count = static_cast<uint32_t>(estimation_count);
  return msg;
}

// ── EstimateLog ──────────────────────────────────────────────────────────────

bool EstimateLog::open(
  const std::string & directory, const std::string & stamp,
  std::string & error)
{
  if (file_.is_open()) {file_.close();}
  path_.clear();
  const std::filesystem::path dir(expandHome(directory));
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    error = "cannot create " + dir.string() + ": " + ec.message();
    return false;
  }
  const std::filesystem::path file = dir / ("age_gender_" + stamp + ".csv");
  const bool is_new = !std::filesystem::exists(file);
  file_.open(file, std::ios::app);
  if (!file_.is_open()) {
    error = "cannot open " + file.string();
    return false;
  }
  if (is_new) {file_ << kHeader << '\n' << std::flush;}
  path_ = file.string();
  return true;
}

void EstimateLog::write(
  const std::string & time, const std::string & label_id, double depth_m,
  const MiVOLOONNX::Estimate & raw, const AgeGenderPersonProfile & smoothed)
{
  if (!file_.is_open()) {return;}
  char line[256];
  std::snprintf(
    line, sizeof(line), ",%.2f,%.1f,%.3f,%.1f,%s,%.3f,%d", depth_m, raw.age,
    raw.male_probability, smoothed.age.value_or(0.0),
    smoothed.gender.value_or("").c_str(), smoothed.gender_confidence.value_or(0.0),
    smoothed.estimation_count);
  // label_id comes from the tracker (digits), but a comma would shift columns.
  std::string id = label_id;
  std::replace(id.begin(), id.end(), ',', ';');
  file_ << time << ',' << id << line << '\n' << std::flush;
}

// ── MiVOLOONNX ───────────────────────────────────────────────────────────────

MiVOLOONNX::MiVOLOONNX(const std::string & model_path, bool use_cuda)
{
  ort_env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_ERROR, "age_gender_detection_mivolo");
  // Falls back to CPU if CUDA cannot run; the caller logs provider status.
  session_ = dec_common::createSession(*ort_env_, model_path, use_cuda, cuda_enabled_, cuda_error_);

  Ort::AllocatorWithDefaultOptions allocator;
  for (size_t i = 0; i < session_->GetInputCount(); ++i) {
    input_names_.emplace_back(session_->GetInputNameAllocated(i, allocator).get());
  }
  for (size_t i = 0; i < session_->GetOutputCount(); ++i) {
    output_names_.emplace_back(session_->GetOutputNameAllocated(i, allocator).get());
  }

  // Warmup run (6-channel face+body input) to load model weights into memory.
  std::vector<float> dummy(static_cast<size_t>(6 * kInputSize * kInputSize), 0.0f);
  std::array<int64_t, 4> shape = {1, 6, kInputSize, kInputSize};
  Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input_tensor =
    Ort::Value::CreateTensor<float>(
    mem_info, dummy.data(), dummy.size(), shape.data(),
    shape.size());
  std::vector<const char *> in_ptrs;
  for (auto & n : input_names_) {
    in_ptrs.push_back(n.c_str());
  }
  std::vector<const char *> out_ptrs;
  for (auto & n : output_names_) {
    out_ptrs.push_back(n.c_str());
  }
  session_->Run(
    Ort::RunOptions{nullptr}, in_ptrs.data(), &input_tensor, 1,
    out_ptrs.data(), out_ptrs.size());
}

void MiVOLOONNX::writeCropPlanes(const cv::Mat & crop, float * dst) const
{
  size_t plane = static_cast<size_t>(kInputSize) * kInputSize;
  if (crop.empty()) {
    std::fill(dst, dst + 3 * plane, 0.0f);
    return;
  }

  // class_letterbox: resize maintaining aspect ratio, pad with black to
  // kInputSize x kInputSize (see class_letterbox in age_gender_detection.py).
  cv::Mat letterboxed;
  if (crop.rows == kInputSize && crop.cols == kInputSize) {
    letterboxed = crop;
  } else {
    double r = std::min(
      static_cast<double>(kInputSize) / crop.rows,
      static_cast<double>(kInputSize) / crop.cols);
    int new_unpad_w = static_cast<int>(std::lround(crop.cols * r));
    int new_unpad_h = static_cast<int>(std::lround(crop.rows * r));
    double dw = (kInputSize - new_unpad_w) / 2.0;
    double dh = (kInputSize - new_unpad_h) / 2.0;

    cv::Mat resized;
    cv::resize(crop, resized, cv::Size(new_unpad_w, new_unpad_h), 0, 0, cv::INTER_LINEAR);

    int top = static_cast<int>(std::lround(dh - 0.1));
    int bottom = static_cast<int>(std::lround(dh + 0.1));
    int left = static_cast<int>(std::lround(dw - 0.1));
    int right = static_cast<int>(std::lround(dw + 0.1));
    cv::copyMakeBorder(
      resized, letterboxed, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(
        0, 0,
        0));
  }

  cv::Mat rgb;
  cv::cvtColor(letterboxed, rgb, cv::COLOR_BGR2RGB);
  rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);

  std::vector<cv::Mat> channels(3);
  cv::split(rgb, channels);
  for (int c = 0; c < 3; ++c) {
    channels[c] = (channels[c] - mean_[c]) / std_[c];
    std::memcpy(dst + c * plane, channels[c].ptr<float>(), plane * sizeof(float));
  }
}

std::optional<MiVOLOONNX::Estimate> MiVOLOONNX::predict(
  const cv::Mat & face_crop,
  const cv::Mat & body_crop)
{
  if (face_crop.empty() || body_crop.empty()) {return std::nullopt;}

  size_t plane = static_cast<size_t>(kInputSize) * kInputSize;
  std::vector<float> chw(6 * plane);
  writeCropPlanes(face_crop, chw.data());
  writeCropPlanes(body_crop, chw.data() + 3 * plane);

  std::array<int64_t, 4> shape = {1, 6, kInputSize, kInputSize};
  Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input_tensor =
    Ort::Value::CreateTensor<float>(mem_info, chw.data(), chw.size(), shape.data(), shape.size());

  std::vector<const char *> in_ptrs;
  for (auto & n : input_names_) {
    in_ptrs.push_back(n.c_str());
  }
  std::vector<const char *> out_ptrs;
  for (auto & n : output_names_) {
    out_ptrs.push_back(n.c_str());
  }

  auto outputs =
    session_->Run(
    Ort::RunOptions{nullptr}, in_ptrs.data(), &input_tensor, 1,
    out_ptrs.data(), out_ptrs.size());
  const float * data = outputs[0].GetTensorData<float>();

  // Output layout: [gender_male_logit, gender_female_logit, age_normalized].
  double male_logit = data[0], female_logit = data[1];
  double max_logit = std::max(male_logit, female_logit);
  double m = std::exp(male_logit - max_logit);
  double f = std::exp(female_logit - max_logit);
  Estimate estimate;
  estimate.male_probability = m / (m + f);

  double age = static_cast<double>(data[2]) * (max_age_ - min_age_) + avg_age_;
  estimate.age = std::round(age * 100.0) / 100.0;

  return estimate;
}

// ── AgeGenderDetectionNode ───────────────────────────────────────────────────

AgeGenderDetectionNode::AgeGenderDetectionNode(const std::string & node_name)
: rclcpp_lifecycle::LifecycleNode(node_name) {}

AgeGenderDetectionNode::~AgeGenderDetectionNode() {cleanup();}

AgeGenderDetectionNode::CallbackReturn AgeGenderDetectionNode::on_configure(
  const rclcpp_lifecycle::State &)
{
  config_ = loadAgeGenderConfiguration(this);

  if (config_.mivolo_model_path.empty()) {
    RCLCPP_ERROR(get_logger(), "%s: failed to locate MiVOLO model file", get_name());
    return CallbackReturn::FAILURE;
  }

  RCLCPP_INFO(
    get_logger(), "%s: loading MiVOLO ONNX model from %s (device=%s)", get_name(),
    config_.mivolo_model_path.c_str(), config_.device.c_str());
  try {
    mivolo_ = std::make_unique<MiVOLOONNX>(config_.mivolo_model_path, config_.device == "cuda");
    if (config_.device == "cuda" && !mivolo_->usesCuda()) {
      RCLCPP_WARN(
        get_logger(), "%s: CUDAExecutionProvider unavailable (%s); running on CPU", get_name(),
        mivolo_->cudaError().c_str());
    }
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "%s: MiVOLOONNX init failed: %s", get_name(), e.what());
    return CallbackReturn::FAILURE;
  }

  result_pub_ = create_publisher<dec_interfaces::msg::AgeGender>(config_.output_topic, 10);

  if (config_.estimate_log_directory.empty()) {
    RCLCPP_INFO(get_logger(), "%s: estimate log off", get_name());
  } else {
    std::string error;
    if (estimate_log_.open(
        config_.estimate_log_directory, localTime("%Y%m%d_%H%M%S", false), error))
    {
      RCLCPP_INFO(
        get_logger(), "%s: logging estimates to %s", get_name(),
        estimate_log_.path().c_str());
    } else {
      // The log is for calibration only; estimation goes on without it.
      RCLCPP_WARN(get_logger(), "%s: no estimate log: %s", get_name(), error.c_str());
    }
  }

  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    recent_persons_.clear();
    recent_faces_.clear();
    person_profiles_.clear();
    known_label_ids_.clear();
  }
  {
    std::lock_guard<std::mutex> lock(image_mutex_);
    latest_image_ = cv::Mat();
    has_image_ = false;
  }

  RCLCPP_INFO(
    get_logger(),
    "%s: configured\n"
    "  Person topic: %s\n"
    "  Face topic: %s\n"
    "  Image topic: %s%s\n"
    "  Output topic: %s\n"
    "  Max depth: %.2fm",
    get_name(), config_.person_topic.c_str(), config_.face_topic.c_str(),
    config_.image_topic.c_str(), config_.use_compressed ? "/compressed" : "",
    config_.output_topic.c_str(), config_.max_depth_m);

  return CallbackReturn::SUCCESS;
}

AgeGenderDetectionNode::CallbackReturn AgeGenderDetectionNode::on_activate(
  const rclcpp_lifecycle::State & state)
{
  LifecycleNode::on_activate(state);

  // RELIABLE (default) so these subscriptions match the reliable publishers of
  // /face_detection/data and /person_detection/data. A reliable subscriber
  // also accepts the RealSense camera's best-effort image stream, whereas a
  // best-effort subscriber would silently miss the reliable face/person topics.
  rclcpp::QoS sensor_qos(rclcpp::KeepLast(1));

  person_sub_ = create_subscription<dec_interfaces::msg::PersonDetection>(
    config_.person_topic, sensor_qos,
    std::bind(&AgeGenderDetectionNode::personCallback, this, std::placeholders::_1));
  face_sub_ = create_subscription<dec_interfaces::msg::FaceDetection>(
    config_.face_topic, sensor_qos,
    std::bind(&AgeGenderDetectionNode::faceCallback, this, std::placeholders::_1));
  if (config_.use_compressed) {
    compressed_image_sub_ = create_subscription<sensor_msgs::msg::CompressedImage>(
      config_.image_topic + "/compressed", sensor_qos,
      std::bind(&AgeGenderDetectionNode::compressedImageCallback, this, std::placeholders::_1));
  } else {
    image_sub_ = create_subscription<sensor_msgs::msg::Image>(
      config_.image_topic, sensor_qos,
      std::bind(&AgeGenderDetectionNode::imageCallback, this, std::placeholders::_1));
  }

  running_ = true;
  worker_thread_ = std::thread(&AgeGenderDetectionNode::estimationWorker, this);

  cleanup_timer_ =
    create_wall_timer(
    std::chrono::seconds(1),
    std::bind(&AgeGenderDetectionNode::cleanupStaleData, this));
  debug_timer_ =
    create_wall_timer(
    std::chrono::seconds(5),
    std::bind(&AgeGenderDetectionNode::debugStatus, this));

  RCLCPP_INFO(get_logger(), "%s: activated", get_name());
  return CallbackReturn::SUCCESS;
}

AgeGenderDetectionNode::CallbackReturn AgeGenderDetectionNode::on_deactivate(
  const rclcpp_lifecycle::State & state)
{
  if (cleanup_timer_) {
    cleanup_timer_->cancel();
    cleanup_timer_.reset();
  }
  if (debug_timer_) {
    debug_timer_->cancel();
    debug_timer_.reset();
  }

  person_sub_.reset();
  face_sub_.reset();
  image_sub_.reset();
  compressed_image_sub_.reset();

  running_ = false;
  queue_cv_.notify_all();
  if (worker_thread_.joinable()) {worker_thread_.join();}

  LifecycleNode::on_deactivate(state);
  return CallbackReturn::SUCCESS;
}

AgeGenderDetectionNode::CallbackReturn AgeGenderDetectionNode::on_cleanup(
  const rclcpp_lifecycle::State &)
{
  result_pub_.reset();
  mivolo_.reset();
  estimate_log_ = EstimateLog();

  std::lock_guard<std::mutex> lock(data_mutex_);
  recent_persons_.clear();
  recent_faces_.clear();
  person_profiles_.clear();
  known_label_ids_.clear();
  return CallbackReturn::SUCCESS;
}

AgeGenderDetectionNode::CallbackReturn AgeGenderDetectionNode::on_shutdown(
  const rclcpp_lifecycle::State &)
{
  RCLCPP_INFO(get_logger(), "%s shutting down", get_name());
  return CallbackReturn::SUCCESS;
}

void AgeGenderDetectionNode::cleanup()
{
  running_ = false;
  queue_cv_.notify_all();
  if (worker_thread_.joinable()) {worker_thread_.join();}
}

void AgeGenderDetectionNode::imageCallback(const sensor_msgs::msg::Image::ConstSharedPtr & msg)
{
  try {
    storeImage(cv_bridge::toCvCopy(msg, "bgr8")->image);
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "%s: cv_bridge conversion failed: %s", get_name(), e.what());
  }
}

void AgeGenderDetectionNode::compressedImageCallback(
  const sensor_msgs::msg::CompressedImage::ConstSharedPtr & msg)
{
  cv::Mat image = cv::imdecode(msg->data, cv::IMREAD_COLOR);
  if (image.empty()) {
    RCLCPP_ERROR(
      get_logger(), "%s: cannot decode compressed image (format %s)", get_name(),
      msg->format.c_str());
    return;
  }
  storeImage(image);
}

void AgeGenderDetectionNode::storeImage(const cv::Mat & image)
{
  std::lock_guard<std::mutex> lock(image_mutex_);
  latest_image_ = image;
  image_timestamp_ = std::chrono::steady_clock::now();
  has_image_ = true;
}

void AgeGenderDetectionNode::personCallback(
  const dec_interfaces::msg::PersonDetection::ConstSharedPtr & msg)
{
  size_t n = msg->person_label_id.size();
  if (msg->class_names.size() != n || msg->centroids.size() != n || msg->width.size() != n ||
    msg->height.size() != n || msg->confidences.size() != n)
  {
    RCLCPP_WARN(
      get_logger(), "%s: person_callback: inconsistent array lengths, skipping message",
      get_name());
    return;
  }

  std::vector<std::string> ids_to_estimate;
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    for (size_t i = 0; i < n; ++i) {
      if (msg->class_names[i] != config_.person_class_name) {continue;}

      const std::string & label_id = msg->person_label_id[i];
      AgeGenderBoundingBox person_bbox =
        AgeGenderBoundingBox::fromCentroid(msg->centroids[i], msg->width[i], msg->height[i]);
      recent_persons_[label_id] = person_bbox;

      bool is_new = known_label_ids_.find(label_id) == known_label_ids_.end();
      if (is_new) {
        known_label_ids_.insert(label_id);
        person_profiles_[label_id].label_id = label_id;
        if (config_.verbose_mode) {
          RCLCPP_INFO(get_logger(), "%s: new person detected: %s", get_name(), label_id.c_str());
        }
      }
      if (is_new) {
        auto face_it = recent_faces_.find(label_id);
        if (face_it != recent_faces_.end() &&
          faceTriggersEstimate(face_it->second.mutual_gaze, face_it->second.depth, config_))
        {
          if (config_.verbose_mode) {
            RCLCPP_INFO(
              get_logger(), "%s: new person %s has a face at %.2fm (mutual gaze: %s), "
              "triggering estimation", get_name(), label_id.c_str(), face_it->second.depth,
              face_it->second.mutual_gaze ? "yes" : "no");
          }
          ids_to_estimate.push_back(label_id);
        }
      }
    }
  }

  for (const auto & label_id : ids_to_estimate) {
    scheduleEstimation(label_id);
  }
}

void AgeGenderDetectionNode::faceCallback(
  const dec_interfaces::msg::FaceDetection::ConstSharedPtr & msg)
{
  size_t n = msg->face_label_id.size();
  if (msg->centroids.size() != n || msg->width.size() != n || msg->height.size() != n ||
    msg->mutual_gaze.size() != n)
  {
    RCLCPP_WARN(
      get_logger(), "%s: face_callback: inconsistent array lengths, skipping message", get_name());
    return;
  }

  std::vector<std::string> ids_to_estimate;
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    for (size_t i = 0; i < n; ++i) {
      const std::string & label_id = msg->face_label_id[i];
      bool mutual_gaze = msg->mutual_gaze[i];
      double depth = msg->centroids[i].z;

      AgeGenderBoundingBox face_bbox =
        AgeGenderBoundingBox::fromCentroid(
        msg->centroids[i], msg->width[i], msg->height[i],
        mutual_gaze);
      recent_faces_[label_id] = face_bbox;

      if (faceTriggersEstimate(mutual_gaze, depth, config_) && known_label_ids_.count(label_id)) {
        auto profile_it = person_profiles_.find(label_id);
        if (profile_it != person_profiles_.end() &&
          profile_it->second.wantsEstimate(
            std::chrono::steady_clock::now(), config_.re_estimate_interval_sec))
        {
          if (config_.verbose_mode) {
            RCLCPP_INFO(
              get_logger(), "%s: face of %s at %.2fm (< %.2fm, mutual gaze: %s), "
              "triggering estimation", get_name(), label_id.c_str(), depth,
              config_.max_depth_m, mutual_gaze ? "yes" : "no");
          }
          ids_to_estimate.push_back(label_id);
        }
      }
    }
  }

  for (const auto & label_id : ids_to_estimate) {
    scheduleEstimation(label_id);
  }
}


void AgeGenderDetectionNode::scheduleEstimation(const std::string & label_id)
{
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (pending_estimates_.count(label_id)) {return;}
    pending_estimates_.insert(label_id);
    estimation_queue_.push(label_id);
  }
  queue_cv_.notify_one();
}

void AgeGenderDetectionNode::estimationWorker()
{
  while (true) {
    std::string label_id;
    {
      std::unique_lock<std::mutex> lock(queue_mutex_);
      queue_cv_.wait(lock, [this] {return !estimation_queue_.empty() || !running_;});
      if (!running_ && estimation_queue_.empty()) {return;}
      label_id = estimation_queue_.front();
      estimation_queue_.pop();
      pending_estimates_.erase(label_id);
    }
    try {
      estimateForPerson(label_id);
    } catch (const std::exception & e) {
      RCLCPP_ERROR(get_logger(), "%s: estimation worker error: %s", get_name(), e.what());
    }
  }
}

void AgeGenderDetectionNode::estimateForPerson(const std::string & label_id)
{
  AgeGenderBoundingBox face_bbox;
  std::optional<AgeGenderBoundingBox> person_bbox;

  // Snapshot bboxes together to ensure they are temporally aligned.
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    auto profile_it = person_profiles_.find(label_id);
    if (profile_it == person_profiles_.end()) {return;}
    const auto & profile = profile_it->second;

    if (profile.estimation_count > 0) {
      double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - profile.last_updated).count();
      if (elapsed < config_.min_estimate_interval_sec) {return;}
    }

    auto face_it = recent_faces_.find(label_id);
    if (face_it == recent_faces_.end()) {
      RCLCPP_DEBUG(get_logger(), "%s: no face bbox for %s", get_name(), label_id.c_str());
      return;
    }
    face_bbox = face_it->second;

    auto person_it = recent_persons_.find(label_id);
    if (person_it == recent_persons_.end() && !config_.face_only) {
      RCLCPP_DEBUG(get_logger(), "%s: no person bbox for %s", get_name(), label_id.c_str());
      return;
    }
    if (person_it != recent_persons_.end()) {person_bbox = person_it->second;}
  }

  // Get image and verify temporal alignment with bboxes.
  cv::Mat image;
  std::chrono::steady_clock::time_point image_ts;
  {
    std::lock_guard<std::mutex> lock(image_mutex_);
    if (!has_image_) {
      RCLCPP_WARN(get_logger(), "%s: no image available", get_name());
      return;
    }
    image = latest_image_.clone();
    image_ts = image_timestamp_;
  }

  double gap = std::abs(std::chrono::duration<double>(image_ts - face_bbox.timestamp).count());
  if (gap > config_.max_cache_age_sec) {
    RCLCPP_WARN(
      get_logger(), "%s: skipping %s: image/bbox time gap %.2fs exceeds %.2fs", get_name(),
      label_id.c_str(), gap, config_.max_cache_age_sec);
    return;
  }

  auto face_crop = extractCrop(image, face_bbox);
  if (!face_crop) {
    RCLCPP_WARN(get_logger(), "%s: invalid face crop for %s", get_name(), label_id.c_str());
    return;
  }

  cv::Mat person_crop;
  if (!config_.face_only && person_bbox) {
    auto crop = extractCrop(image, *person_bbox);
    if (!crop) {
      RCLCPP_WARN(get_logger(), "%s: invalid person crop for %s", get_name(), label_id.c_str());
      return;
    }
    person_crop = *crop;
  }

  try {
    if (config_.verbose_mode) {
      RCLCPP_INFO(get_logger(), "%s: running inference for %s", get_name(), label_id.c_str());
    }
    auto result = mivolo_->predict(*face_crop, person_crop);

    if (result) {
      AgeGenderPersonProfile profile;
      {
        std::lock_guard<std::mutex> lock(data_mutex_);
        auto profile_it = person_profiles_.find(label_id);
        if (profile_it == person_profiles_.end()) {return;}
        profile_it->second.addEstimate(result->age, result->male_probability);
        profile = profile_it->second;
      }
      estimate_log_.write(
        localTime("%Y-%m-%dT%H:%M:%S", true), label_id, face_bbox.depth, *result, profile);
      dec_interfaces::msg::AgeGender msg = profile.toMessage();
      msg.header.stamp = now();

      if (config_.verbose_mode) {
        RCLCPP_INFO(
          get_logger(), "%s: [%s] age=%.1f (this frame %.1f), %s %.0f%% "
          "(this frame P(male)=%.2f)", get_name(), label_id.c_str(), msg.age, result->age,
          msg.gender.c_str(), msg.gender_confidence * 100.0, result->male_probability);
      }
      result_pub_->publish(msg);
    } else {
      RCLCPP_WARN(
        get_logger(), "%s: inference returned nullopt for %s", get_name(),
        label_id.c_str());
    }
  } catch (const std::exception & e) {
    RCLCPP_ERROR(
      get_logger(), "%s: estimation failed for %s: %s", get_name(),
      label_id.c_str(), e.what());
  }
}

std::optional<cv::Mat> AgeGenderDetectionNode::extractCrop(
  const cv::Mat & image,
  const AgeGenderBoundingBox & bbox) const
{
  int h = image.rows, w = image.cols;
  int x1 = std::max(0, static_cast<int>(bbox.x1));
  int y1 = std::max(0, static_cast<int>(bbox.y1));
  int x2 = std::min(w, static_cast<int>(bbox.x2));
  int y2 = std::min(h, static_cast<int>(bbox.y2));

  if (x2 <= x1 || y2 <= y1) {return std::nullopt;}
  return image(cv::Range(y1, y2), cv::Range(x1, x2)).clone();
}

void AgeGenderDetectionNode::cleanupStaleData()
{
  auto now = std::chrono::steady_clock::now();
  double profile_timeout = config_.re_estimate_interval_sec * 3.0;

  std::lock_guard<std::mutex> lock(data_mutex_);
  for (auto it = recent_persons_.begin(); it != recent_persons_.end(); ) {
    double age = std::chrono::duration<double>(now - it->second.timestamp).count();
    it = (age > config_.max_cache_age_sec) ? recent_persons_.erase(it) : std::next(it);
  }
  for (auto it = recent_faces_.begin(); it != recent_faces_.end(); ) {
    double age = std::chrono::duration<double>(now - it->second.timestamp).count();
    it = (age > config_.max_cache_age_sec) ? recent_faces_.erase(it) : std::next(it);
  }

  for (auto it = person_profiles_.begin(); it != person_profiles_.end(); ) {
    const std::string & label_id = it->first;
    bool seen_recently =
      recent_persons_.count(label_id) > 0 || recent_faces_.count(label_id) > 0;
    double idle = std::chrono::duration<double>(now - it->second.last_updated).count();
    if (!seen_recently && idle > profile_timeout) {
      if (config_.verbose_mode) {
        RCLCPP_INFO(get_logger(), "%s: cleaned up stale profile: %s", get_name(), label_id.c_str());
      }
      known_label_ids_.erase(label_id);
      it = person_profiles_.erase(it);
    } else {
      ++it;
    }
  }
}

void AgeGenderDetectionNode::debugStatus()
{
  bool has_image;
  double image_age;
  {
    std::lock_guard<std::mutex> lock(image_mutex_);
    has_image = has_image_;
    image_age = has_image_ ? std::chrono::duration<double>(
      std::chrono::steady_clock::now() - image_timestamp_).count() : -1.0;
  }

  size_t num_persons, num_faces, num_known, gaze_count = 0, gaze_depth_ok = 0;
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    num_persons = recent_persons_.size();
    num_faces = recent_faces_.size();
    num_known = known_label_ids_.size();
    for (const auto & [id, f] : recent_faces_) {
      if (f.mutual_gaze) {
        gaze_count++;
        if (f.depth > 0.0 && f.depth < config_.max_depth_m) {gaze_depth_ok++;}
      }
    }
  }

  RCLCPP_INFO(
    get_logger(),
    "%s: [DEBUG] Image: %s (age=%.1fs), Persons: %zu, Faces: %zu "
    "(%zu gaze, %zu <%.2fm), Known IDs: %zu",
    get_name(), has_image ? "YES" : "NO", image_age, num_persons, num_faces, gaze_count,
    gaze_depth_ok,
    config_.max_depth_m, num_known);
}
