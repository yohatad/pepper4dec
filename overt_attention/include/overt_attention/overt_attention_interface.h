/* overt_attention_interface.h
 *
 * Shared declarations for the overt_attention package's three nodes:
 * SaliencyNode (bottom-up visual saliency via Boolean Map Saliency),
 * OvertAttentionNode (the attention controller — engaged faces, then
 * detected faces, then saliency, with cooldown + IOR), and
 * VisualizationNode. Also declares TopicsConfig and the shared
 * topic-loading/pixel-angle/QoS helpers used across all three.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Email: yohatad123@gmail.com
 * Date: June 12, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 * This software is provided 'as-is' for research and educational purposes
 * within the DEC project.
 */

#pragma once

// cv_bridge / OpenCV
#include <cv_bridge/cv_bridge.h>
// YAML
#include <yaml-cpp/yaml.h>

// Standard includes
#include <string>
#include <vector>
#include <optional>
#include <unordered_map>
#include <mutex>
#include <cmath>
#include <algorithm>
#include <functional>
#include <stdexcept>
#include <memory>
#include <utility>

// ROS includes
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <dec_interfaces/action/seek_visitors.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <rclcpp_lifecycle/lifecycle_publisher.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <builtin_interfaces/msg/time.hpp>
// Message includes
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <action_msgs/msg/goal_status_array.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <naoqi_bridge_msgs/msg/joint_angles_with_speed.hpp>
#include <dec_interfaces/msg/face_detection.hpp>
#include <dec_interfaces/msg/person_detection.hpp>
#include <opencv2/opencv.hpp>

#include "overt_attention/base_turn.h"

//=============================================================================
// Shared configuration / helpers
//=============================================================================

/**
 * @brief Mirrors the structure of data/pepper_topics.yaml
 */
struct TopicsConfig
{
  struct
  {
    std::string pepper;
    std::string realsense;
    bool use_compressed = false;
  } image;

  struct
  {
    std::string realsense;   // Pepper's own depth camera is not used
    bool use_compressed = false;
  } depth;

  struct
  {
    std::string peak;
    std::string map;
  } saliency;

  struct
  {
    std::string pepper;
    std::string realsense;
  } camera_info;

  std::string face;
  std::string person;
  std::string target_angles;
  std::string joint_angles;
};

// Load topics configuration from a YAML file located under a package's share directory.
TopicsConfig loadTopicsConfig(const std::string & package_name, const std::string & relative_path);

// Select the pepper/realsense variant of a topic pair based on the camera_type parameter.
// Throws std::invalid_argument if camera_type is neither "pepper" nor "realsense".
inline const std::string & selectCameraTopic(
  const std::string & camera_type, const std::string & pepper, const std::string & realsense)
{
  if (camera_type == "pepper") {return pepper;}
  if (camera_type == "realsense") {return realsense;}
  throw std::invalid_argument("Invalid camera_type: " + camera_type);
}

// QoS profile suitable for image transport over WiFi (best-effort, volatile, keep-last 1).
rclcpp::QoS getImageQoS();

// Build the full image topic name based on the compression setting.
std::string getImageTopic(
  const std::string & base_topic, bool use_compressed,
  bool is_depth = false);

// Clamp x to [lo, hi].
inline double clamp(double x, double lo, double hi)
{
  return std::max(lo, std::min(hi, x));
}

// Convert a pixel coordinate to camera-relative (yaw, pitch) angles.
inline std::pair<double, double> pixelToAngles(
  double u, double v, double fx, double fy, double cx,
  double cy)
{
  double x = (u - cx) / fx;
  double y = (v - cy) / fy;
  return {-std::atan2(x, 1.0), std::atan2(y, 1.0)};
}

// Generate a consistent BGR color for a face ID using a hash of the string.
cv::Scalar generateColorFromId(const std::string & face_id);

// Border margin (pad_y, pad_x) excluded from the saliency peak search, so that
// peaks hugging the frame edge — usually partial objects — are not reported.
// Each axis is clamped to half that dimension: an unclamped pad larger than the
// image would make the bottom/right mask range start at a negative index and
// OpenCV would throw.
std::pair<int, int> saliencyBorderPad(int height, int width);

//=============================================================================
// Boolean Map Saliency (BMS)
//=============================================================================

/**
 * @class BooleanMapSaliency
 * @brief Frame-based Boolean Map Saliency (BMS).
 *
 *  - Threshold-based boolean maps (per the BMS paper)
 *  - Flood-fill based region activation
 *  - Output normalized to [0, 1]
 */
class BooleanMapSaliency
{
public:
  explicit BooleanMapSaliency(int n_thresholds = 10);

  // Compute saliency map for a downsampled BGR frame. Returns a CV_32F map in [0, 1].
  cv::Mat computeSaliency(const cv::Mat & frame_bgr);

private:
  // Suppress background regions of a boolean map using flood-fill from the borders.
  cv::Mat activateBooleanMap(const cv::Mat & bool_map);

  int n_thresholds_;
  std::vector<double> thresholds_;
};

//=============================================================================
// Saliency Node
//=============================================================================

/**
 * @class SaliencyNode
 * @brief Computes bottom-up visual attention using Boolean Map Saliency (BMS).
 *
 * Publishes the top-N saliency peaks (pixel coords + score) and, optionally,
 * a saliency-overlay visualization.
 */
class SaliencyNode : public rclcpp::Node
{
public:
  SaliencyNode();

private:
  void setupParameters();
  void loadParameters();

  // Image / depth callbacks (just cache the latest frame)
  void onImageRaw(const sensor_msgs::msg::Image::SharedPtr msg);
  void onImageCompressed(const sensor_msgs::msg::CompressedImage::SharedPtr msg);
  void onDepthRaw(const sensor_msgs::msg::Image::SharedPtr msg);
  void onDepthCompressed(const sensor_msgs::msg::CompressedImage::SharedPtr msg);
  void cacheDepth(const cv::Mat & depth_m);

  // Processing
  void timerCallback();
  cv::Mat computeDepthWeight();
  std::vector<cv::Vec3f> findPeaks(const cv::Mat & saliency);
  void processFrame(
    const cv::Mat & bgr, int width, int height,
    const builtin_interfaces::msg::Time & stamp);
  void publishVisualization(
    const cv::Mat & bgr, const cv::Mat & saliency,
    const std::vector<cv::Vec3f> & peaks,
    const builtin_interfaces::msg::Time & stamp);

  TopicsConfig topics_config_;

  // Parameters
  std::string camera_type_;
  bool use_compressed_ = true;
  bool use_depth_weighting_ = true;
  double depth_min_m_ = 0.3;
  double depth_max_m_ = 10.0;
  double depth_weight_min_ = 0.2;
  bool publish_map_flag_ = true;
  int down_w_ = 160;
  int down_h_ = 120;
  double min_peak_ = 0.5;
  double overlay_alpha_ = 0.4;
  int num_peaks_ = 5;
  int peak_min_dist_ = 50;
  double process_hz_ = 1.0;

  std::string image_topic_base_;
  std::string depth_topic_base_;

  // Full-resolution frame size (updated from incoming images)
  int W_ = 640;
  int H_ = 480;

  // Thread-safe frame storage
  std::mutex frame_mutex_;
  cv::Mat latest_frame_;
  cv::Size latest_size_;
  builtin_interfaces::msg::Time latest_stamp_;
  bool has_frame_ = false;

  // Thread-safe depth storage
  std::mutex depth_mutex_;
  cv::Mat depth_small_;
  bool has_depth_ = false;

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_image_raw_;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr sub_image_compressed_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_depth_raw_;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr sub_depth_compressed_;

  rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr pub_peak_;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr pub_map_;

  rclcpp::TimerBase::SharedPtr timer_;

  BooleanMapSaliency bms_;
};

//=============================================================================
// Unified Attention Node
//=============================================================================

/**
 * @class OvertAttentionNode
 * @brief Improved attention controller for robot overt attention.
 *
 * Priority 1: Engaged faces | Priority 2: Detected faces | Priority 3:
 * Saliency (with cooldown + IOR)
 */
class OvertAttentionNode : public rclcpp_lifecycle::LifecycleNode
{
public:
  using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

  explicit OvertAttentionNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

  // Parameters are declared once in the constructor; the rest of the
  // resources follow the lifecycle transitions below.

  /** @brief Read parameters and topic names and create the publishers,
   *         subscriptions, and the set_enabled service. */
  CallbackReturn on_configure(const rclcpp_lifecycle::State & state) override;

  /** @brief Activate the head-command and target publishers. */
  CallbackReturn on_activate(const rclcpp_lifecycle::State & state) override;

  /** @brief Deactivate the head-command and target publishers. */
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State & state) override;

  /** @brief Destroy the subscriptions, publishers, and service. */
  CallbackReturn on_cleanup(const rclcpp_lifecycle::State & state) override;

private:
  /** @brief One detected face scored as a candidate attention target. */
  struct FaceCandidate
  {
    std::string face_id;
    geometry_msgs::msg::Point centroid;
    double world_yaw;
    double world_pitch;
    bool mutual_gaze;
    double priority;
    bool is_current;
  };

  /** @brief A recently attended direction, used for inhibition of return. */
  struct VisitedLocation
  {
    double yaw;
    double pitch;
    double timestamp;
  };

  void handleSetEnabled(
    const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
    std::shared_ptr<std_srvs::srv::SetBool::Response> response);

  void onCamInfo(const sensor_msgs::msg::CameraInfo::SharedPtr msg);
  void onJointStates(const sensor_msgs::msg::JointState::SharedPtr msg);
  void onFaces(const dec_interfaces::msg::FaceDetection::SharedPtr msg);
  void onPersons(const dec_interfaces::msg::PersonDetection::SharedPtr msg);
  // Depth if known, else fx * real_width / width_px; 0 when neither is known.
  double estimateDistance(double depth, double width_px, double real_width_m) const;
  bool withinAttentionDistance(double depth, double width_px, double real_width_m) const;
  void onSaliency(const std_msgs::msg::Float32MultiArray::SharedPtr msg);

  void moveHeadToDefault();
  double calculateFacePriority(
    const geometry_msgs::msg::Point & centroid, bool mutual_gaze,
    bool is_current_face);
  double calculateIorSuppression(double age_seconds);
  double applyIorFilter(double world_yaw, double world_pitch, double score);
  void cleanupWeakIor();
  void publishHead(
    double yaw, double pitch, double score = 0.0,
    const std::string & source = "unknown", bool force = false);

  // Turning the body towards a visitor far to the side (base_turn.h).
  void configureBaseTurn();
  // Looking for visitors around where Pepper faces (/overt_attention/seek_visitors)
  void configureSeek();
  void seekTick(double now);
  void seekFound(double bearing, double now);
  void finishSeek(bool found, const std::string & message);
  void baseTurnTick();
  void stopBase();
  void publishHeadCommand(double yaw, double pitch);
  // Farthest head yaw for faces and persons.
  double faceYawLimit() const;

  TopicsConfig topics_config_;

  // System parameters
  bool move_to_default_on_disable_ = true;
  bool verbose_mode_ = false;  // per-target and per-command logging
  double default_yaw_ = 0.0;
  double default_pitch_ = -0.2;
  double default_move_speed_ = 0.1;

  // Joint limits for face tracking
  double face_yaw_lim_ = 1.8;
  double face_pitch_up_ = 0.4;
  double face_pitch_dn_ = -0.7;

  // Joint limits for saliency
  double saliency_yaw_lim_ = 1.2;
  double saliency_pitch_up_ = 0.0;
  double saliency_pitch_dn_ = -0.3;

  // Face parameters
  double face_timeout_ = 2.0;
  double engaged_bonus_ = 2.0;
  double face_switch_cooldown_ = 1.0;
  bool prefer_closer_ = true;
  double max_face_distance_ = 5.0;

  // Distance filter: faces and persons farther than this are ignored. Pepper's
  // camera has no depth, so distance is estimated from size when depth is 0.
  double max_attention_distance_ = 2.0;  // m, 0 = no limit
  double face_width_m_ = 0.31;           // face box width at fx 525 (calibrated)
  double person_width_m_ = 0.74;         // person box width at fx 525 (calibrated)

  // Person parameters: a person in view without a detected face
  bool person_attention_ = true;
  double person_timeout_ = 1.5;         // s
  double person_head_fraction_ = 0.12;  // head centre, as a fraction of box height
  double person_top_margin_px_ = 8.0;   // box this close to the top: head is cut off
  double person_lookup_step_ = 0.12;    // rad to look up while the head is cut off

  // Stability parameters (anti-jitter)
  double min_angular_change_ = 0.0;    // radians
  double target_smoothing_alpha_ = 0.4;

  // Saliency parameters
  double saliency_min_ = 0.30;
  double min_cooldown_ = 1.5;
  double max_dwell_ = 3.0;
  double saliency_recenter_timeout_ = 4.0;  // s without a target before recentering
  double switch_ratio_ = 1.4;
  double same_target_threshold_ = 0.0;    // radians

  // IOR parameters
  bool enable_ior_ = true;
  double ior_max_suppression_ = 0.9;
  double ior_half_life_ = 3.0;
  double ior_radius_ = 0.0;    // radians
  double ior_cleanup_threshold_ = 0.05;
  int ior_max_locations_ = 20;

  // Enable/disable state
  bool attention_enabled_ = true;

  // True while gesture_execution moves the head (nod, head_shake, pointing,
  // bow): head commands wait, tracking state is kept.
  bool head_held_ = false;

  // Turning the body
  bool base_turn_enabled_ = false;
  double base_turn_head_limit_ = 60.0 * M_PI / 180.0;
  overt_attention::BaseTurn base_turn_;
  double other_driver_time_ = -1e9;   // last /cmd_vel that cannot be ours
  int stop_commands_ = 0;             // zero velocities still to send
  std::unordered_map<std::string, bool> cancel_actions_, wait_actions_;   // topic -> active

  // Looking for visitors (SeekVisitors): the head sweeps in steps until a
  // face is seen, then the body turns to it.
  using SeekVisitors = dec_interfaces::action::SeekVisitors;
  rclcpp_action::Server<SeekVisitors>::SharedPtr seek_server_;
  std::shared_ptr<rclcpp_action::ServerGoalHandle<SeekVisitors>> seek_goal_;
  bool seek_turning_ = false;          // found; the body is turning to them
  std::vector<double> seek_steps_;     // head yaws to look from, rad
  size_t seek_step_ = 0;
  double seek_step_since_ = 0.0;       // when the head was sent to this step
  std::optional<double> seek_reached_;  // when the head got there
  double seek_deadline_ = 0.0;
  double seek_start_yaw_ = 0.0;        // the body's odometry yaw at the start
  double seek_window_ = 60.0 * M_PI / 180.0;
  double seek_timeout_ = 10.0;
  double seek_dwell_ = 1.0;

  // Camera intrinsics
  std::optional<double> fx_, fy_, cx_, cy_;

  // Head state
  std::optional<double> head_yaw_, head_pitch_;

  // Smoothed target state
  std::optional<double> target_yaw_, target_pitch_;

  // Face state
  double last_face_time_ = 0.0;
  double last_face_switch_time_ = 0.0;
  std::optional<std::string> current_face_id_;
  std::optional<std::pair<double, double>> current_face_location_;

  // Person state
  double last_person_time_ = 0.0;

  // Saliency state
  double last_saliency_cmd_time_ = 0.0;
  double last_reenter_time_ = 0.0;   // last saliency_reenter head command
  std::optional<std::pair<double, double>> current_saliency_target_;
  double current_saliency_score_ = 0.0;

  // IOR state
  std::vector<VisitedLocation> visited_locations_;

  rclcpp::Subscription<dec_interfaces::msg::FaceDetection>::SharedPtr sub_faces_;
  rclcpp::Subscription<dec_interfaces::msg::PersonDetection>::SharedPtr sub_persons_;
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr sub_saliency_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr sub_caminfo_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr sub_joint_states_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr sub_head_busy_;

  rclcpp_lifecycle::LifecyclePublisher<naoqi_bridge_msgs::msg::JointAnglesWithSpeed>::SharedPtr
    pub_head_;
  rclcpp_lifecycle::LifecyclePublisher<geometry_msgs::msg::Vector3>::SharedPtr pub_target_;

  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr srv_enable_;

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_odom_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr sub_cmd_vel_;
  std::vector<rclcpp::Subscription<action_msgs::msg::GoalStatusArray>::SharedPtr> sub_actions_;
  rclcpp_lifecycle::LifecyclePublisher<geometry_msgs::msg::Twist>::SharedPtr pub_base_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr srv_base_turn_;
  rclcpp::TimerBase::SharedPtr base_turn_timer_;
};

//=============================================================================
// Visualization Node
//=============================================================================

/**
 * @class VisualizationNode
 * @brief Shows faces with tracking IDs, engagement status, depth, saliency peaks,
 *        and the current head target overlaid on the camera image.
 */
class VisualizationNode : public rclcpp::Node
{
public:
  VisualizationNode();

private:
  /** @brief One face drawn on the visualization overlay. */
  struct FaceInfo
  {
    int u, v, w, h;
    float depth;
    std::string face_id;
    bool engaged;
    cv::Scalar color;
  };

  /** @brief One saliency peak drawn on the visualization overlay. */
  struct SaliencyPeak
  {
    int u, v;
    float score;
  };

  /** @brief The current attention target drawn on the visualization overlay. */
  struct TargetInfo
  {
    double yaw, pitch, score;
  };

  void onCamInfo(const sensor_msgs::msg::CameraInfo::SharedPtr msg);
  void onFaces(const dec_interfaces::msg::FaceDetection::SharedPtr msg);
  void onSaliency(const std_msgs::msg::Float32MultiArray::SharedPtr msg);
  void onTarget(const geometry_msgs::msg::Vector3::SharedPtr msg);
  void updateTargetFace();

  void onImageCompressed(const sensor_msgs::msg::CompressedImage::SharedPtr msg);
  void onImageRaw(const sensor_msgs::msg::Image::SharedPtr msg);
  void processFrame(const cv::Mat & frame, const builtin_interfaces::msg::Time & stamp);

  void drawFace(cv::Mat & vis, const FaceInfo & face, bool is_targeted);
  void drawSaliencyPeak(cv::Mat & vis, const SaliencyPeak & peak, int rank);
  void drawTarget(cv::Mat & vis, int width, int height);
  void drawInfo(cv::Mat & vis);

  TopicsConfig topics_config_;

  // Parameters
  bool show_face_ids_ = true;
  bool show_depth_ = true;

  std::string image_topic_;
  bool use_compressed_ = false;

  // State
  std::vector<FaceInfo> faces_;
  std::vector<SaliencyPeak> saliency_peaks_;
  std::optional<TargetInfo> current_target_;
  std::optional<std::string> target_face_id_;

  std::optional<double> fx_, fy_, cx_, cy_;

  std::unordered_map<std::string, cv::Scalar> face_colors_;

  // Counters for debugging
  int image_count_ = 0;
  int face_count_ = 0;
  int saliency_count_ = 0;
  int target_count_ = 0;

  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr sub_image_compressed_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_image_raw_;
  rclcpp::Subscription<dec_interfaces::msg::FaceDetection>::SharedPtr sub_faces_;
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr sub_saliency_;
  rclcpp::Subscription<geometry_msgs::msg::Vector3>::SharedPtr sub_target_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr sub_caminfo_;

  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_overlay_;
};
