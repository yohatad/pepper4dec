/* age_gender_detection_application.cpp
 *
 * Entry point for the MiVOLO age/gender estimation lifecycle node. Loads
 * configuration, spins the node, and cleans up (stopping the estimation
 * worker thread) on shutdown; the node classes themselves are implemented
 * in age_gender_detection_implementation.cpp.
 *
 * Subscribers:
 *   <image_topic> (sensor_msgs/msg/Image), or with use_compressed
 *   <image_topic>/compressed (sensor_msgs/msg/CompressedImage)
 *     Color camera frames, cached for crop extraction.
 *   <face_topic> (dec_interfaces/msg/FaceDetection)
 *     Per-frame face tracking results, incl. the mutual_gaze flag.
 *   <person_topic> (dec_interfaces/msg/PersonDetection)
 *     Tracked person detections, used for the body crop.
 *
 * Publishers:
 *   <output_topic> (dec_interfaces/msg/AgeGender)
 *     One person's smoothed estimate after each new estimate: median age,
 *     gender with the mean probability of it, estimation count.
 *
 * Files:
 *   <estimate_log_directory>/age_gender_<start time>.csv
 *     Estimate log, one line per estimate (raw and smoothed); numbers
 *     only.
 *
 * Parameters (config/age_gender_detection_configuration.yaml, under
 * age_gender_detection/ros__parameters):
 *   mivolo_model_path (string, default: <face_detection share dir>/models/
 *                      face_detection_mivolo_agegender.onnx)
 *   device (string, default: "cuda")
 *   face_only (bool, default: false)
 *   face_topic (string, default: "/face_detection/data")
 *   person_topic (string, default: "/person_detection/data")
 *   image_topic (string, default: "/camera/color/image_raw_custom")
 *   use_compressed (bool, default: false)
 *   output_topic (string, default: "/face_detection/age_gender_results")
 *   max_cache_age_sec (double, default: 2.0)
 *   min_estimate_interval_sec (double, default: 0.5)
 *   re_estimate_interval_sec (double, default: 30.0)
 *   person_class_name (string, default: "person")
 *   max_depth_m (double, default: 4.0)
 *   estimate_log_directory (string, default: "~/.ros/age_gender"; "" = off)
 *
 * Lifecycle:
 *   configure  -> load the MiVOLO ONNX model, reset caches, open the estimate log
 *   activate   -> create the publisher and subscriptions, start the estimation
 *                 worker thread, start the cleanup/debug timers
 *   deactivate -> destroy subscriptions, stop and join the worker thread
 *   cleanup    -> release the ONNX session, clear caches
 *   shutdown   -> log shutdown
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

#include "dec_common/node_runner.h"

int main(int argc, char ** argv)
{
  return dec_common::runNode<AgeGenderDetectionNode>(
    argc, argv,
    {"age_gender_detection v1.0 — This program comes with ABSOLUTELY NO WARRANTY.",
      "age_gender_detection"},
    nullptr,
    [](AgeGenderDetectionNode & node) {node.cleanup();});
}
