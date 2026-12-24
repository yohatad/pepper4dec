/* gesture_pepper_kinematics.cpp
 *
 * Implements the forward/inverse kinematics helpers declared in
 * gesture_pepper_kinematics.h.
 *
 * Author: Yohannes Tadesse Haile
 * Affiliation: Carnegie Mellon University Africa
 * Email: yohatad123@gmail.com
 * Date: July 5, 2026
 * Version: v1.0
 *
 * Copyright (C) 2025 Carnegie Mellon University Africa
 * This software is provided 'as-is' for research and educational purposes
 * within the DEC project.
 */

#include "gesture_execution/gesture_pepper_kinematics.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pepper_kinematics
{

namespace
{
// Pepper arm kinematic parameters (DH-style link offsets), ported verbatim
// from pepper_kinematics_utilities.py. All lengths are millimeters EXCEPT
// kElbowOffsetXM, which the reference implementation genuinely expresses in
// meters (0.13, not 130.0) — do not "fix" that to match the mm-scale
// constants around it.
constexpr double kShoulderOffsetXMm = -57.0;      // l_1
constexpr double kShoulderOffsetYMagMm = 149.74;  // l_2 magnitude; sign flips per arm
constexpr double kShoulderOffsetZMm = 86.82;      // l_3
// l_4 (getElbowPosition/getArmShoulderAngles); == d_3 elsewhere
constexpr double kUpperArmLengthMm = 181.2;
constexpr double kElbowOffsetYMagMm = 15.0;       // l_5 magnitude; sign flips per arm
constexpr double kElbowOffsetXM = 0.13;           // l_6 / z_3 — meters, see note above
// l_4 (getArmElbowRollAngle) / d_5 (getArmElbowYawAngle)
constexpr double kForearmLengthMm = 150.0;
// a_3 magnitude; sign flips per arm (opposite of l_5's)
constexpr double kWristOffsetYMagMm = 15.0;
constexpr double kElbowRollAxisAngleDeg = 9.0;    // alpha
// Elbow to hand: the wrist at 150 mm, the hand 25 mm further (pepper.urdf)
constexpr double kElbowToHandMm = 175.0;

// Pepper head kinematic parameters (mm), DH-style offsets.
constexpr double kHeadOffsetXMm = -38.0;   // l_1
constexpr double kHeadOffsetZMm = 169.9;   // l_2
constexpr double kCameraOffsetZMm = 93.6;  // l_3
constexpr double kCameraOffsetXMm = 61.6;  // l_4
}  // namespace

double degreesToRadians(double degrees)
{
  return degrees * M_PI / 180.0;
}

double radiansToDegrees(double radians)
{
  return radians * 180.0 / M_PI;
}

std::array<double, 3> mapPointInTorsoFrame(
  double robot_x, double robot_y, double robot_theta,
  double point_x, double point_y, double point_z)
{
  const double dx = (point_x - robot_x) * 1000.0;
  const double dy = (point_y - robot_y) * 1000.0;
  return {
    dx * std::cos(robot_theta) + dy * std::sin(robot_theta),
    dy * std::cos(robot_theta) - dx * std::sin(robot_theta),
    point_z * 1000.0 - TORSO_HEIGHT_MM};
}

std::array<double, 3> getElbowPosition(int arm, double theta_1, double theta_2)
{
  // Arm segment lengths
  double l_1 = kShoulderOffsetXMm;
  double l_2 = (arm == RIGHT_ARM) ? -kShoulderOffsetYMagMm : kShoulderOffsetYMagMm;
  double l_3 = kShoulderOffsetZMm;
  double l_4 = kUpperArmLengthMm;
  double l_5 = (arm == RIGHT_ARM) ? -kElbowOffsetYMagMm : kElbowOffsetYMagMm;
  double l_6 = kElbowOffsetXM;

  double sin_theta_1 = std::sin(theta_1);
  double cos_theta_1 = std::cos(theta_1);
  double sin_theta_2 = std::sin(theta_2);
  double cos_theta_2 = std::cos(theta_2);

  double f_1 = l_6 * sin_theta_1;
  double f_2 = l_4 * cos_theta_2;
  double f_3 = l_5 * sin_theta_2;
  double f_4 = f_2 - f_3;
  double f_5 = cos_theta_1 * f_4;
  double position_x = l_1 + f_1 + f_5;

  f_1 = l_5 * cos_theta_2;
  f_2 = l_4 * sin_theta_2;
  double position_y = l_2 + f_1 + f_2;

  f_1 = l_6 * cos_theta_1;
  f_2 = sin_theta_1 * f_4;
  double position_z = l_3 + f_1 - f_2;

  return {position_x, position_y, position_z};
}

std::array<double, 3> getWristPosition(int arm, double theta_1, double theta_2)
{
  // Identical formulation to getElbowPosition in the reference implementation.
  return getElbowPosition(arm, theta_1, theta_2);
}

std::array<double, 2> getArmShoulderAngles(int arm, double elbow_x, double elbow_y, double elbow_z)
{
  double l_1 = kShoulderOffsetXMm;
  double l_2 = (arm == RIGHT_ARM) ? -kShoulderOffsetYMagMm : kShoulderOffsetYMagMm;
  double l_3 = kShoulderOffsetZMm;
  double l_4 = kUpperArmLengthMm;
  double l_5 = (arm == RIGHT_ARM) ? -kElbowOffsetYMagMm : kElbowOffsetYMagMm;
  double l_6 = kElbowOffsetXM;

  // Shoulder roll (theta_2)
  double f_1 = elbow_y - l_2;
  double f_2 = std::sqrt(l_4 * l_4 + l_5 * l_5);
  double f_3 = std::asin(f_1 / f_2);
  double f_4 = std::atan(l_5 / l_4);
  double t_2_temp = f_3 - f_4;

  double shoulder_roll;
  if (arm == RIGHT_ARM) {
    if ((t_2_temp + f_4) > (-M_PI / 2.0 - f_4)) {
      shoulder_roll = t_2_temp;
    } else {
      shoulder_roll = -M_PI - f_3 - f_4;
      if (shoulder_roll < -1.5630) {
        shoulder_roll = t_2_temp;
      }
    }
    if (shoulder_roll < -1.58 || shoulder_roll >= -0.0087) {
      shoulder_roll = -0.0087;
    }
  } else {    // LEFT_ARM
    if (t_2_temp + f_4 < M_PI / 2.0 - f_4) {
      shoulder_roll = t_2_temp;
    } else {
      shoulder_roll = M_PI - f_3 - f_4;
      if (shoulder_roll > 1.5630) {
        shoulder_roll = t_2_temp;
      }
    }
    if (shoulder_roll > 1.58 || shoulder_roll <= 0.0087) {
      shoulder_roll = 0.0087;
    }
  }

  // Shoulder pitch (theta_1)
  double n = (l_4 * std::cos(shoulder_roll)) - (l_5 * std::sin(shoulder_roll));
  f_1 = elbow_x - l_1;
  f_2 = elbow_z - l_3;
  f_3 = std::atan2(f_1, f_2);
  f_4 = std::sqrt(f_1 * f_1 + f_2 * f_2 - l_6 * l_6);
  f_4 = std::atan2(f_4, l_6);
  double t_1_1 = f_3 - f_4;

  f_3 = (l_6 * f_1) - (n * f_2);
  f_4 = (l_6 * f_2) + (n * f_1);
  double t_1_2 = std::atan2(f_3, f_4);

  const double nan = std::numeric_limits<double>::quiet_NaN();
  if (t_1_1 < -2.1 || t_1_1 > 2.1) {t_1_1 = nan;}
  if (t_1_2 < -2.1 || t_1_2 > 2.1) {t_1_2 = nan;}

  auto pos_1 = std::isnan(t_1_1) ?
    std::array<double, 3>{std::numeric_limits<double>::infinity(),
    std::numeric_limits<double>::infinity(),
    std::numeric_limits<double>::infinity()} :
  getElbowPosition(arm, t_1_1, shoulder_roll);
  auto pos_2 = std::isnan(t_1_2) ?
    std::array<double, 3>{std::numeric_limits<double>::infinity(),
    std::numeric_limits<double>::infinity(),
    std::numeric_limits<double>::infinity()} :
  getElbowPosition(arm, t_1_2, shoulder_roll);

  double dist_1 = std::sqrt(
    std::pow(pos_1[0] - elbow_x, 2) + std::pow(pos_1[1] - elbow_y, 2) +
    std::pow(pos_1[2] - elbow_z, 2));
  double dist_2 = std::sqrt(
    std::pow(pos_2[0] - elbow_x, 2) + std::pow(pos_2[1] - elbow_y, 2) +
    std::pow(pos_2[2] - elbow_z, 2));

  double shoulder_pitch = (dist_1 <= dist_2 || std::isnan(dist_2)) ? t_1_1 : t_1_2;

  return {shoulder_pitch, shoulder_roll};
}

std::array<double, 2> getPointingAngles(int arm, double x, double y, double z)
{
  const double side = (arm == RIGHT_ARM) ? -1.0 : 1.0;
  // The hand of the straight arm, seen from the shoulder at zero pitch and
  // roll. The forearm leaves the elbow alpha upwards, whatever the elbow yaw.
  const double alpha = degreesToRadians(kElbowRollAxisAngleDeg);
  const double hand_x = kUpperArmLengthMm + kElbowToHandMm * std::cos(alpha);
  const double hand_y = side * kElbowOffsetYMagMm;
  const double hand_z = kElbowToHandMm * std::sin(alpha);

  const double dx = x - kShoulderOffsetXMm;
  const double dy = y - side * kShoulderOffsetYMagMm;
  const double dz = z - kShoulderOffsetZMm;

  // Roll alone sets how far sideways the hand is; pitch then turns it up or
  // down to the point.
  const double sideways = std::hypot(hand_x, hand_y, hand_z) * dy / std::hypot(dx, dy, dz);
  const double limited = std::max(-1.0, std::min(1.0, sideways / std::hypot(hand_x, hand_y)));
  const double roll = side * std::max(
    0.0087, std::min(1.5620, side * (std::asin(limited) - std::atan2(hand_y, hand_x))));
  const double forward = hand_x * std::cos(roll) - hand_y * std::sin(roll);
  const double pitch = std::atan2(hand_z * dx - forward * dz, forward * dx + hand_z * dz);
  return {pitch, roll};
}

double getArmElbowRollAngle(
  int arm, double shoulder_pitch, double shoulder_roll,
  double wrist_x, double wrist_y, double wrist_z)
{
  double l_1 = kShoulderOffsetXMm;
  double l_2 = (arm == RIGHT_ARM) ? -kShoulderOffsetYMagMm : kShoulderOffsetYMagMm;
  double l_3 = kShoulderOffsetZMm;
  double l_4 = kForearmLengthMm;
  double d_3 = kUpperArmLengthMm;
  double z_3 = kElbowOffsetXM;
  double alpha = degreesToRadians(kElbowRollAxisAngleDeg);

  double t_2 = shoulder_roll - M_PI / 2.0;
  double term_3 = ((wrist_x - l_1) * std::sin(shoulder_pitch)) +
    ((wrist_z - l_3) * std::cos(shoulder_pitch)) - z_3;
  double term_4 = ((wrist_z - l_3) * std::sin(shoulder_pitch) * std::sin(t_2)) +
    ((wrist_y - l_2) * std::cos(t_2)) - d_3 -
    ((wrist_x - l_1) * std::sin(t_2) * std::cos(shoulder_pitch));
  double term_2 = (std::sin(alpha) * term_3) + (std::cos(alpha) * term_4);
  double term_1 = (1.0 / l_4) * term_2;

  double elbow_roll;
  if (term_1 > 1.0) {
    elbow_roll = std::numeric_limits<double>::quiet_NaN();
  } else {
    elbow_roll = (arm == RIGHT_ARM) ? std::acos(term_1) : -std::acos(term_1);
  }

  if (arm == RIGHT_ARM) {
    if (elbow_roll > 1.58 || elbow_roll < 0.0087 || std::isnan(elbow_roll)) {
      elbow_roll = 0.0087;
    }
  } else {    // LEFT_ARM
    if (elbow_roll > -0.0087 || elbow_roll < -1.58 || std::isnan(elbow_roll)) {
      elbow_roll = -0.0087;
    }
  }

  return elbow_roll;
}

double getArmElbowYawAngle(
  int arm, double shoulder_pitch, double shoulder_roll, double elbow_roll,
  double wrist_x, double wrist_y, double wrist_z)
{
  double l_1 = kShoulderOffsetXMm;
  double l_2 = (arm == RIGHT_ARM) ? -kShoulderOffsetYMagMm : kShoulderOffsetYMagMm;
  double l_3 = kShoulderOffsetZMm;
  double a_3 = (arm == RIGHT_ARM) ? kWristOffsetYMagMm : -kWristOffsetYMagMm;
  double d_3 = kUpperArmLengthMm;
  double d_5 = kForearmLengthMm;
  double alpha = degreesToRadians(kElbowRollAxisAngleDeg);

  double t_2 = shoulder_roll - M_PI / 2.0;

  double denom_a = d_5 * std::sin(elbow_roll) * std::sin(alpha);
  double denom_b = d_5 * std::sin(elbow_roll);
  if (denom_a == 0.0 || denom_b == 0.0) {
    return 0.0;
  }

  double a_term = (d_3 + (d_5 * std::cos(alpha) * std::cos(elbow_roll)) +
    (std::cos(shoulder_pitch) * std::sin(t_2) * (wrist_x - l_1)) -
    (std::sin(shoulder_pitch) * std::sin(t_2) * (wrist_z - l_3)) -
    (std::cos(t_2) * (wrist_y - l_2))) / denom_a;

  double b_term = ((std::cos(t_2) * std::sin(shoulder_pitch) * (wrist_z - l_3)) + a_3 -
    (std::cos(shoulder_pitch) * std::cos(t_2) * (wrist_x - l_1)) -
    (std::sin(t_2) * (wrist_y - l_2))) / denom_b;

  return std::atan2(a_term, b_term);
}

std::array<double, 2> getArmElbowAngles(
  int arm, double shoulder_pitch, double shoulder_roll,
  double wrist_x, double wrist_y, double wrist_z)
{
  double elbow_roll = getArmElbowRollAngle(
    arm, shoulder_pitch, shoulder_roll, wrist_x, wrist_y,
    wrist_z);
  double elbow_yaw = getArmElbowYawAngle(
    arm, shoulder_pitch, shoulder_roll, elbow_roll, wrist_x,
    wrist_y, wrist_z);
  return {elbow_yaw, elbow_roll};
}

std::array<double, 4> getArmAngles(
  int arm, double elbow_x, double elbow_y, double elbow_z,
  double wrist_x, double wrist_y, double wrist_z)
{
  (void)wrist_x;
  (void)wrist_y;
  (void)wrist_z;
  auto shoulder = getArmShoulderAngles(arm, elbow_x, elbow_y, elbow_z);
  // Elbow angles default to 0.0 here — mirrors the reference implementation,
  // which leaves this computation commented out.
  return {shoulder[0], shoulder[1], 0.0, 0.0};
}

std::array<double, 2> getHeadAngles(double camera_x, double camera_y, double camera_z)
{
  double l_1 = kHeadOffsetXMm;
  double l_2 = kHeadOffsetZMm;
  double l_3 = kCameraOffsetZMm;
  double l_4 = kCameraOffsetXMm;

  double head_yaw = std::atan2(camera_y, (camera_x - l_1));
  double head_pitch = std::asin((l_2 - camera_z) / std::sqrt(l_4 * l_4 + l_3 * l_3)) + std::atan(
    l_4 / l_3);

  if (std::isnan(head_yaw) || head_yaw < -2.1 || head_yaw > 2.1) {
    head_yaw = 0.0;
  }
  if (std::isnan(head_pitch) || head_pitch < -0.71 || head_pitch > 0.6371) {
    head_pitch = 0.0;
  }

  return {head_yaw, head_pitch};
}

}  // namespace pepper_kinematics
