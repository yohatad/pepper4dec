<div align="center">
<h1>Gesture Execution for Pepper Robot</h1>
</div>

<div align="center">
  <img src="../images/upanzi-logo.svg" alt="Upanzi Logo" style="width:70%; height:auto;">
</div>

The **Gesture Execution** package is a ROS2 action server that executes various types of gestures on the Pepper humanoid robot. It provides an action server interface for executing deictic (pointing), iconic (predefined arm motions), bowing, and nodding gestures with smooth Bézier interpolation for natural motion. The system includes real-time feedback on gesture execution progress and comprehensive visualization support for debugging.

## ✨ Key Features
- **ROS2 Native**: Built for ROS2 Humble with action-based interface
- **Multiple Gesture Types**: Supports deictic, iconic, bowing, nodding, and head-shaking gestures
- **Bézier Interpolation**: Smooth motion with continuous velocity and acceleration profiles
- **Inverse Kinematics**: Calculates joint angles for pointing to specific 3D locations
- **Joint Limit Safety**: Validates all motions against robot joint limits
- **RViz2 Visualization**: Publishes markers for visualizing pointing gestures
- **Real-time Feedback**: Provides elapsed time feedback during gesture execution

## ✅ Prerequisites
- **ROS2 Humble** or newer
- **Pepper Robot** or simulator with NAOqi bridge
- **dec_interfaces** package for action definitions

## 🛠️ Installation

### Package Installation

```bash
cd ~/ros2_ws
colcon build --packages-up-to gesture_execution
source install/setup.bash
```

## 🔧 Configuration

Configuration is managed via `config/gesture_execution_configuration.yaml`, declared as
ROS2 parameters in the constructor and read in `on_configure()` (`deictic_hold_s` at
every gesture). The top-level key is the node name (`gesture_action_server`):

| Parameter | Description | Default | Shipped configuration |
|-----------|-------------|---------|-----------------------|
| `verbose_mode` | Enable detailed logging and debugging | `false` | `true` |
| `deictic_hold_s` | Seconds a deictic gesture keeps pointing, within its `gesture_duration`; can be changed while running | `3.0` | `3.0` |

Override at launch or inspect at runtime:

```bash
ros2 run gesture_execution gesture_execution \
  --ros-args --params-file config/gesture_execution_configuration.yaml
ros2 param get /gesture_action_server verbose_mode
```

Gesture definitions and topic mappings always load from fixed paths (`data/gesture.yaml`,
`data/pepper_topics.yaml`) — not configurable via parameters.

### Gesture Definitions

Gestures are defined in `data/gesture.yaml` with the following structure:
```yaml
gestures:
  wave:
    joints: ["RArm"]
    joint_angles:
      RArm:
        - [1.7410, -0.09664, 1.6981, 0.09664, -0.05679]  # Waypoint 1
        - [0.0414, -0.7725, 1.4900, 0.5236, 0.0]          # Waypoint 2
    times:
      RArm: [1.0, 2.0]  # Timing for each waypoint
```

### Topic Mappings

Robot topics are configured in `data/pepper_topics.yaml`:
```yaml
topics:
  joint_angles: "/joint_angles_trajectory"
  wheels: "/cmd_vel"
  joint_states: "/joint_states"
  robot_pose: "/localization/pose"
```

## 🚀 Running

```bash
# Source the workspace
source ~/ros2_ws/install/setup.bash

# Run the gesture execution node (Action Server)
ros2 run gesture_execution gesture_execution
```

This is an `rclcpp_lifecycle::LifecycleNode` (node name `gesture_action_server`); the action server
and subscriptions don't exist until it's configured and activated. Neither this nor
`launch/gesture_execution.launch.py` transitions it automatically — either drive it manually
(`ros2 lifecycle set /gesture_action_server configure` then `... activate`), or launch the whole
stack via `dec_launch`'s `dec_system.launch.py`, which drives these transitions through
`nav2_lifecycle_manager`.

## 🖥️ ROS Interface

### Subscribed Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/joint_states` | `sensor_msgs/JointState` | Current joint positions |
| `/tf_nav` (remapped `/tf`), `/tf_static` | `tf2_msgs/TFMessage` | `map -> base_footprint`, the robot pose for pointing, read when a deictic goal runs (as Nav2 sees it) |
| `/localization/pose` | `nav_msgs/Odometry` | Fused map->base_footprint robot pose for IK, used when TF has no recent `map -> base_footprint` (older than 1 s, or no navigation) |

### Published Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/joint_angles_trajectory` | `naoqi_bridge_msgs/JointAnglesTrajectory` | Joint angle trajectory commands |
| `/gesture_execution/visualization` | `visualization_msgs/Marker` | RViz2 visualization markers |
| `/gesture_execution/head_busy` | `std_msgs/Bool` (latched) | True while a gesture moves the head or the camera with it (deictic, nod, head_shake, bow, iconic with `Leg`); `overt_attention` leaves the head alone meanwhile |

### Action Servers

| Action | Type | Description |
|--------|------|-------------|
| `/gesture_execution` | `dec_interfaces/action/Gesture` | Main gesture execution interface |

## 🔌 Action Interface

**Action Type:** `dec_interfaces/action/Gesture`

### Goal

| Field | Type | Description |
|-------|------|-------------|
| `gesture_type` | string | "deictic", "iconic", "bow", "nod", "head_shake" |
| `gesture_name` | string | Name of predefined gesture (for iconic gestures) |
| `gesture_duration` | int64 | Total time of the gesture in ms (1000-12000); 0 = default (below) |
| `bow_nod_angle` | int64 | Angle for bowing/nodding in degrees; for `nod`, the total swing; for `head_shake`, the first swing |
| `location_x` | float64 | X coordinate for pointing, in the map (meters) |
| `location_y` | float64 | Y coordinate for pointing, in the map (meters) |
| `location_z` | float64 | Height for pointing, above the floor (meters) |

`gesture_duration` is the whole gesture, for every type (`include/gesture_execution/gesture_timing.h`):
iconic gestures are scaled to it, keeping their rhythm, but never played faster than 2x their own
timing in `data/gesture.yaml` (a shorter request plays at that limit, with a warning); deictic, bow,
nod and head_shake go out and back within it. A deictic gesture points for `deictic_hold_s`
(configuration, 3 s) of it: with 6000 ms, 1.5 s out, 3 s pointing, 1.5 s back. The hold is shortened
when the gesture is too short for it. `0` means the default: an iconic gesture's own timing (`wave`
8.2 s, `welcome` 5.0 s, `shake` 11.0 s), 2 s for deictic, bow, nod and head_shake.

A deictic gesture points with the arm on the target's side, the hand open and the palm up
(CSSR4Africa D1.2 2-6, `deictic_shape` PALM_UPWARDS). `welcome` raises both hands with a slight
bow, 10 degrees (`bow_extent_greeting`). behavior_controller's tours turn Pepper so that the
exhibit is on its right, as D1.2 2-8 asks for the right hand.

### Result

| Field | Type | Description |
|-------|------|-------------|
| `success` | bool | Whether execution succeeded |
| `message` | string | Status message |
| `actual_duration_seconds` | float32 | Actual duration of gesture execution |

### Feedback

| Field | Type | Description |
|-------|------|-------------|
| `elapsed_seconds` | float32 | Elapsed time during gesture execution |

## 👋 Gesture Types

### 1. Deictic Gestures (Pointing)
Points to a specific 3D location in the environment using inverse kinematics.

```bash
ros2 action send_goal /gesture_execution dec_interfaces/action/Gesture \
  "{gesture_type: 'deictic', gesture_name: '', gesture_duration: 4000, bow_nod_angle: 0, \
    location_x: 2.0, location_y: 1.5, location_z: 0.8}"
```

### 2. Iconic Gestures (Predefined Arm Motions)
Executes predefined arm motions from gesture.yaml:
- `welcome` - Welcome gesture (both arms, palms open, + leg)
- `wave` - Wave gesture (right arm, palm open)
- `shake` - Handshake gesture (right arm)

```bash
ros2 action send_goal /gesture_execution dec_interfaces/action/Gesture \
  "{gesture_type: 'iconic', gesture_name: 'wave', gesture_duration: 0, bow_nod_angle: 0, \
    location_x: 0.0, location_y: 0.0, location_z: 0.0}"
```

### 3. Bowing Gestures
Bows the robot forward at a specified angle (5-45°).

```bash
ros2 action send_goal /gesture_execution dec_interfaces/action/Gesture \
  "{gesture_type: 'bow', gesture_name: '', gesture_duration: 5000, bow_nod_angle: 30, \
    location_x: 0.0, location_y: 0.0, location_z: 0.0}"
```

### 4. Nodding Gestures
Nods the robot's head around where it is looking (so a nod to a visitor at the side stays on them):
down and up, swinging by the specified angle in total (5-30°; 40 % down, 60 % up), once, or twice
if the duration is 2.4 s or more, and back.

```bash
ros2 action send_goal /gesture_execution dec_interfaces/action/Gesture \
  "{gesture_type: 'nod', gesture_name: '', gesture_duration: 2600, bow_nod_angle: 23, \
    location_x: 0.0, location_y: 0.0, location_z: 0.0}"
```

### 5. Head-Shaking Gestures
Shakes the head around where it is looking: three swings, the first by the specified angle (5-30°),
and back, like NAOqi's own `No_3` (20°). (The type
is `head_shake`; `shake` is the handshake.)

```bash
ros2 action send_goal /gesture_execution dec_interfaces/action/Gesture \
  "{gesture_type: 'head_shake', gesture_name: '', gesture_duration: 2200, bow_nod_angle: 20, \
    location_x: 0.0, location_y: 0.0, location_z: 0.0}"
```

## 📁 Package Structure

```
gesture_execution/
├── config/
│   └── gesture_execution_configuration.yaml  # ROS2 parameters
├── data/
│   ├── gesture.yaml                          # predefined iconic gesture definitions
│   └── pepper_topics.yaml                    # topic name overrides
├── include/
│   └── gesture_execution/
│       ├── gesture_execution_interface.h     # shared class/struct declarations
│       └── gesture_pepper_kinematics.h
├── launch/
│   └── gesture_execution.launch.py
├── src/
│   ├── gesture_execution_application.cpp     # node entry point, action server
│   ├── gesture_execution_implementation.cpp  # trajectory generation + execution
│   ├── gesture_pepper_kinematics.cpp         # IK helpers for deictic gestures
│   └── gesture_test_visualization.cpp        # RViz2 marker publishing (optional)
├── CMakeLists.txt
├── package.xml
└── README.md
```

## 🏗️ Architecture

The gesture execution system uses Bézier interpolation for smooth motion:

1. **Action Goal**: Receive gesture parameters via ROS2 Action Server
2. **Gesture Validation**: Validate parameters against constraints and joint limits
3. **Trajectory Generation**: Calculate joint trajectories using Bézier interpolation
4. **Feedback Thread**: Start real-time feedback publishing of elapsed time
5. **Motion Execution**: Publish joint trajectories to robot controllers
6. **Visualization**: Publish RViz2 markers for deictic gestures (optional)
7. **Result**: Return success/failure status with actual duration

### Joint Coordinate System
1. ShoulderPitch
2. ShoulderRoll
3. ElbowYaw
4. ElbowRoll
5. WristYaw

### Safety Limits
- **Shoulder Pitch**: ±2.0857 rad (±119.5°)
- **Shoulder Roll**: Right: -1.5621 to -0.0087 rad, Left: 0.0087 to 1.5621 rad
- **Head Yaw**: ±2.0857 rad (±119.5°)
- **Head Pitch**: -0.7068 to 0.6371 rad (-40.5° to 36.5°)
- **Bowing Angle**: 5-45 degrees
- **Nodding Angle**: 5-30 degrees
- **Gesture Duration**: 1000-5000 milliseconds

## 🧪 Testing

```bash
cd ~/ros2_ws
colcon test --packages-select gesture_execution
colcon test-result --verbose
```

Runs unit tests for the forward and inverse kinematics helpers.

To see gesture targets in RViz, run `ros2 run gesture_execution gesture_test_visualization`
and add a Marker display on `/gesture_execution/visualization` (fixed frame `base_link`).

## 💡 Support

For issues or questions:
- Create an issue on the [pepper4dec GitHub repository](https://github.com/yohatad/pepper4dec/issues)
- Contact: <a href="mailto:yohatad123@gmail.com">yohatad123@gmail.com</a>

## 📜 License
Copyright (C) 2025 Carnegie Mellon University Africa
Licensed under the BSD-3-Clause License. See individual package licenses for details.
