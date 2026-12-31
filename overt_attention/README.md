<div align="center">
<h1>Overt Visual Attention System</h1>
</div>

<div align="center">
  <img src="../images/upanzi-logo.svg" alt="Upanzi Logo" style="width:70%; height:auto;">
</div>

The **Overt Visual Attention System** package implements a unified visual attention controller for robot heads. It integrates multiple attention cues including face detection with engagement awareness, bottom-up visual saliency, and optional audio localization to generate natural, human-like head movements. The system prioritizes engaged faces, then detected faces, and finally saliency peaks with inhibition of return (IOR) to prevent repetitive scanning.

## ✨ Key Features
- **ROS2 Native**: Built for ROS2 Humble
- **Multi-modal Attention**: Integrates face detection, visual saliency, and audio cues
- **Engagement Awareness**: Prioritizes faces with mutual gaze (engaged attention)
- **Boolean Map Saliency (BMS)**: Computes bottom-up visual attention
- **Inhibition of Return (IOR)**: Prevents repetitive scanning of the same locations
- **Real-time Processing**: Processes multiple attention cues simultaneously
- **Visualization**: Real-time visualization of attention targets and saliency peaks

## ✅ Prerequisites
- **ROS2 Humble** or newer
- **OpenCV** (C++, via `find_package(OpenCV)`) and **yaml-cpp**
- **Face Detection Node**: Requires the `face_detection` package
- **Camera System**: RGB(-D) camera (RealSense, Pepper camera, or similar)

## 🛠️ Installation

### Package Installation

```bash
cd ~/ros2_ws
colcon build --packages-up-to overt_attention
source install/setup.bash
```

## 🔧 Configuration

The main parameters, from `config/overt_attention_configuration.yaml`
(`ros2 param get/set <node> <name>` also works at runtime). The package has three
nodes, each with its own section; a shared `/**` block sets the camera for all three.
The file lists the rest (head limits and default pose, target-switching and
anti-jitter thresholds, Inhibition of Return tuning, the overlay) with comments:

| Parameter | Node | Description | Value |
|-----------|------|-------------|-------|
| `camera_type` | all | `pepper` or `realsense` | `pepper` |
| `use_compressed` | all | Use compressed image topics | `false` |
| `start_enabled` | `overt_attention` | Attention active at startup | `true` |
| `face_timeout` | `overt_attention` | Time after losing faces before switching to saliency (s) | `2.0` |
| `max_face_distance` | `overt_attention` | Farthest face tracked (m) | `5.0` |
| `max_attention_distance` | `overt_attention` | Ignore faces and persons farther than this (m); without depth (Pepper's camera) the distance is estimated from the box width (`face_width_m`, `person_width_m`); `0` = no limit | `2.0` |
| `person_attention` | `overt_attention` | Follow a person whose face is not detected: aim at the top of their box | `true` |
| `enable_ior` | `overt_attention` | Inhibition of Return: avoid revisiting the same salient spot | `true` |
| `verbose_mode` | `overt_attention` | Log every target switch and head command | `false` |
| `process_hz` | `saliency_node` | Saliency computation rate (Hz) | `1.0` |

Topic names (face detection, saliency, camera, joint angles, target angles) are configured separately
via `data/pepper_topics.yaml`, keyed by `camera_type` (`pepper` vs `realsense`).

## 🚀 Running

```bash
# Source the workspace
source ~/ros2_ws/install/setup.bash

# Launch the complete attention system
ros2 launch overt_attention attention_system.launch.py

# Custom configuration
ros2 launch overt_attention attention_system.launch.py \
  params_file:=/path/to/custom_config.yaml \
  enable_viz:=true
```

## 🖥️ ROS Interface

### Subscribed Topics

Camera/depth/camera-info topics are resolved from `data/pepper_topics.yaml` based on the
`camera_type` parameter. With the default `camera_type: "pepper"`:

| Topic | Type | Description |
|-------|------|-------------|
| `/face_detection/data` | `dec_interfaces/msg/FaceDetection` | Face detection messages (`overt_attention`) |
| `/pepper/front/image_raw` | `sensor_msgs/Image` | RGB image from camera (`saliency_node`, `attention_visualization`) |
| `/camera/aligned_depth_to_color/image_raw_custom` | `sensor_msgs/Image` | RealSense depth image (`saliency_node`, if `use_depth_weighting`; never with Pepper's camera) |
| `/pepper/front/camera_info` | `sensor_msgs/CameraInfo` | Camera intrinsics (`attention_visualization`) |
| `/joint_states` | `sensor_msgs/JointState` | Current head position (`overt_attention`) |
| `/pepper_odom` | `nav_msgs/Odometry` | How far the body has turned (`overt_attention`) |
| `/cmd_vel`, `<action>/_action/status` | `geometry_msgs/Twist`, `action_msgs/GoalStatusArray` | Whether something else drives the base, or a gesture runs (`overt_attention`) |
| `/gesture_execution/head_busy` | `std_msgs/Bool` (latched) | While true a gesture moves the head: no head commands are sent; the tracked face is kept and followed again afterwards |

With `camera_type: "realsense"`, these resolve instead to `/camera/color/image_raw_custom`,
`/camera/aligned_depth_to_color/image_raw_custom`, and `/camera/color/camera_info`. When
`use_compressed: true`, the image/depth subscriptions switch to `sensor_msgs/CompressedImage`.

### Published Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/joint_angles` | `naoqi_bridge_msgs/msg/JointAnglesWithSpeed` | Head joint commands |
| `/cmd_vel_raw` | `geometry_msgs/Twist` | Rotation towards a visitor far to the side (`base_turn_cmd_vel_topic`; off by default) |
| `/overt_attention/target_angles` | `geometry_msgs/msg/Vector3` | Current attention target (yaw, pitch, score) |
| `/overt_attention/saliency_peak` | `std_msgs/msg/Float32MultiArray` | Detected saliency peaks |
| `/overt_attention/visualization` | `sensor_msgs/Image` | Annotated visualization overlay |

### Services

| Service | Type | Description |
|---------|------|-------------|
| `/overt_attention/set_enabled` | `std_srvs/SetBool` | Enable/disable the attention system |
| `/overt_attention/set_base_turn_enabled` | `std_srvs/SetBool` | Allow/forbid turning the body |

## 🔄 Turning the Body

With `base_turn_enabled` (off by default, or the service above, which the tours
use: `SetBodyTurn`), Pepper turns its
body towards a visitor who stays more than 40° to one side for 2.5 s, until
they are within 8° of straight ahead. The head turns back as the body turns, so the
gaze stays on them, and never goes past 60° for a face. Someone walking past does
not start a turn. The body turns at 0.3 rad/s at most and stops if

- nobody is seen for 1.5 s, the odometry stops, or the turn takes too long;
- Nav2 has a goal, or something else publishes `/cmd_vel`;
- attention or turning is switched off.

During a gesture (`/gesture_execution`, `/animate_behavior`) it stands still and
then goes on. The velocity goes to `/cmd_vel_raw`, through Nav2's collision monitor;
without navigation running, set `base_turn_cmd_vel_topic` to `/cmd_vel`.

`scripts/base_turn_fake_driver.py` tries it without the robot, against a fake driver.

## 🔎 Looking for Visitors

The action `/overt_attention/seek_visitors` (`dec_interfaces/SeekVisitors`), which
the tours use at each stop, looks for visitors around where Pepper faces: the head
looks straight ahead, then halfway and all the way to each side (`seek_window_deg`,
60°), holding each step for `seek_step_dwell_s`. At the first face within
attention distance the body turns at once until it faces that person, the head
following, whether or not turning is otherwise on. Nobody by `seek_timeout_s`: the
result is `found: false` and the head looks straight ahead again.

## ⚖️ Attention Prioritization Logic

1. **Engaged Faces**: Faces with mutual gaze receive highest priority (2x bonus)
2. **Detected Faces**: Other faces scored by distance from center, depth, and continuity
3. **Saliency Peaks**: When no recent faces, switches to saliency with IOR cooldown
4. **Inhibition of Return**: Recently visited locations are suppressed to encourage exploration

## 📁 Package Structure

```
overt_attention/
├── config/
│   └── overt_attention_configuration.yaml    # ROS2 parameters
├── data/
│   └── pepper_topics.yaml                    # topic name overrides
├── launch/
│   ├── attention_system.launch.py
│   └── realsense_camera.launch.py
├── include/
│   └── overt_attention/
│       └── overt_attention_interface.h       # shared class/struct declarations
├── src/
│   ├── overt_attention_utilities.cpp         # shared helpers
│   ├── overt_attention_saliency.cpp          # saliency node (BMS)
│   ├── overt_attention_application.cpp       # attention controller entry point (main)
│   ├── overt_attention_implementation.cpp    # attention controller node (OvertAttentionNode)
│   └── overt_attention_visualization.cpp     # visualization node
├── CMakeLists.txt
├── package.xml
└── README.md
```

## 🏗️ Architecture

The overt attention system consists of three main nodes:

1. **Saliency Node**: Computes bottom-up visual attention using Boolean Map Saliency (BMS)
2. **Unified Attention Controller**: Priority-based attention selection with IOR
3. **Visualization Node**: Creates real-time visualization overlay

## 🧪 Testing

```bash
cd ~/ros2_ws
colcon test --packages-select overt_attention
colcon test-result --verbose
```

Runs unit tests for the Boolean Map saliency operator on synthetic images, and the shared helpers, plus `test_cssr4africa_bags_launch.py`: the real `face_detection` (RealSense colour with aligned depth), saliency node and attention controller on the five CSSR4Africa RealSense recordings at 15 fps, with a fixed head pose standing in for Pepper. It checks that faces carry a depth, the saliency peaks, the head joint limits, that the target points at a visible face (median error under 2 deg) and prefers the one in mutual gaze, that nothing is commanded during the face timeout, and the `set_enabled` service. Fetch the bags first with `scripts/fetch_test_bags.sh` (from the repository root); the test skips without them or the face models, and needs the GPU to keep up.

## 💡 Support

For issues or questions:
- Create an issue on the [pepper4dec GitHub repository](https://github.com/yohatad/pepper4dec/issues)
- Contact: <a href="mailto:yohatad123@gmail.com">yohatad123@gmail.com</a>

## 📜 License
Copyright (C) 2025 Carnegie Mellon University Africa
Licensed under the BSD-3-Clause License. See individual package licenses for details.
