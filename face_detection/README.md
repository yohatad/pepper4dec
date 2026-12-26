<div align="center">
<h1>Face and Mutual Gaze Detection and Localization</h1>
</div>

<div align="center">
  <img src="../images/upanzi-logo.svg" alt="Upanzi Logo" style="width:70%; height:auto;">
</div>

The **Face and Mutual Gaze Detection and Localization** package detects multiple faces and evaluates their mutual gaze in real-time by subscribing to image topics. It publishes an array of detected faces and their mutual gaze status to the `/face_detection/data` topic. Each entry includes the label ID, centroid coordinates, bounding box dimensions, and mutual gaze status.

## ✨ Key Features
- **ROS2 Native**: Built for ROS2 Humble
- **Gold-YOLO + SixDRepNet**: Gold-YOLO face detection with SixDRepNet head-pose estimation
- **Person Detection Integration**: Uses YOLO-based person detection to locate faces
- **Mutual Gaze Detection**: Evaluates engagement based on head pose angles
- **Real-time Processing**: Processes synchronized RGB-D camera streams
- **Multi-camera Support**: RealSense and Pepper camera support
- **ROS2 Bag Compatible**: Optional camera launch for use with recorded data

## ✅ Prerequisites
- **ROS2 Humble** or newer
- **CUDA-capable GPU** (recommended for optimal performance; falls back to CPU automatically)
- **Intel RealSense camera** (if using RealSense) with USB 3.0 connection

## 🛠️ Installation

### Package Installation

```bash
cd ~/ros2_ws
colcon build --packages-up-to face_detection person_detection
source install/setup.bash
```

### Model Files

Place the required ONNX model files in `models/`:
- `face_detection_goldYOLO.onnx` - face detector weights
- `face_detection_sixdrepnet360.onnx` - head-pose estimator weights
- `face_detection_mivolo_agegender.onnx` - age/gender estimator weights (only for `age_gender:=true`)

## 🔧 Configuration

The main parameters, from `config/face_detection_configuration.yaml`
(`ros2 param get/set /face_detection <name>` also works at runtime); the file lists
the rest (timeouts, depth source) with comments:

| Parameter | Description | Value |
|-----------|-------------|-------|
| `camera` | `pepper`, `realsense` or `video` | `pepper` |
| `use_compressed` | Use compressed image topics | `false` |
| `face_detection_confidence` | Face-detection confidence threshold | `0.90` |
| `sixdrepnet_headpose_angle` | Head-pose angle within which a face becomes mutual gaze (deg) | `20.0` |
| `gaze_exit_angle` | Angle past which an engaged face stops being mutual gaze (deg) | `25.0` |
| `gaze_smoothing_s` | Head-pose angles are averaged over this time first (s) | `0.2` |
| `require_person_detection` | Run only with person detections; `false` = independently | `true` |
| `verbose_mode` | Visualization and detailed logging | `false` |

The `age_gender_detection` node reads `config/age_gender_detection_configuration.yaml` (see [Age and gender estimation](#age-and-gender-estimation)).

## 🚀 Running

```bash
# Source the workspace
source ~/ros2_ws/install/setup.bash

# Launch with default configuration (RealSense camera)
ros2 launch face_detection face_detection.launch.py

# Using ROS2 bag data (disable camera launch)
ros2 launch face_detection face_detection.launch.py launch_camera:=false

# With age and gender estimation (off by default)
ros2 launch face_detection face_detection.launch.py age_gender:=true
```

The full system takes the same option: `ros2 launch dec_launch dec_system.launch.py age_gender:=true`
starts the node and adds it to the lifecycle manager's list.

## Age and gender estimation

`age_gender_detection` estimates the age and gender of a person who looks at Pepper (mutual gaze,
within `max_depth_m`) with MiVOLO, from the face and body crops. With `require_mutual_gaze: false`
it estimates anyone whose face it sees within `max_depth_m`, which social navigation
(`pepper_social_nav`) needs to know who is older among the people Pepper drives past. It runs only with `age_gender:=true`,
and reads the camera face_detection reads: the launch file sets its `image_topic` and
`use_compressed` from face_detection's `camera` and `use_compressed`.

The estimates are published and logged. behavior_controller uses them only through its
`GetVisitorProfile` node (wording for children and older visitors, optionally a quieter voice for
older ones, and "sir"/"madam" only with `gendered_address: true`; see its README). The log lets
them be compared with what visitors report:

- **`/face_detection/age_gender_results`** (`dec_interfaces/AgeGender`), after each estimate:
  the person's ID (person_detection's), the median age and the more likely gender with its mean
  probability over the person's last 5 estimates (`gender_confidence`, 0.5 = cannot tell), and the
  number of estimates so far.
- **`~/.ros/age_gender/age_gender_<start time>.csv`**, one line per estimate: time, person ID, depth,
  this estimate's age and probability of male, and the smoothed age, gender and confidence. Numbers
  only, no images. `estimate_log_directory: ""` turns it off.

A person looking at Pepper is estimated every `min_estimate_interval_sec` (0.5 s) until 5 estimates
are in, so behavior_controller has several within seconds, then every `re_estimate_interval_sec`
(30 s). On the
CSSR4Africa recordings the model's probability of male tops out at about 0.997, so confident
estimates all show that value.

| Parameter | Description | Value |
|-----------|-------------|-------|
| `max_depth_m` | Estimate only people closer than this (m) | `4.0` |
| `require_mutual_gaze` | Estimate only people looking at Pepper | `true` |
| `re_estimate_interval_sec` | Time between estimates of a person once 5 are in (s) | `30.0` |
| `estimate_log_directory` | Where the CSV goes; `""` = no log | `~/.ros/age_gender` |
| `verbose_mode` | Log each new person, inference run and result | `false` |

`ros2 run face_detection face_detection` runs the node without the launch
file. Either way it starts unconfigured: run
`ros2 lifecycle set /face_detection configure`, then `activate`, or use
`dec_launch`'s `dec_system.launch.py`, which does it for you.

## 🖥️ ROS Interface

### Subscribed Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/camera/color/image_raw` | `sensor_msgs/Image` | Color image from camera |
| `/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | Depth image |
| `/person_detection/data` | `dec_interfaces/msg/PersonDetection` | Person detection results for face localization |

### Published Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/face_detection/data` | `dec_interfaces/msg/FaceDetection` | Detected faces with mutual gaze status |
| `/face_detection/debug` | `sensor_msgs/Image` | Debug RGB image with face detection overlays |
| `/face_detection/depth_debug` | `sensor_msgs/Image` | Debug colorized depth image |

## 📨 Message Structure

### `/face_detection/data` (`dec_interfaces/msg/FaceDetection`)

| Field | Type | Description |
|-------|------|-------------|
| `face_label_id[]` | string[] | Array of face IDs |
| `centroids[]` | `geometry_msgs/Point[]` | Array of centroid coordinates |
| `width[]` | float[] | Array of bounding box widths |
| `height[]` | float[] | Array of bounding box heights |
| `mutual_gaze[]` | bool[] | Array of mutual gaze status |

## 📁 Package Structure

```
face_detection/
├── config/
│   ├── face_detection_configuration.yaml           # ROS2 parameters
│   └── age_gender_detection_configuration.yaml     # ROS2 parameters (age/gender node)
├── data/
│   └── pepper_topics.yaml                          # topic name overrides
├── launch/
│   ├── face_detection.launch.py
│   └── age_gender_detection.launch.py
├── models/
│   ├── face_detection_goldYOLO.onnx                # face detector weights
│   ├── face_detection_sixdrepnet360.onnx           # head-pose estimator weights
│   └── face_detection_mivolo_agegender.onnx        # age/gender estimator weights
├── include/face_detection/
│   ├── face_detection_interface.h                  # node/class declarations
│   └── age_gender_detection_interface.h            # node/class declarations (age/gender node)
├── src/
│   ├── face_detection_application.cpp              # node entry point (main)
│   ├── face_detection_implementation.cpp           # face detection + gaze estimation
│   ├── age_gender_detection_application.cpp        # node entry point (main)
│   └── age_gender_detection_implementation.cpp     # age/gender estimation
├── CMakeLists.txt
├── package.xml
└── README.md
```

The shared `ByteTrack` face tracker (`byte_tracker::ByteTrack`, used in standalone mode when
`require_person_detection` is `false`) lives in `dec_common/include/dec_common/byte_tracker.h`,
not in this package; it moved there once `person_detection` needed the identical implementation.

## 🏗️ Architecture

The face detection system consists of three main components:

1. **Camera Driver**: Provides synchronized RGB-D image streams
2. **Person Detection Node**: Detects persons in the scene using YOLO
3. **Face Detection Node**:
   - Receives person detections from person detection
   - Performs face detection within person bounding boxes
   - Estimates head pose using SixDRepNet
   - Determines mutual gaze based on head pose angles
   - Publishes face detection results

## 🧪 Testing

```bash
cd ~/ros2_ws
colcon test --packages-select face_detection
colcon test-result --verbose
```

Runs unit tests for the age/gender smoothing (median age, mean gender probability over a sliding window), the estimate log, the `age_gender` launch option, and `test_cssr4africa_bags_launch.py`: the real node (RGB-only, without person_detection) is played the five CSSR4Africa face bags at the recorded 15 fps and must answer at least 80% of the frames and report faces, multiple faces and mutual gaze where the recordings show them. Fetch the bags first with `scripts/fetch_test_bags.sh` (from the repository root); the test skips without them or the models. At camera rate it needs the GPU ONNX Runtime (see the top-level README, Installation step 5).

## 💡 Support

For issues or questions:
- Create an issue on the [pepper4dec GitHub repository](https://github.com/yohatad/pepper4dec/issues)
- Contact: <a href="mailto:yohatad123@gmail.com">yohatad123@gmail.com</a>

## 🧠 Pretrained Models
This package's own code is BSD-3-Clause, but the bundled Gold-YOLO face
detector weights are **GPL-3.0** upstream (SixDRepNet360 is MIT, MiVOLO is
Apache-2.0) — see [MODELS.md](../MODELS.md) at the repo root for full
attribution and licensing details on every model used across pepper4dec.

## 📜 License
Copyright (C) 2025 Carnegie Mellon University Africa
Licensed under the BSD-3-Clause License. See individual package licenses for details.
