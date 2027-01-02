<div align="center">

# Pepper4DEC: Autonomous Humanoid Guide Platform

<img src="images/upanzi-logo.svg" alt="Upanzi Logo" width="480px">

[![CI](https://github.com/yohatad/pepper4dec/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/yohatad/pepper4dec/actions/workflows/ci.yml)
![ROS 2 Humble](https://img.shields.io/badge/ROS_2-Humble-blue)
![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-green)

</div>

Pepper4DEC is a ROS 2 Humble stack that lets a SoftBank Pepper humanoid work autonomously as a guide in a public space. The robot navigates between points of interest on a Nav2 stack with interchangeable localization backends, detects and tracks visitors, engages whoever makes eye contact, holds LLM-backed dialogue about what it is showing, and drives speech, gaze and gestures from a single behavior tree, with no operator in the loop.

<div align="center">

[Demos](#-demos) · [Overview](#-overview) · [Hardware](#️-hardware-setup) · [Architecture](#️-system-architecture) · [Quick Start](#-quick-start) · [Running](#️-running-the-tour-system) · [Docker](#-docker) · [Testing](#-testing) · [Documentation](#-documentation)

</div>

## 🎬 Demos

<table>
<tr>
<td width="50%">

https://github.com/user-attachments/assets/ee16bd38-b184-47ee-bdbe-cf9557ad9f97

</td>
<td width="50%" valign="top">

**Mapping the CMU-Africa space**

Pepper maps the building on a 503 m run with its Unitree L2 lidar, using FAST-LIO with pose-graph loop closure. About 32 minutes of driving, sped up 16×.

The view shows the raw and loop-closed 3D maps, the occupancy grid, and Pepper's head and RealSense cameras.

Details and results: [pepper_slam](pepper_slam/README.md)

</td>
</tr>
</table>

<!-- To add a demo: drag the video into the text box of a GitHub issue and copy the
     https://github.com/user-attachments/assets/... link it makes. Copy the <tr> block
     above and put the link alone on its own line, with blank lines around it, so that
     GitHub shows a player. The table cell sets the size: GitHub ignores a width on
     the video itself. -->

## 📋 Overview

Pepper4DEC is built as a configurable platform rather than a one-off demo. Everything that defines a deployment is data, not code:

- **The mission** - a BehaviorTree.CPP XML selected by parameter (`dec_Tour.xml`, `lab_tour.xml`, ...)
- **The venue** - an environment knowledge base describing locations and exhibits (`decEnvironmentKnowledgeBase.yaml`, `labEnvironmentKnowledgeBase.yaml`)
- **The dialogue domain** - a JSON knowledge base and system prompt behind the RAG conversation manager
- **The cultural register** - `cultureKnowledgeBase.yaml`, governing greetings, gestures and engagement norms

Repointing the robot at a new venue, or at a different front-of-house role such as a receptionist or information desk, is a matter of supplying new data files. The reference deployment runs guided tours of the Upanzi Digital Experience Center (DEC).

## 🖥️ Hardware Setup

<div align="center">
<table>
<tr>
<td align="center" width="50%">
<img src="images/Full_pepper_image.jpg" alt="Pepper with the sensor collar and onboard compute" width="290px"><br>
<em>Pepper carrying the sensor collar and the onboard compute board at the waist</em>
</td>
<td align="center" width="50%">
<img src="images/Lidar_and_RealSense.jpg" alt="Unitree L2 lidar and Intel RealSense on the sensor collar" width="290px"><br>
<em>The 3D-printed collar: Unitree L2 lidar above the Intel RealSense, both facing forward</em>
</td>
</tr>
</table>
</div>

## 🏗️ System Architecture

<div align="center">
<img src="images/System_arch.png" alt="System Architecture" width="1200px">
</div>

The system is built on **ROS2 (Humble)** and follows a modular architecture with specialized packages handling different aspects of robot behavior and perception. Most nodes are **managed lifecycle nodes**, sequenced `unconfigured → active` by a `nav2_lifecycle_manager` instance in `dec_launch`.

### **Core Control Packages**
- **`behavior_controller`** - Mission orchestrator built on **BehaviorTree.CPP v4** + **BehaviorTree.ROS2**. Loads a mission as an XML behavior tree (`data/dec_Tour.xml`, `data/asr_cm_tts_pipeline.xml`, …) and dispatches ROS2 actions to speech, gesture, navigation, conversation, and face-detection nodes; publishes BT state for live Groot2 visualization
- **`animate_behavior`** - Idle/social body animation at 30 Hz with exponential smoothing, plus a synchronized face-LED cascade
- **`conversation_manager`** - RAG dialogue manager (ChromaDB vector store + any OpenAI-compatible LLM) exposed as a ROS2 action, with conversation memory and NAOqi prosody-tagged output
- **`gesture_execution`** - Deictic (pointing), iconic, bowing and nodding gestures with Bézier interpolation, IK, and joint-limit validation
- **`speech_event`** - Whisper ASR with Silero VAD, a front end before VAD (beamforming over the four head microphones, hum removal), voice activity while Pepper speaks (its own voice cancelled from the microphones), and optional SRP-PHAT sound-source localization on Pepper's 4-mic array
- **`text_to_speech`** - Streaming TTS across five backends (naoqi_ros, kokoro_local/pepper, elevenlabs_local/pepper) with sentence queueing and automatic mic muting
- **`tablet_display`** (not a ROS package) - The web page on Pepper's tablet during a tour (views, Yes/No buttons, subtitles), installed on the robot with its `install_on_robot.sh`

### **Perception & Attention Packages**
- **`face_detection`** - Real-time face detection, head pose estimation, and mutual gaze detection (SixDRepNet), plus age/gender estimation (MiVOLO) for persons exhibiting mutual gaze — two lifecycle nodes, `face_detection` and `age_gender_detection`, in one package
- **`person_detection`** - YOLO-based person detection and ByteTrack multi-person tracking for scene understanding
- **`overt_attention`** - Unified head-attention controller: engaged faces → detected faces → Boolean Map Saliency peaks, with inhibition of return

### **Navigation & Localization**
- **`pepper_slam`** - 3D mapping and odometry backends: FAST-LIO / Point-LIO lidar-inertial mapping and odometry on the Unitree L2, with pose-graph loop closure (`fastlio_lc_pgo`). Launch files, parameters and bridge nodes; the estimators themselves are upstream packages
- **`pepper_navigation`** - Nav2 stack (path planning, obstacle avoidance, collision-monitor safety layer) localizing by default with FAST-LIO against a prior 3D map (`fastlio_localization`). The localization backend is a launch-time profile behind shared costmaps and tuning, so alternatives can be swapped in and compared directly

Localization-only deployments get their `map → base_footprint` pose (`/localization/pose`) from **`fast_lio`**'s `fastlio_localization` node; `gesture_execution` consumes that pose for pointing IK.

### **Infrastructure & Utilities**
- **`dec_launch`** - System launch files, lifecycle sequencing, and startup configurations
- **`dec_interfaces`** - Custom ROS2 message, service, and action definitions
- **`dec_common`** - Shared C++ utilities: the camera lifecycle node base class, the ByteTrack multi-object tracker, and ROS2 parameter-loading helpers

<details>
<summary><b>More on face detection, the behavior controller and navigation</b> (inputs, outputs, algorithms)</summary>

#### **Face Detection System**
- **Algorithms**: SixDRepNet for head pose estimation, MiVOLO for age/gender estimation
- **Features**: Multi-face detection, mutual gaze evaluation; optional age/gender estimation (`age_gender:=true`; behavior_controller then adapts its wording and volume to the visitor's age group, and says "sir"/"madam" only with `gendered_address: true`) for tracked persons exhibiting mutual gaze within range, smoothed across repeated estimates
- **Input**: RGB-D streams from RealSense or Pepper cameras
- **Output**: `/face_detection/data` (face centroids, dimensions, gaze status) from the `face_detection` node; `/face_detection/age_gender_results` (`dec_interfaces/AgeGender`) from the separate `age_gender_detection` node
- **Performance**: Real-time processing with GPU acceleration support

#### **Behavior Controller**
- **Function**: Mission orchestrator, built on BehaviorTree.CPP v4 / BehaviorTree.ROS2
- **Input**: XML behavior trees in `behavior_controller/data/`, plus culture and environment knowledge bases (YAML)
- **Coordination**: Dispatches ROS2 actions to speech, TTS, gesture, navigation, conversation and face-detection nodes
- **Adaptation**: Intent-aware routing — the `ConversationManager` BT node exposes `intent`/`confidence` output ports the tree branches on
- **Tooling**: Publishes BT state for live Groot2 visualization

#### **Navigation System**
- **Mapping** (`pepper_slam`): FAST-LIO / Point-LIO 3D lidar-inertial mapping and odometry on the Unitree L2, with pose-graph loop closure
- **Localization** (`pepper_navigation`): FAST-LIO against a prior 3D map via `fastlio_localization` by default; other backends are selectable as launch-time profiles sharing the same costmaps and tuning (see [pepper_navigation/README.md](pepper_navigation/README.md))
- **Odometry**: wheel odometry (`/pepper_odom` from `naoqi_driver2`), LIO odometry
- **Path Planning**: Nav2 with 3D voxel costmaps consuming the L2's 360° `PointCloud2` directly, no flattening step
- **Safety**: An independent collision monitor gates every velocity command straight off the lidar, bypassing the costmaps
- **Integration**: Full coordination with the behavior controller

</details>

## 🚀 Quick Start

### Prerequisites
- **ROS2 Humble** or newer
- **Python 3.10+**
- **Pepper Robot** (or simulation environment)
- **Intel RealSense Camera** (for perception modules)
- **Unitree L2 Lidar** + the `l2lidar_node` driver (for LIO odometry and lidar-based localization)
- **NVIDIA GPU (CUDA)** - optional; accelerates the ONNX-based perception nodes (`face_detection`, `age_gender_detection`, `person_detection`), and run on it by default, falling back to the CPU automatically if it is unavailable. ROS's `onnxruntime_vendor` is CPU-only, so the build uses the official ONNX Runtime GPU release that step 2 installs

### Installation

1. **Clone this repository and its sibling dependencies**

Several dependencies are not on the ROS index and must be cloned alongside this
repo (this is the same list the CI workflow installs — see
[`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

```bash
cd ~/ros2_ws/src
git clone https://github.com/yohatad/pepper4dec.git

# Pepper / NAOqi (libqi, libqicore and the meshes come from apt, below)
git clone https://github.com/yohatad/naoqi_bridge_msgs2.git naoqi_bridge_msgs
git clone https://github.com/yohatad/naoqi_driver2.git

# Behavior trees (BehaviorTree.CPP itself comes from apt, through rosdep below)
# Fork with two crash fixes in RosActionNode (upstream humble + two commits)
git clone -b pepper4dec https://github.com/yohatad/BehaviorTree.ROS2.git
```

<details>
<summary>Already cloned <code>BehaviorTree.ROS2</code> from upstream? Switch it to the fork</summary>

If `src/BehaviorTree.ROS2` was already cloned from upstream
(`BehaviorTree/BehaviorTree.ROS2`), switch it to the fork rather than
re-cloning. Without the fixes, `behavior_controller` aborts with
`UnknownGoalHandleError` when an action node is halted before the server
answers its next goal (e.g. a second tour in a row), and crashes
(SIGSEGV) when a cancelled goal's late result arrives as the node sends
its next goal; its `HaltingAnActionNodeBeforeItsSecondGoalIsAnsweredIsSafe`,
`ALateResultOfACanceledGoalDoesNotCrashTheNextGoal` and `test_bt_scenarios`
tests fail:

```bash
cd ~/ros2_ws/src/BehaviorTree.ROS2
git remote rename origin upstream
git remote add origin https://github.com/yohatad/BehaviorTree.ROS2.git
git fetch origin && git switch -c pepper4dec --track origin/pepper4dec
cd ~/ros2_ws && colcon build --packages-select behaviortree_ros2 behavior_controller
```

</details>

The lidar stack additionally needs the L2 driver (`l2lidar_node`, publishing
`/points` + `/imu/data`) and the LIO packages referenced by
`pepper_slam`/`pepper_navigation`: `fast_lio`, `point_lio`, and optionally
`fastlio_lc_pgo`. These are only required for the lidar-based
navigation profiles.

2. **Install the remaining dependencies and build**

The NAOqi libraries and the Pepper/NAO meshes are installed from apt, as in the
Docker image, not built from source: they are pinned, rarely change, and take
a long time to compile. rosdep would pull in `naoqi_libqi` and `naoqi_libqicore`
for `naoqi_driver2` anyway; the meshes are only needed to show the robot model
in RViz.

```bash
sudo apt install -y ros-humble-naoqi-libqi ros-humble-naoqi-libqicore \
  ros-humble-nao-meshes ros-humble-pepper-meshes

cd ~/ros2_ws
rosdep update
rosdep install --from-paths src --ignore-src -r -y
# GPU ONNX Runtime for face_detection / person_detection (see step 5)
src/pepper4dec/scripts/install_onnxruntime_gpu.sh
colcon build --symlink-install
source install/setup.bash
```

3. **Set Up Python Environments**

Most perception/actuation packages (`animate_behavior`, `behavior_controller`, `face_detection`, `gesture_execution`, `overt_attention`, `person_detection`) are C++ and need no Python environment. Each Python package runs in its own virtual environment under `~/ros2_ws/.venvs/`: its launcher in `scripts/` finds the interpreter through `~/ros2_ws/.venvs/venv_map.sh` (the repository's copy is [`docker/venv_map.sh`](docker/venv_map.sh)). Each package's README gives the install commands; pinned lockfiles used by the Docker image live in [`docker/requirements/`](docker/requirements/).

| venv (`venv_map.sh`) | Used by | GPU stack it bundles |
|---|---|---|
| `sound` (`VENV_SOUND`) | `speech_event`; also the CUDA/cuDNN of `face_detection` and `person_detection` (step 5) | torch 2.5.1+cu121, CTranslate2 4.6 (faster-whisper), ONNX Runtime GPU 1.23.2, CUDA 12.1, cuDNN 9.1 |
| conversation (`VENV_LANGUAGE_MODEL`) | `conversation_manager` | torch 2.9, CUDA 12.8, cuDNN 9.10 |
| `tts_virtual_env` (`VENV_TEXT_TO_SPEECH`) | `text_to_speech` | torch 2.11, CUDA 13, cuDNN 9.19 |
| `gesture_generator` (`VENV_GESTURE_GENERATOR`) | `gesture_generator` | torch 2.5.1+cu121, CUDA 12.1, cuDNN 9.1 (see its README) |

Each venv carries its own CUDA and cuDNN (the `nvidia-*` pip packages), and each node is its own process, so they only clash through a shared library path. To keep it that way:

- Never copy `nvidia-*` libraries from one venv into another, and install torch with its pinned index URL: an unpinned install (or a package that depends on a newer torch) replaces the venv's CUDA 12 libraries with CUDA 13 ones and leaves a mix of cuDNN versions behind. Check with `pip list | grep nvidia`: one CUDA major version per venv.
- Do not put a venv's `nvidia/*/lib` on the global `LD_LIBRARY_PATH` (`~/.bashrc`). The only place that sets it is `speech_event`'s launcher, for its own process: CTranslate2 looks cuDNN up at run time and would otherwise load the system one.
- A system cuDNN (`libcudnn9` from apt, in `/lib/x86_64-linux-gnu`) is found by anything that looks cuDNN up at run time without its own path. Its version differs between machines (9.6 on the test PC, 9.29 on the robot laptop), so a node that works on one machine and fails with a cuDNN symbol error on another is usually picking it up.
- Changing the `sound` venv's CUDA or cuDNN also changes what `face_detection` and `person_detection` use (step 5).
- CUDA 13 venvs need an NVIDIA driver of the 580 series or later (the robot laptop has 595). The L40S server's driver (550) runs CUDA 12 only.

4. **Download Model Files**
   - Run `src/pepper4dec/scripts/fetch_models.sh`: it downloads the ONNX models from [cssr4africa/dec_models](https://huggingface.co/cssr4africa/dec_models) into their `models/` directories (`face_detection/models/`, `person_detection/models/`, `speech_event/models/`) and checks their SHA-256
   - person_detection's re-identification model is not on Hugging Face yet: see [person_detection's README](person_detection/README.md#re-identification-on-another-machine-lab-laptop-jetson) to copy or build it (without it, person IDs are track IDs)
   - `models/` directories are **gitignored** — no weights are committed
   - Provenance and licensing for every pretrained model is recorded in [MODELS.md](MODELS.md); note that several are GPL-3.0/AGPL-3.0

5. **GPU inference for the perception nodes**

   `face_detection` and `person_detection` run on the GPU by default. ROS's `onnxruntime_vendor` is a CPU-only ONNX Runtime, so `scripts/install_onnxruntime_gpu.sh` (step 2) downloads the official ONNX Runtime **1.23.2** GPU release into `~/ros2_ws/.deps`, and `dec_common`'s `dec_find_onnxruntime()` builds the two packages against it (the build prints `ONNX Runtime: <path> (GPU)`). The nodes find the CUDA 12 and cuDNN 9 libraries in the `sound` venv (step 3) through their RPATH, so `LD_LIBRARY_PATH` needs no CUDA entries; without that venv, a CUDA 12 toolkit and cuDNN 9 on `LD_LIBRARY_PATH` also work.

   They fall back to the CPU, with a warning saying why, when there is no GPU or CUDA cannot start. Without the GPU release the build falls back to `onnxruntime_vendor` and warns; to switch an existing build over, run the script and rebuild with `colcon build --packages-select dec_common face_detection person_detection --cmake-force-configure`. `ONNXRUNTIME_ROOT` overrides the release location. Do **not** copy GPU libraries into `/opt/ros/humble/opt/onnxruntime_vendor`: an apt upgrade replaces the core library with the CPU build, and a CUDA provider from one build loaded by another crashes (`CUDNN_FE failure 11`).

## ▶️ Running the Tour System

### Basic Launch
```bash
# Source the workspace
source ~/ros2_ws/install/setup.bash

# Launch the complete system (requires all dependencies and robot hardware)
ros2 launch dec_launch dec_system.launch.py

# Pick a different Nav2 localization profile
ros2 launch dec_launch dec_system.launch.py nav_profile:=amcl

# Perception + behavior only, without the Nav2 stack
# (fastlio_localization still comes up standalone, so /localization/pose exists)
ros2 launch dec_launch dec_system.launch.py enable_navigation:=false
```

Navigation defaults to the `fastloc` profile: FAST-LIO localizing against a prior 3D map. Other localization backends are selectable with `nav_profile:=`; see [pepper_navigation/README.md](pepper_navigation/README.md) for the full list and their trade-offs.

### Component-Based Launch
For development and testing, individual components can be launched:

1. **Launch Perception System** (shared camera + person/face detection + attention)
```bash
ros2 launch overt_attention attention_system.launch.py
```

2. **Launch Behavior Controller**
```bash
ros2 launch behavior_controller behavior_controller.launch.py
```

3. **Launch LIO odometry** (FAST-LIO or Point-LIO on the Unitree L2)
```bash
ros2 launch pepper_slam fastlio_odometry.launch.py
ros2 launch pepper_slam pointlio_odometry.launch.py
```

4. **Launch Nav2** (fastloc profile; other profiles are listed in [pepper_navigation/README.md](pepper_navigation/README.md))
```bash
ros2 launch pepper_navigation pepper_nav2_fastloc.launch.py
```

5. **Replay a recorded bag** (static TF for sensors, no robot required)
```bash
ros2 launch dec_launch bag_static_tf.launch.py
```

### Configuration
Each package contains configuration files in their `config/` directories:
- `behavior_controller/config/behavior_controller_configuration.yaml` - Mission parameters and active scenario
- `face_detection/config/face_detection_configuration.yaml` - Perception settings
- `pepper_slam/config/` and `pepper_navigation/config/` - SLAM, costmap and Nav2 tuning
- Gesture, attention, speech and TTS parameters in their respective package configs

## 🐳 Docker

A CUDA-capable image and a Compose file are provided; the Dockerfile builds a
separate venv per Python node (see its header for the rationale). The image
includes the ONNX Runtime GPU release, so the perception nodes use the GPU when
the NVIDIA Container Toolkit is installed on the host, and the CPU otherwise.
The build also downloads the ONNX models from
[cssr4africa/dec_models](https://huggingface.co/cssr4africa/dec_models) with
`scripts/fetch_models.sh`.

```bash
cp .env.example .env             # DISPLAY, ROS_DOMAIN_ID, API keys
docker compose build             # requires a loaded SSH agent for the private fork
docker compose up pepper4dec
docker compose --profile viz up  # adds rviz2
docker compose --profile dev up  # live-mounts the source over the image
```

## 🧪 Testing

Every push to `main` or `devel` builds the workspace and runs the full suite in CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)): the tests of all 14 packages, plus `ament_flake8`, `ament_pep257` and `ament_copyright` linting.

```bash
cd ~/ros2_ws
colcon test --packages-select dec_common person_detection   # or any subset
colcon test-result --verbose
```

Coverage by tier:

- **Unit, C++ (gtest)** - ByteTrack multi-object tracking, Pepper arm kinematics and joint-limit clamping, the animate_behavior motion math, behavior-tree utilities and knowledge-base validation, Boolean Map Saliency, age/gender temporal smoothing, camera-topic and pixel-to-angle helpers, COCO class filtering
- **Unit, Python (pytest)** - the LIO divergence guard, the map-leveling frame contract, sound-localization geometry, the speech front end DSP (beamforming, hum removal), LLM response parsing, TTS audio helpers, and a drift check on the Nav2 parameter sections shared across localization profiles
- **Integration, CSSR4Africa bags** - `face_detection`, `person_detection` and `overt_attention` (with face detection on colour and depth) replay the CSSR4Africa RealSense test recordings (single and multiple people, mutual gaze, two lighting conditions) at the recorded 15 fps and check what each node reports and that it keeps up with the camera. They need the GPU (Installation step 5) and the bags, which `scripts/fetch_test_bags.sh` downloads (about 370 MB, into `~/ros2_ws/bags/cssr4africa`) from the [ROS 2 copy](https://huggingface.co/cssr4africa/dec_unit_test_data_files) of the [CSSR4Africa test recordings](https://huggingface.co/cssr4africa/cssr4africa_unit_tests_data_files). The ROS 2 bags keep every topic, including aligned depth and camera info; `scripts/convert_cssr4africa_bags.sh` rebuilds them from the ROS 1 originals
- **Integration, speech event bags** - `speech_event` replays two voice activity sessions recorded on Pepper (interruptions, backchannels and quiet trials while Pepper speaks) through the node's front end, echo canceller and Silero, and checks how many interruptions it hears and how often it would stop Pepper by mistake. `scripts/fetch_test_bags.sh` downloads them (about 435 MB) from the same repository; run the test in the sound venv (see `speech_event/README.md`)

Tests that need an optional dependency (ONNX model weights, `pyroomacoustics`, ChromaDB) skip cleanly when it is absent, so the suite passes on a bare CI runner and exercises everything on a full workstation.

## 📚 Documentation

Detailed documentation is available:
- **Package-specific READMEs** in each package directory
- **Configuration guides** in config directories
- **Model provenance and licensing**: [MODELS.md](MODELS.md)
- **API documentation**: `ros2 interface show dec_interfaces/`
<!-- - **Deliverable reports**: [DEC4Africa Deliverables](https://dec4africa.github.io/deliverables/) -->

## 🎓 Background

Developed at Carnegie Mellon University Africa as a spin-off of the **Culturally Sensitive Social Robotics for Africa (CSSR4Africa)** project. The DEC deployment replaces repetitive, human-led walkthroughs of the center's Digital Public Infrastructure demo (biometric enrollment with MOSIP, financial transactions with MIFOS, and subsidy validation with UPMS) and doubles as a testbed for culturally aware human-robot interaction: visitor interactions are logged to support research on cross-cultural behavior modeling and adaptive dialogue management in public spaces.

## ❓ Support

For issues or questions:
- **Contact**: 
  - [yohatad123@gmail.com](mailto:yohatad123@gmail.com)

## 📜 License
Copyright (C) 2025 Carnegie Mellon University Africa
Licensed under the BSD-3-Clause License. See individual package licenses for details. Third-party pretrained model weights are **not** covered by this license — see [MODELS.md](MODELS.md).
