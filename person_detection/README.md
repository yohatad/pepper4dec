<div align="center">
<h1>Person Detection and Tracking</h1>
</div>

<div align="center">
  <img src="../images/upanzi-logo.svg" alt="Upanzi Logo" style="width:70%; height:auto;">
</div>

The **Person Detection and Tracking** package is a ROS2 package designed to detect and track multiple persons in real-time by subscribing to image topics. It publishes an array of detected persons with their bounding boxes, labels, and tracking IDs to the `/person_detection/data` topic. Each entry includes the label, centroid coordinates, bounding box dimensions, and a unique tracking ID for maintaining identity across frames.

## ✨ Key Features
- **ROS2 Native**: Built for ROS2 Humble
- **YOLO-based Detection**: Uses state-of-the-art YOLO models for person detection
- **ByteTrack Tracking**: Multi-person tracking with ByteTrack algorithm
- **Re-identification**: a person keeps their ID after leaving the view or being hidden, recognised by appearance (OSNet)
- **Real-time Processing**: Processes synchronized RGB-D camera streams
- **Configurable**: Configuration via YAML file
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
colcon build --packages-up-to person_detection
source install/setup.bash
```

### Model Files

Download the required ONNX model files to the `models/` directory:
- `person_detection_yolov11m.onnx` - YOLO11m detection model (or other YOLO variant)
- `person_reid_osnet_x1_0_msmt17.onnx` - OSNet re-identification model (optional: without it, IDs are ByteTrack's track IDs)

### Re-identification on another machine (lab laptop, Jetson)

Re-identification needs one extra model file and a rebuild; the rest (ONNX
Runtime GPU, CUDA) is what person detection already uses. On each machine:

1. **Code and dependencies.** Check out the branch with re-identification and
   install the new ROS dependency, `std_srvs` (usually already there with ROS
   desktop):
   ```bash
   cd ~/ros2_ws
   rosdep install --from-paths src/pepper4dec/person_detection --ignore-src -r -y
   ```
2. **The model**, `person_detection/models/person_reid_osnet_x1_0_msmt17.onnx`
   (8.7 MB, SHA-256 `1eafb2c26cb9504cb168003e8e9a2ed73c730abc18975ebfc7b008718f7c541a`).
   `scripts/fetch_models.sh` does not download it yet. Either copy it from a
   machine that has it:
   ```bash
   scp person_detection/models/person_reid_osnet_x1_0_msmt17.onnx \
     <user>@<machine>:~/ros2_ws/src/pepper4dec/person_detection/models/
   ```
   or build it from the original checkpoint with
   `scripts/export_reid_model.sh` (a few minutes, about 1 GB of downloads into
   a temporary directory, internet and Ubuntu's `python3-venv` needed). An export made with other library
   versions can have a different SHA-256 and still be correct: the script
   checks its output against PyTorch.
3. **Rebuild:**
   ```bash
   colcon build --packages-select person_detection
   ```
4. **Check.** The node logs, when it configures,
   `re-identification on (person_reid_osnet_x1_0_msmt17.onnx, GPU)`. Without
   the model it logs `re-identification unavailable (model file not found: ...)`
   and publishes track IDs, as before. The model tests run only when the file
   is there:
   ```bash
   colcon test --packages-select person_detection --ctest-args -R reid
   colcon test-result --verbose
   ```

## 🔧 Configuration

The main parameters, from `config/person_detection_configuration.yaml`
(`ros2 param get/set /person_detection <name>` also works at runtime); the file lists
the rest (the ByteTrack tracker, the image timeout) with comments:

| Parameter | Description | Value |
|-----------|-------------|-------|
| `camera` | `pepper`, `realsense` or `video` | `pepper` |
| `use_compressed` | Use compressed image topics | `false` |
| `confidence_threshold` | Detection confidence threshold | `0.6` |
| `target_classes` | Classes to detect (or `all`) | `[person]` |
| `verbose_mode` | Real-time visualization in OpenCV windows, and detailed logging | `false` |
| `reid_enabled` | Keep a person's ID across lost tracks (needs the OSNet model) | `true` |
| `reid_similarity_threshold` | Cosine similarity to count as the same person | `0.80` |
| `reid_max_lost_sec` | Forget a person unseen this long (s) | `120.0` |

## 🚀 Running

```bash
# Source the workspace
source ~/ros2_ws/install/setup.bash

# Launch the person_detection node
ros2 launch person_detection person_detection.launch.py
```

> This launch starts **only** the person_detection node. It expects the camera
> images to already be published — from a shared camera brought up by the
> `overt_attention` system (`attention_system.launch.py`), a standalone camera
> driver, or a `ros2 bag`.
>
> The exact topics it subscribes to depend on the `camera` parameter and are
> resolved from [`data/pepper_topics.yaml`](data/pepper_topics.yaml):
>
> | `camera` | RGB topic | Depth topic |
> |----------|-----------|-------------|
> | `pepper` (default) | `PepperFrontCamera` → `/pepper/front/image_raw` | depth disabled for Pepper |
> | `realsense` / `video` | `RealSenseCameraRGB` → `/camera/color/image_raw_custom` | `RealSenseCameraDepth` → `/camera/aligned_depth_to_color/image_raw_custom` |
>
> Edit `pepper_topics.yaml` to point these at whatever your camera source
> actually publishes.

`ros2 run person_detection person_detection` runs the node without the launch
file. Either way it starts unconfigured: run
`ros2 lifecycle set /person_detection configure`, then `activate`, or use
`dec_launch`'s `dec_system.launch.py`, which does it for you.

## 🖥️ ROS Interface

### Subscribed Topics

Topic names are resolved from [`data/pepper_topics.yaml`](data/pepper_topics.yaml)
according to the `camera` parameter (see the table under *Running the Node*).

| Topic (key in `pepper_topics.yaml`) | Type | Description |
|-------|------|-------------|
| RGB (`pepper`: `/pepper/front/image_raw`, `realsense`: `/camera/color/image_raw_custom`) | `sensor_msgs/Image` | Color image from camera |
| Depth (`realsense` only: `/camera/aligned_depth_to_color/image_raw_custom`) | `sensor_msgs/Image` | Depth image (disabled for Pepper) |

### Published Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/person_detection/data` | `dec_interfaces/msg/PersonDetection` | Detected persons with tracking IDs |
| `/person_detection/debug` | `sensor_msgs/Image` | Debug RGB image with detection overlays |
| `/person_detection/depth_debug` | `sensor_msgs/Image` | Debug colorized depth image |

### Services

| Service | Type | Description |
|---------|------|-------------|
| `/person_detection/forget_identities` | `std_srvs/Trigger` | Forget every remembered person (e.g. at the end of a tour); only with re-identification on |

## 📨 Message Structure

### `/person_detection/data` (`dec_interfaces/msg/PersonDetection`)

| Field | Type | Description |
|-------|------|-------------|
| `person_label_id[]` | string[] | Person IDs: with re-identification, the same person keeps one ID across lost tracks; otherwise ByteTrack track IDs |
| `class_names[]` | string[] | Array of class names (always `person`) |
| `class_ids[]` | int32[] | Array of COCO class IDs (always `0`) |
| `confidences[]` | float32[] | Array of detection confidence scores |
| `centroids[]` | `geometry_msgs/Point[]` | Array of centroid coordinates (z = depth in meters) |
| `width[]` | float32[] | Array of bounding box widths |
| `height[]` | float32[] | Array of bounding box heights |

## 📁 Package Structure

```
person_detection/
├── config/
│   └── person_detection_configuration.yaml         # ROS2 parameters
├── data/
│   └── pepper_topics.yaml                          # topic name overrides
├── launch/
│   └── person_detection.launch.py
├── models/
│   ├── person_detection_yolov11m.onnx              # YOLOv11m detector weights
│   └── person_reid_osnet_x1_0_msmt17.onnx          # OSNet re-identification weights
├── include/person_detection/
│   ├── person_detection_interface.h                # node/class declarations
│   ├── identity_gallery.h                          # track -> person identity
│   └── reid_embedder.h                             # OSNet appearance embeddings
├── src/
│   ├── person_detection_application.cpp            # node entry point (main)
│   ├── person_detection_implementation.cpp         # YOLO inference + ByteTrack
│   ├── identity_gallery.cpp
│   └── reid_embedder.cpp
├── CMakeLists.txt
├── package.xml
└── README.md
```

## 🏗️ Architecture

The person detection system consists of two main components:

1. **Camera Driver**: Provides synchronized RGB-D image streams
2. **Person Detection Node**:
   - Receives image streams from the camera
   - Performs person detection using YOLO model
   - Tracks persons across frames using ByteTrack algorithm
   - Publishes person detection results

Tracking uses the shared ByteTrack tracker from `dec_common`; the
[`dec_common` README](../dec_common/README.md#bytetrack-tracker) explains the algorithm.

### Re-identification

ByteTrack matches people only by box position, and drops a track after
`track_buffer` frames (about 1-3 s): a person who leaves the view (Pepper drives
to the next exhibit, turns, or someone walks in front) comes back with a new
track. Re-identification sits on top of the tracker, which is unchanged:

1. A new track, and every known person about once a second, gets an
   appearance embedding: OSNet turns the person's crop into a 512-value
   vector that depends mostly on clothing and build. Crops smaller than
   `reid_min_box_height` or largely covered by another person are skipped.
2. A new track whose embedding matches a person seen in the last
   `reid_max_lost_sec` (cosine similarity at least
   `reid_similarity_threshold`, and clearly better than any other person,
   `reid_margin`) takes that person's ID. Someone already in view can never be
   matched, so two people never share an ID.
3. A track that first appears without a usable crop gets a provisional ID,
   which may still join the right person at its first embedding.

Similar clothes (uniforms, school groups) can be confused, and lighting
changes between rooms lower the similarity. Embeddings stay in memory only:
they are never published or stored, and are forgotten after
`reid_max_lost_sec` unseen, when the node deactivates, and on
`/person_detection/forget_identities`.

## 🧪 Testing

```bash
cd ~/ros2_ws
colcon test --packages-select person_detection
colcon test-result --verbose
```

Runs unit tests for `getClassIndices()`, plus a bag-replay test of the real node:
- `test_cssr4africa_bags_launch.py`: the four CSSR4Africa person bags played at the recorded 15 fps. The node must report a person in at least 85-90% of the frames (the model sees one in nearly all of them) and two or more people in the multiple-people bag. Fetch the bags first with `scripts/fetch_test_bags.sh` (from the repository root); the test skips without them or the model. At camera rate it needs the GPU ONNX Runtime (see the top-level README, Installation step 5).

## 💡 Support

For issues or questions:
- Create an issue on the [pepper4dec GitHub repository](https://github.com/yohatad/pepper4dec/issues)
- Contact: <a href="mailto:yohatad123@gmail.com">yohatad123@gmail.com</a>

## 🧠 Pretrained Models
This package's own code is BSD-3-Clause, but the bundled YOLO11m detector
weights (`person_detection_yolov11m.onnx`) are **AGPL-3.0** upstream, not
BSD — see [MODELS.md](../MODELS.md) at the repo root for full attribution
and licensing details on every model used across pepper4dec.

## 📜 License
Copyright (C) 2025 Carnegie Mellon University Africa
Licensed under the BSD-3-Clause License. See individual package licenses for details.
