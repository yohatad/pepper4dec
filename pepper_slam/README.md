<div align="center">
<h1>Pepper SLAM and Mapping</h1>
</div>

<div align="center">
  <img src="../images/upanzi-logo.svg" alt="Upanzi Logo" style="width:70%; height:auto;">
</div>

Mapping, odometry and localization bringup for the Pepper sensor rig: a
Unitree L2 lidar (`/points`, `/imu/data`) and a RealSense (RGB, aligned depth,
IMU). The package ships launch files, parameters and a few C++ glue nodes (the
odom bridges, cloud filters and wheel-odometry TF); the estimators themselves
(FAST-LIO, Point-LIO) are upstream packages launched by name.

## 🎬 Demo

https://github.com/user-attachments/assets/ee16bd38-b184-47ee-bdbe-cf9557ad9f97

*Mapping with FAST-LIO and pose-graph loop closure (`fastlio_lc_l2`) on a
recorded 503 m run: about 32 minutes of driving, sped up 16× to 2 minutes. RViz
(`rviz/slam_complete.rviz`) shows the raw and loop-closed maps, the occupancy
grid, and Pepper's head and RealSense camera views.*

## 📊 Results

<div align="center">
  <img src="../images/lio_trajectories.png" alt="Odometry trajectories on the 503 m run against the loop-closed FAST-LIO reference" width="900">
</div>

Over the same 503 m run, FAST-LIO odometry's position error against the
loop-closed reference is 0.07 m RMS (0.16 m at worst), against 18.3 m RMS
(53.2 m at worst) for Pepper's fused wheel and IMU odometry.

## ✨ Key Features
- **ROS2 Native**: Built for ROS2 Humble
- **LIO odometry**: FAST-LIO or Point-LIO on the Unitree L2, bridged to a gravity-levelled `odom`
- **Divergence guard**: optionally rejects LIO poses the base cannot physically produce
- **Mapping**: FAST-LIO odometry with pose-graph (`fastlio_lc_pgo`) loop closure
- **Prior-map localization**: standalone FAST-LIO and Point-LIO localizers for testing outside Nav2
- **Sensor rig TF**: one static `base_footprint -> l2lidar_frame -> camera` chain shared by every launch file

## ✅ Prerequisites

- **ROS 2 Humble**
- **`fast_lio`** and/or **`point_lio`**, plus **`fastlio_lc_pgo`** for mapping,
  built from source in the same workspace
- The **Unitree L2** (`l2lidar_node`) and **RealSense** (`realsense2_camera`)
  drivers: `ros2 launch dec_launch dec_robot.launch.py` brings both up

## 🛠️ Installation

```bash
cd ~/ros2_ws
colcon build --packages-select pepper_slam
source install/setup.bash
```

## 🚀 Running

```bash
source ~/ros2_ws/install/setup.bash
```

### Sensor rig TF

Every launch file below nests `pepper_sensor_tf.launch.py`, which publishes
the static `base_footprint -> l2lidar_frame -> camera` chain. Run it alone
only when using the drivers by themselves (recording a bag, looking at
`/points`):

```bash
ros2 launch pepper_slam pepper_sensor_tf.launch.py
```

| `scope` | Publishes | Use for |
|---|---|---|
| `mount` (default) | the rig mount edges only | the real robot, and bags that recorded `/tf_static` |
| `all` | the mount edges plus the RealSense-internal edges | older bags with an empty `/tf_static` |

On the robot `realsense2_camera` publishes its own internal edges, so `all`
there gives them two publishers and the last one silently wins.

### Odometry

```bash
ros2 launch pepper_slam fastlio_odometry.launch.py      # FAST-LIO
ros2 launch pepper_slam pointlio_odometry.launch.py     # Point-LIO
```

Both start the estimator plus `lio_odom_bridge`, which publishes
`odom -> base_footprint`. Use these, not `fast_lio`'s own `mapping.launch.py`,
which lacks the rig TF and hangs with no error. There is no loop closure: use
the mapping path below for a map worth keeping.

- `bridge_level_frame` (default `true`): publishes a gravity-levelled `odom`
  above the estimator's tilted `lio_init`. Set it `false` whenever PGO or
  AMCL owns `odom`'s parent, or `odom` gets two parents.
- `guard_enable` (default `false`): rejects poses implying motion the base
  cannot perform, carries the pose on wheel odometry meanwhile, and publishes
  `/localization/wheel_trust_scale` and `/diagnostics`. Thresholds are in
  `pepper_slam_configuration.yaml`. `pointlio_odometry.launch.py` does not forward it; set
  it on the bridge node there.

### Mapping

Mapping is FAST-LIO odometry with pose-graph loop closure (radius search,
ICP-verified, optimized in GTSAM), in `fastlio_lc_pgo`. From a bag:

```bash
ros2 launch pepper_slam fastlio_lc_bag.launch.py save_directory:=~/Lidar/run_l2_lc/pgo_output/
```

`save_directory` is required (no default). When the bag finishes, write the
map with `ros2 service call /pgo_batch_optimize std_srvs/srv/Trigger`; see
`fastlio_lc_pgo`'s own README for the full option list. The same run also
builds the 2D occupancy grid on `/projected_map` (octomap).

### Localization against a prior map

For testing the localizer without Nav2; `pepper_navigation`'s fastloc and
pointloc profiles start these themselves.

```bash
ros2 launch pepper_slam fastlio_localization.launch.py
ros2 launch pepper_slam pointlio_localization.launch.py
```

Both include the rig TF and default `use_sim_time:=false`; pass `true` only
when replaying a bag with `--clock`.

### Recording bags

```bash
ros2 bag record -a -o my_bag
```

Check with `ros2 bag info my_bag` that `/tf_static` has a count above 0: the
bag then carries the rig transforms. `-a` includes 30 Hz colour; name topics
explicitly for long sessions.

### Bag replay

The files in `launch/bag_test/` wrap a live launch file with
`use_sim_time:=true` and replay-only settings. Launch them by file name only:
the `bag_test/` prefix fails with "not found".

| Bag entry point | Wraps |
|---|---|
| `fastlio_odometry_bag` / `pointlio_odometry_bag` | `fastlio_odometry` / `pointlio_odometry` |
| `fastlio_lc_bag` / `pointlio_lc_bag` | `fastlio_lc_pgo`'s `fastlio_lc_l2` / `pointlio_lc_l2` |

Localization and navigation need no wrapper; they take `use_sim_time`
directly.

```bash
ros2 bag play <bag> --clock --read-ahead-queue-size 2000
```

- **Replay `/tf`:** it carries Pepper's body chain, including the head-camera
  frames. Older bags may also carry a wheel-odometry `odom -> base_footprint`
  edge that fights the bridge; check with `view_frames` before trusting one.
- **Rig transforms:** every wrapper defaults `publisher:=urdf scope:=all`
  and republishes the whole rig, so any bag replays, with or without
  `/tf_static`. A bag's own copy sits at t=0, so `--start-offset` skips it.
  Pass `publisher:=none` only to replay a bag's recorded rig, from the start.
- **Backgrounding the player:** add `--disable-keyboard-controls`, or SIGTTIN
  stops it.

## 🧭 Frames

| Frame | Published by | Notes |
|---|---|---|
| `pepper_odom` | `naoqi_driver2` | wheel odometry; deliberately **not** named `odom` |
| `lio_init` | FAST-LIO / Point-LIO | the estimator's world frame, tilted by the sensor mount |
| `odom` | `lio_odom_bridge` | gravity-levelled parent of `lio_init`; Z-up |
| `map` | the PGO bridge or AMCL | whichever layer owns the loop-closure correction |
| `map` | `fastlio_localization` / `pointlio_localization` | publishes `map -> base_footprint` directly, with no `odom` edge |

Only one node may publish a frame's parent. `FRAMES.md` has the full frame
contract.

## ⚙️ Configuration

`config/pepper_slam_configuration.yaml` holds every node's parameters, one
section per node; a launch argument such as `guard_enable:=true` overrides it
for one run. The estimators' configurations are `fast_lio`'s
`config/l2_rsimu.yaml` and `point_lio`'s `config/l2lidar_rsimu.yaml`.

The rig geometry and calibration live in `urdf/sensor_rig.xacro`. The
estimators' extrinsics and `fastlio_lc_pgo`'s `sc_lidar_height` are copied
from it by hand: after a recalibration, update them too
(`test_rig_consistency.py` fails until they agree).

## 📁 Package Structure

```
pepper_slam/
├── config/
│   └── pepper_slam_configuration.yaml  # every node's parameters
├── launch/
│   ├── pepper_sensor_tf.launch.py      # static rig TF, nested by everything else
│   ├── fastlio_odometry.launch.py      # FAST-LIO odometry + bridge
│   ├── pointlio_odometry.launch.py     # same, for Point-LIO
│   ├── lio_odom_bridge.launch.py       # the bridge alone, for an estimator started elsewhere
│   ├── fastlio_localization.launch.py  # standalone prior-map localization
│   ├── pointlio_localization.launch.py # same, for Point-LIO
│   ├── view_rig.launch.py              # the rig in RViz
│   └── bag_test/                       # bag-replay wrappers
├── rviz/                               # RViz configs
├── src/                                # the C++ nodes, plus lib/ (shared, ROS-free code)
├── test/                               # tests and launch snapshots
├── urdf/                               # the rig description (the calibration source of truth)
└── FRAMES.md                           # the frame contract in full
```

Saved maps live in `pepper_navigation/`, which uses them.

## 🧪 Testing

```bash
cd ~/ros2_ws
colcon test --packages-select pepper_slam
colcon test-result --verbose
```

Besides the linters, this covers the divergence guard, the cloud filters, the
rig's consistency with the estimator configs, and the frame contract (on the
benchmark bag). Tests that need the LIO packages or the bag skip without them.

## 💡 Support

For issues or questions:
- Create an issue on the [pepper4dec GitHub repository](https://github.com/yohatad/pepper4dec/issues)
- Contact: <a href="mailto:yohatad123@gmail.com">yohatad123@gmail.com</a>

## 📜 License
Copyright (C) 2025 Carnegie Mellon University Africa
Licensed under the BSD-3-Clause License. See individual package licenses for details.
