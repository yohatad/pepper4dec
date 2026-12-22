<div align="center">
<h1>Pepper Social Navigation</h1>
</div>

<div align="center">
  <img src="../images/upanzi-logo.svg" alt="Upanzi Logo" style="width:70%; height:auto;">
</div>

The **Pepper Social Navigation** package makes Pepper keep a culturally
appropriate distance from the people it passes, following the Rwandan social
norms of CSSR-Nav (D1.2): personal space when passing someone, and more room
for older people, including the space ahead of them. It adds three things to
pepper_navigation's fastloc Nav2 profile: a people tracker that also knows each
person's facing and age, a social costmap layer, and a social force critic for
the MPPI controller.

## ✨ Key Features
- **People tracker**: world-frame tracks with velocity from Pepper's head
  camera and the RealSense, each person's facing, and their age from
  `age_gender_detection`
- **Social costmap layer** (CSSR-Nav): personal space sized so that passing at
  about 1 m costs little (D1.2 3-1); for older people a wider personal space
  and a zone ahead of them (D1.2 2-27)
- **Social force critic**: MPPI scores its trajectory samples by the social
  force model's potential, against where people will be
- **Same navigation as fastloc**: the social launch adds the layer and the
  critic to `nav2_params_fastloc.yaml` when it starts, so everything else
  drives as the fastloc profile does
- **Switches per norm**, Gazebo trials with people of known ages, and metrics

## ✅ Prerequisites

In the workspace: `pepper_navigation`, `person_detection`, `face_detection`
(for ages), `dec_interfaces`, `image_decompressor`; and
`ros-humble-nav2-mppi-controller`.

```bash
cd ~/ros2_ws
colcon build --packages-up-to pepper_social_nav
source install/setup.bash
```

## 🚀 Running

### With the whole system

```bash
ros2 launch dec_launch dec_system.launch.py nav_profile:=social age_gender:=true
```

`nav_profile:=social` runs `pepper_nav2_social.launch.py` with the people
tracker, and `age_gender_detection` then also estimates people who do not
look at Pepper (`require_mutual_gaze: false`): the social navigation needs the
ages of passers-by, not only of the visitor. Without `age_gender:=true`
everyone gets the same personal space.

### On its own

```bash
ros2 launch pepper_social_nav pepper_nav2_social.launch.py run_tracker:=true
```

The fastloc profile with the social layer and critic; every argument of
`pepper_nav2_fastloc.launch.py` works here too. The switches, all `true` by
default, turn one norm off at a time:

| Argument | Turns off |
|---|---|
| `norm_personal_space:=false` | personal space (D1.2 3-1) |
| `norm_elder_zone:=false` | older people's wider space and the zone ahead of them (D1.2 2-27) |
| `social_force:=false` | the social force critic |

### Perception on another computer

```bash
ros2 launch pepper_social_nav perception_offboard.launch.py
```

Decompresses the RealSense images, runs `person_detection` on them and runs
the tracker; `front:=true` also runs the head camera detector, when dec_launch
(whose `person_detection` already uses that camera) is not running. Only
compressed images travel to that computer, and only `TrackedPeople` comes back.
Both computers need the same `ROS_DOMAIN_ID`, DDS vendor and subnet, and `/tf`,
`/tf_static` and `/joint_states` must reach the tracker.

### In Gazebo

```bash
ros2 launch pepper_gazebo pepper_gazebo.launch.py people:=elder social:=true
```

`people` places people with known ages on the tour's route: `elder` (72,
standing beside the route to stop 2, facing across it), `young` (30, in the
same place), `elder_walking` (68, walking the other way beside that route) or
`young_walking` (30, the same walk). Gazebo
publishes them on `/sim/people` as the tracker would, and the social
navigation reads that topic. The same switches are launch arguments there.

To drive one goal and measure it, start Gazebo with `tour:=false` and:

```bash
ros2 launch pepper_gazebo pepper_gazebo.launch.py tour:=false people:=elder social:=true \
    initial_pose:="0.62 0.02 7"
ros2 run pepper_social_nav social_trial.py --ros-args -p use_sim_time:=true \
    -p pedestrians_topic:=/sim/people -p label:=elder_social -p goal:="[4.28, 0.48, 7.0]"
```

With `elder_walking` or `young_walking`, add `-p sync_period:=68.6` (their
loop's length) so the goal starts as they set off and they pass Pepper halfway.

## 🧠 How it works

### People tracker

Each camera's `person_detection` publishes people as pixels. The tracker turns
each into a position on the floor in `map`, using the camera's pose at the
image's timestamp, then keeps one constant-velocity Kalman filter per person.
Detections are matched to tracks in metres, so a head pan does not break a
track, and the head camera and the RealSense hand a person over from one to
the other in the band where their ranges overlap:

| Source | Topic | Range used |
|---|---|---|
| `front` (head camera) | `/person_detection/data` | 0.4-3.5 m |
| `realsense` | `/person_detection/realsense/data` | 2.0-8.0 m |

A position comes from depth where the camera has it, else from where the ray
through the feet meets the floor, else from where the ray through the top of
the box meets head height. The measurement noise is set apart along and
across the line of sight, so a detection whose range is poor still sharpens
the person's bearing. Filtering happens at the image's timestamp and the
track is predicted forward to now, so network and detection delays do not
shift people.

For each track the tracker also publishes:
- **facing**: the walking direction when they move at `walking_speed` or more;
  towards Pepper when `face_detection` has seen their face within
  `face_timeout`; the last walking direction for `facing_hold` after they stop;
  otherwise unknown;
- **age**: the latest estimate from `age_gender_detection` for the person's
  `person_label_id` (front camera tracks; `age_estimates` in the source),
  kept for the track's life; `older` when it is `older_age` (60) or more;
- **audience**: someone close behind Pepper while
  `/behavior_controller/tour_active` is true, left out of `~/bystanders`, the
  set the layer and the critic avoid. behavior_controller does not publish
  that topic yet, so everyone is a bystander.

### Social costmap layer

`pepper_social_nav::ProxemicLayer`, in both costmaps before the inflation
layer. For every bystander it adds, with the shapes in `cssr_costs.hpp`:

- **Personal space**: `252 · exp(−g² / 2σ²)`, where `g` is the gap between
  Pepper's outline and the person's (centre distance minus `person_radius` and
  Pepper's inscribed radius). σ is chosen so the cost is `passing_cost` (10)
  at a gap of `passing_distance` (1 m): passing at about 1 m costs little,
  passing closer costs fast. Ahead of someone walking, distances count up to
  `walking_front_scale` (2) times shorter, reached at 1.2 m/s, so Pepper does
  not cut across their path.
- **Older people**: their gap is divided by `elder_space_scale` (1.2), and
  when their facing is known a rectangle ahead of them, `elder_zone_length`
  deep and `elder_zone_width` wide (2 m × 2 m), costs `elder_zone_cost` (180)
  more.

Costs add up to at most 252, `nav2_costmap_2d`'s highest non-obstacle cost:
people are a cost to avoid, never a wall, so the planner still finds a way
past someone standing in a doorway. People arrive in `map` and are
transformed into each costmap's frame.

### Social force critic

`SocialForceCritic` adds to each MPPI trajectory sample the mean, over its
horizon, of the social force model's potential `A·B·exp((r − d)/B)` at the
distance `d` from each person, with each person moved along their velocity to
the sample's time (starting from the age of the message). Positions behind a
person count `lambda` (0.35) as much as positions ahead of them.

Both the layer and the critic stop adding cost when the people topic is older
than `message_timeout` (1 s); the lidar-based collision monitor works
regardless.

## 🖥️ ROS Interface

### `people_tracker`

| Topic | Type | Direction | Description |
|---|---|---|---|
| `/person_detection/data`, `/person_detection/realsense/data` | `dec_interfaces/PersonDetection` | in | Detections per camera |
| `/camera/front/camera_info`, `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | in | Intrinsics, frame and timestamp |
| `/face_detection/age_gender_results` | `dec_interfaces/AgeGender` | in | Age estimates by person label |
| `/face_detection/data` | `dec_interfaces/FaceDetection` | in | Faces seen, for facing |
| `/behavior_controller/tour_active` | `std_msgs/Bool` | in | Enables the audience split |
| `~/pedestrians` | `dec_interfaces/TrackedPeople` | out | Everyone |
| `~/bystanders` | `dec_interfaces/TrackedPeople` | out | Everyone but the audience |
| `~/markers` | `visualization_msgs/MarkerArray` | out | People, velocities, ages for RViz |

Parameters: `config/people_tracker.yaml`.

### Nav2 plugins

| Plugin | In | Reads |
|---|---|---|
| `pepper_social_nav::ProxemicLayer` (`social_layer`) | both costmaps | `/people_tracker/bystanders` |
| `SocialForceCritic` | MPPI's critics | `/people_tracker/bystanders` |

Their parameters, documented: `config/nav2_social_overlay.yaml`.
`pepper_social_nav.social_params` adds them to a Nav2 parameter file.

## 📊 Measuring it

`social_metrics.py` records until Ctrl-C while Pepper is driven;
`social_trial.py` sends one goal and records until it ends. Both write
`~/.ros/social_metrics_<label>.json`:

| Metric | Meaning |
|---|---|
| `min_distance_m`, `min_distance_older_m` | closest approach (centres) to anyone, to an older person |
| `intimate_zone_s`, `personal_zone_s` | seconds within 0.45 m and 1.2 m of someone |
| `elder_zone_s` | seconds in the zone ahead of an older person |
| `path_length_m`, `duration_s` | from the first motion |
| `moving_s`, `stopped_s` | turning in place counts as stopped |
| `collision_monitor_interventions`, `collision_monitor_s` | times the collision monitor started to stop or slow the controller's command, and for how long |

```bash
ros2 run pepper_social_nav social_metrics.py --ros-args -p label:=social
```

`social_trial.py` also writes the goal's outcome and the tracks of Pepper and
the people.

## 🧪 Tests

```bash
colcon test --packages-select pepper_social_nav
colcon test-result --verbose --test-result-base build/pepper_social_nav
```

The cost shapes (`test_cssr_costs`), the tracker's geometry and facing rule,
the parameter overlay against pepper_navigation's fastloc file, the metrics'
zone, and lint.

## 📁 Package Structure

```
pepper_social_nav/
├── config/
│   ├── people_tracker.yaml          # camera sources, filter, facing, ages
│   └── nav2_social_overlay.yaml     # social_layer and SocialForceCritic
├── include/pepper_social_nav/
│   ├── cssr_costs.hpp               # the layer's cost shapes
│   ├── people_tracker.hpp
│   ├── proxemic_layer.hpp
│   └── social_force_critic.hpp
├── src/
│   ├── people_tracker.cpp           # ranging, Kalman filter, facing, ages
│   ├── people_tracker_node.cpp
│   ├── proxemic_layer.cpp           # costmap layer plugin
│   └── social_force_critic.cpp      # MPPI critic plugin
├── pepper_social_nav/
│   ├── social_params.py             # fastloc parameters + the overlay
│   └── metrics.py                   # what the scripts measure
├── launch/
│   ├── pepper_nav2_social.launch.py # Nav2 with social navigation
│   └── perception_offboard.launch.py# decompression, detection, tracker
├── rviz/social_nav.rviz
├── scripts/
│   ├── record_people_bag.sh         # recording people for the tracker
│   ├── social_metrics.py
│   └── social_trial.py
└── test/
```

## 💡 Support

- Issues: [pepper4dec GitHub repository](https://github.com/yohatad/pepper4dec/issues)
- Contact: <a href="mailto:yohatad123@gmail.com">yohatad123@gmail.com</a>

## 📜 License
Copyright (C) 2026 Upanzi Network
Licensed under the BSD-3-Clause License.
