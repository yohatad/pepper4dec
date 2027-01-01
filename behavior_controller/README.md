<div align="center">
<h1>Behavior Controller</h1>
</div>

<div align="center">
  <img src="../images/upanzi-logo.svg" alt="Upanzi Logo" style="width:70%; height:auto;">
</div>

The **Behavior Controller** package orchestrates robot behavior on the Pepper robot using [BehaviorTree.CPP v4](https://www.behaviortree.dev/) and [BehaviorTree.ROS2](https://github.com/yohatad/BehaviorTree.ROS2/tree/pepper4dec) (a fork; see Prerequisites). It loads a mission defined as an XML behavior tree and executes it by dispatching ROS2 action calls to speech, gesture, navigation, conversation, and face-detection nodes. At startup it loads a YAML configuration file and two knowledge bases — a culture knowledge base (utility phrases) and an environment knowledge base (locations and tour stops).

## ✨ Key Features
- **ROS2 Native**: Built for ROS2 Humble
- **BehaviorTree.CPP v4**: Mission logic expressed as composable XML behavior trees
- **Intent-aware routing**: The `ConversationManager` BT node exposes `intent` and `confidence` output ports; the `asr_cm_tts_pipeline.xml` tree branches on intent to drive speech, navigation, gesture, or stop behavior accordingly
- **Streaming TTS**: Sentences stream to `/text_to_speech/input` while the LLM generates; the `TTS` BT node blocks until playback is complete
- **Configurable**: Configuration via YAML file; active scenario selectable at runtime
- **Knowledge Base Driven**: Loads location data and cultural phrases from YAML knowledge bases
- **Live tree viewer**: a Groot2-style view of the running tree in a browser (`bt_viewer`), for trees of any size

## ✅ Prerequisites
- **ROS2 Humble** or newer
- **BehaviorTree.CPP v4** (`behaviortree_cpp`)
- **BehaviorTree.ROS2** (`behaviortree_ros2`), built from source from the
  `pepper4dec` branch of the fork
  [`yohatad/BehaviorTree.ROS2`](https://github.com/yohatad/BehaviorTree.ROS2/tree/pepper4dec),
  not upstream. It is upstream `humble` plus one commit that stops a halted
  action node from cancelling its previous, finished goal, which upstream
  turns into an `UnknownGoalHandleError` abort. The Dockerfile and CI already
  clone the fork; to switch an existing upstream clone, see the main
  [README](../README.md#installation)
- **Nav2** (`nav2_msgs`)
- **naoqi_bridge_msgs**
- **dec_interfaces** (custom messages, services, and actions)
- **yaml-cpp**

## 🛠️ Installation

### Package Installation

```bash
cd ~/ros2_ws
colcon build --packages-up-to behavior_controller
source install/setup.bash
```

## 🔧 Configuration

Managed via `config/behavior_controller_configuration.yaml`:

| Parameter | Description | Default Value |
|-----------|-------------|---------------|
| `scenario_specification` | XML behavior tree file name (without `.xml`) in `data/` | `asr_cm_tts_pipeline` |
| `culture_knowledge_base` | YAML file with utility phrases, each put on the BT blackboard under its key (`{welcome_speech}`, …) | `cultureKnowledgeBase.yaml` |
| `environment_knowledge_base` | YAML file with locations, tour stops, and gesture targets; its own `utility_phrases` (the welcome, the tour question) replace the culture file's | `decEnvironmentKnowledgeBase_short.yaml` |
| `visitor_cooldown` | Seconds the tours wait after a goodbye before looking for the next visitor (0: at once) | `15.0` |
| `verbose_mode` | Print per-tick action goals, feedback, and results | `true` |
| `tree_monitor_enabled` | Publish the tree and its node statuses for the live viewer (`bt_viewer`) | `true` |
| `gendered_address` | Say "sir"/"madam" where a phrase has `{title}` (see below) | `false` |
| `title_min_confidence`, `title_min_estimates` | How sure, and how often estimated, a visitor must be for a title | `0.99`, `3` |
| `child_max_age`, `older_min_age` | Age groups in years: child below, older from | `13.0`, `60.0` |
| `older_volume_scale` | Speech volume for an older visitor, relative to the configured one (at most 1.0) | `1.0` |
| `greet_distance` | Greet only someone making eye contact within this distance (m) | `2.0` |
| `notice_distance` | With a `greeting_pose`: from the standby pose (the dock), notice someone making eye contact within this distance (m) and come to the front for them | `6.0` |
| `follow_distance`, `visitor_wait` | At each stop, wait up to `visitor_wait` s (twice) for someone within `follow_distance` m before speaking | `1.5`, `10.0` |
| `tour_time_limit`, `stop_time_limit` | Seconds for a tour (no new stop after it) and for a stop's questions; 0: no limit | `1200.0`, `300.0` |
| `min_battery_percent` | Engage no visitor below this battery charge (naoqi_driver's `/diagnostics`); 0: no check | `20` |
| `tour_log_directory` | `tours.csv` goes here, one line per tour; `""`: no record | `~/.ros/tours` |
| `norm_greeting_bow`, `norm_gratitude_bow`, `norm_respect_bow`, `norm_nod`, `norm_visitor_greets_first`, `norm_right_hand_pointing`, `norm_social_phrases`, `norm_formal_title`, `norm_answer_pause` | One switch per cultural norm (below); `false` gives the behaviour without it, for studies | `true`; `norm_formal_title`, `norm_right_hand_pointing` `false` |
| `language` | `rw`: "Muraho!" with the greeting and "Murakoze!" with the goodbye bow (Kinyarwanda); `en`: "Hello!" and "Thank you!". The rest of the tour is English either way | `en` |
| `tablet` | The tours use the page on Pepper's tablet (below); `false` when it is not installed | `true` |

### The tours and the visitor

`dec_Tour.xml` and `lab_tour.xml` (the same tree) treat the visitor as follows. The lines Pepper says
are utility phrases in `data/cultureKnowledgeBase.yaml`.

- **Greeting**: only someone who makes eye contact within `greet_distance`, and not while the
  battery is below `min_battery_percent` (then the tree waits a minute and checks again).
- **Welcome**: after the greeting, a preamble ("It is nice to meet you. How are you?"), a 4 s
  listen, and "I am well, thank you." if the visitor answered.
- **Tour question**: silence or an unclear answer gets the question once more (with the tablet,
  and "Please press Yes or No on my screen").
- **Groups**: the faces within 3 m are the visitors. With more than one, a phrase `P` with a
  `P_group` variant is said in it ("Are you all still with me?"), the title is the group's, and
  the count goes to conversation_manager (`visitor_count`).
- **Answers**: Pepper starts an answer no sooner than `pause_duration` s after the question was
  heard; time spent recognising and preparing it counts (`WaitSince`).
- **Driving**: "Please follow me", then during the drive (`Navigate`'s `drive_speech`,
  `recovery_speech`, `blocked_speech`): a line a few seconds into a longer drive, one when Nav2
  starts a recovery, "Excuse me, may I pass?" when Pepper has not moved for 6 s. "Here we are" on
  arrival. Not at a stop Pepper is already at.
- **At each stop**: Pepper speaks once someone is within `follow_distance`: a face (by depth, else
  by the size of its box) or a body (by depth, else a box at least 73% of the image height, since
  Pepper's camera gives no depth; measured against RealSense depth, that is about 1.5 m). Nobody within
  `visitor_wait`: "Shall I wait for you?", the same wait again, then a goodbye, and the tour ends.
- **Two failed drives in a row** end the tour with the "cannot continue" apology.
- **After each exhibit** (a stop with a gesture target): "Do you have a question about this, or
  shall we move on?" Pepper listens up to three times, and acts on what it hears
  (`ClassifyTourRequest`): "stop", "that's enough", "I have to go" end the tour; "skip" skips the
  next stop (never the last); "repeat", "say that again" repeat the description; a bare "yes" gets
  "What would you like to know?"; a question goes to conversation_manager and its answer is said
  (at most two per exhibit); "thank you" gets "You are welcome" and a slight bow; "no", "move on"
  or silence: on to the next stop. Sentences of more than
  six words, and any with a question mark, are taken as questions.
- **Before each stop**: someone still there? A face or a person counts (someone looking at an
  exhibit shows no face). If not: wait 5 s while overt attention looks around, ask "Are you still
  with me?", turn round and look behind. Nobody: the tour ends without a word or a wave, and Pepper
  drives back.
- **Time**: no new stop after `tour_time_limit`, no more questions at a stop after
  `stop_time_limit`.
- **Record**: each tour adds a line to `tour_log_directory/tours.csv`: start, length (s), how it
  ended (`completed`, `declined`, `failed`, `visitor_left`, `stopped`, `time_up`), stops shown,
  skipped at the visitor's request and not reached, questions answered. Nothing about the visitor.

### Cultural norms

The tours follow these norms from CSSR4Africa D1.2. Sizes come from `data/cultureKnowledgeBase.yaml`,
whose values are on the tree's blackboard under their own keys (`{bow_extent_greeting}`, ...).

| Switch | What Pepper does (D1.2) | Off |
|---|---|---|
| `norm_visitor_greets_first` | After eye contact it listens `pause_duration` s before greeting, so the visitor can greet first | Greets at once |
| `norm_greeting_bow` | Greets every visitor with both hands raised and a slight bow, `bow_extent_greeting` (2-9, 2-10, 2-16, 2-17) | A wave |
| `norm_nod` | Nods when the visitor agrees to the tour (3-22) and while preparing the answer to a question (3-26) | No nods |
| `norm_gratitude_bow` | A slight bow, `bow_extent_gratitude`, at the goodbye, followed by a wave, and when the visitor says thank you (3-21) | A wave at the goodbye |
| `norm_respect_bow` | A slight bow, `bow_extent_respect`, at a stop whose `cultural_knowledge` has `BowExtentRespect` (3-23) | No bow |
| `norm_right_hand_pointing` | Turns until the exhibit is on its right and points with the right hand (2-8), palm up (2-6, `deictic_shape`) | The nearer hand |
| `norm_social_phrases` | The preamble after the welcome (2-22) and `phrase_social_english` before the goodbye (2-25) | Neither |
| `norm_formal_title` | Where a phrase has `{title}` and no gendered title is said: "honoured guest", for a group "honoured guests" (`title_neutral`, `title_neutral_group`; 2-21); none for a child | No title |
| `norm_answer_pause` | An answer starts no sooner than `pause_duration` s after the question (3-10) | At once |

### Where Pepper waits and greets

Pepper waits at the environment knowledge base's `standby_pose` (the dock, at the DEC) and
says nothing there. With a `greeting_pose`, it drives there for a visitor who made eye contact
and greets them only once they look at it there (nobody within 30 s: back to the standby pose);
the tour starts from there. Without one it greets at the standby pose. The goodbye is said where
the tour ends, and Pepper then drives back to the standby pose without a word.

```yaml
standby_pose:  {x: 12.3, y: 2.3, theta: 90.0}   # the dock
greeting_pose: {x: 11.7, y: 5.6, theta: 90.0}   # the front, optional
```

### Varied wordings

A utility phrase may be a list of wordings instead of one string; each use says the next one in
turn, so the phrases said at every stop ("Please follow me", "Here we are.", "Do you have a
question about this, or shall we move on?") differ from one stop to the next. Age and group
variants (`_child`, `_older`, `_group`) may be lists too. The turn carries on from one tour to the
next; it starts from the first wording when the knowledge base is loaded.

```yaml
    follow_me_speech:
      - "Please follow me"
      - "This way, please."
```

### Per-stop options

Besides its words (`gesture_message_english`, `closing_message_english`), a stop in the
environment knowledge base may have a second project (`second_message_english`, `second_image`),
a line said on the way there (`bridge_message_english`, instead of `drive_speech`), and
`point_at_exhibit: false`: no turn to the booth and no pointing, for a booth right beside the stop;
Pepper says its words facing the visitors.

### Tablet

With `tablet: true` the tours show views on the page on Pepper's tablet (`tablet_display`, which
must be installed on the robot; naoqi_driver shows it): an idle view while Pepper waits, the
welcome, the tour question with Yes and No buttons, the tour, each exhibit's name and picture
(`image` of the stop in the environment knowledge base, a path in the page's folder), and the
goodbye. A stop with a second part (`second_message_english`, said after the closing message)
shows its `second_image` as Pepper starts on it, so the picture follows what Pepper says. A button answers the tour question as speech does, whichever comes first. The titles
are the `tablet_*` phrases of the culture knowledge base; text_to_speech shows what Pepper says
as subtitles.


### Adapting to the visitor's age and gender

With `age_gender:=true` (dec_system.launch.py), face_detection estimates the age and gender of a
visitor who looks at Pepper. The tours' `GetVisitorProfile` node, before the welcome and again
before the tour question, waits up to 2 s for the visitor's estimate and then sets:

- the **age group** (`child`, `adult`, `older`; empty without an estimate): every utility phrase
  `P` that has a variant `P_child` or `P_older` in the knowledge base is said in that variant
  (the welcome and the tour question have them), and every `TTS` sends it to text_to_speech,
  which speaks with that age's voice settings (slower and calmer for an older visitor, livelier
  for a child);
- the **volume**: `older_volume_scale` for an older visitor (1.0 by default, so unchanged), the
  configured volume otherwise;
- the **title**: where a phrase has `{title}`, the culture knowledge base's `title_male` or
  `title_female` ("sir", "madam"), only with `gendered_address: true`, for an adult or older
  visitor estimated at least `title_min_estimates` times at a mean probability of at least
  `title_min_confidence`. Otherwise nothing ("Hello {title}!" is said "Hello!"), or with
  `norm_formal_title: true` "honoured guest" (never to a child).

The estimates have not been checked against what visitors report (face_detection logs them to
`~/.ros/age_gender/` for that). Without them (`age_gender:=false`, the default) Pepper's speech is
neutral, for adults, at the configured volume.

## 🚀 Running

1. **Source the workspace**:
```bash
source ~/ros2_ws/install/setup.bash
```

2. **Bring up the full system** (recommended; this already starts the
   behavior controller as part of the system):
```bash
ros2 launch dec_launch dec_system.launch.py
```
> Set `enable_navigation:=false` to skip the Nav2 navigation/localization stack.

3. **Or run the behavior controller on its own** (for development, once its
   required action servers/topics below are already up):
```bash
ros2 run behavior_controller behavior_controller
```

## 👀 Live Tree Viewer

Free Groot2 monitors trees of up to 20 nodes, and the tours have 118, so the
package has its own live view. `behavior_controller` publishes its tree and
every node status change (`tree_monitor_enabled`, on by default), and
`bt_viewer` draws them in a browser the way Groot2 does:

```bash
ros2 launch behavior_controller behavior_controller.launch.py   # starts bt_viewer too
ros2 run behavior_controller bt_viewer.py                       # or on its own
# then open http://localhost:8070, or http://<robot PC>:8070 from another machine
```

- Boxes by node kind (Control, Decorator, Action, Condition, SubTree), with
  the values given in the XML (the `TTS` text, the `Navigate` goal ...).
- Border by status: running (orange, glowing), success (green), failure
  (red); after BT.CPP resets a node to idle, its last result stays, faded.
- Subtrees open and close by clicking their header; **Follow** opens the
  running branch and keeps it in view. Drag to pan, wheel to zoom, **Fit**.
- Side panel: what is running now and where in the tree, the ports of the
  node you click, and a timestamped log of transitions.

Topics (`std_msgs/String`, JSON): `/behavior_controller/tree` (latched, the
structure) and `/behavior_controller/tree_status` (changes every 100 ms, a
snapshot every 2 s). The page needs no internet access.

## 🖥️ ROS Interface

### Required Action Servers and Topics

The following must be available before the behavior controller starts executing:

| Interface | Type | Package |
|-----------|------|---------|
| `/text_to_speech` | `dec_interfaces::action::TTS` | `text_to_speech` |
| `/conversation_manager` | `dec_interfaces::action::ConversationManager` | `conversation_manager` |
| `/speech_recognition` | `dec_interfaces::action::SpeechRecognition` | `speech_event` |
| `/naoqi_driver/speech_with_feedback` | `naoqi_bridge_msgs::action::SpeechWithFeedback` | `naoqi_bridge` |
| `/animate_behavior` | `dec_interfaces::action::AnimateBehavior` | `animate_behavior` |
| `/gesture_execution` | `dec_interfaces::action::Gesture` | `gesture_execution` |
| `/navigate_to_pose` | `nav2_msgs::action::NavigateToPose` | `nav2` |
| `/spin` | `nav2_msgs::action::Spin` | `nav2` |
| `/tf_nav` (`/tf` without the joint tree) | `map -> base_footprint`, for `TurnTo` | `pepper_navigation` |
| `/face_detection/data` | `dec_interfaces::msg::FaceDetection` (topic) | `face_detection` |
| `/person_detection/data` | `dec_interfaces::msg::PersonDetection` (topic), optional | `person_detection` |
| `/diagnostics` | `diagnostic_msgs::msg::DiagnosticArray` (topic), the battery; optional | `naoqi_driver` |
| `/naoqi_driver/tablet/display`, `/naoqi_driver/tablet/answer` | `std_msgs::msg::String` (topics), the tablet page; optional | `naoqi_driver` |

## 🌳 BT Nodes Reference

All nodes registered in the factory:

| BT Node | ROS2 Interface | Key Ports |
|---------|---------------|-----------|
| `TTS` | `dec_interfaces::action::TTS` (`/text_to_speech`) | `text`, `language` (`rw` for Kinyarwanda, which Kokoro skips) in; `status`, `message` out |
| `ConversationManager` | `dec_interfaces::action::ConversationManager` (`/conversation_manager`) | `prompt`, `visitor_count` in; `response`, `intent`, `confidence`, `status` out |
| `SpeechRecognition` | `dec_interfaces::action::SpeechRecognition` | `wait` in; `transcription`, `status` out |
| `SpeechWithFeedback` | `naoqi_bridge_msgs::action::SpeechWithFeedback` | `say` in; `started`, `bookmark`, `current_word` out |
| `AnimateBehavior` | `dec_interfaces::action::AnimateBehavior` | `behavior_type`, `selected_range`, `duration_seconds` in |
| `StopAnimateBehavior` | `std_srvs::srv::Trigger` (`/animate_behavior/stop`) | — |
| `Gesture` | `dec_interfaces::action::Gesture` | `gesture_type`, `location_x/y/z` in |
| `Navigate` | `nav2_msgs::action::NavigateToPose` (`/navigate_to_pose`); `/text_to_speech` for its lines | `goal_x`, `goal_y`, `goal_theta`, `drive_speech`, `recovery_speech`, `blocked_speech` in |
| `TurnTo` | `nav2_msgs::action::Spin` (`/spin`) | `heading`, or `target_x`, `target_y`; `within_deg`, `right_side`; or `turn_deg` (relative) in |
| `IsRobotNear` | `/tf_nav`, `map -> base_footprint` | `x`, `y`, `within` in |
| `SetOvertAttention` | `std_srvs::srv::SetBool` (`/overt_attention/set_enabled`) | `enabled` in |
| `SetBodyTurn` | `std_srvs::srv::SetBool` (`/overt_attention/set_base_turn_enabled`) | `enabled` in |
| `SetSpeechListening` | `std_srvs::srv::SetBool` (`/speech_event/set_enabled`) | `enabled` in |
| `CheckFaceDetected` | `/face_detection/data` topic | `face_count`, `mutual_gaze` out |
| `IsVisitorDiscovered` | `/face_detection/data`, `/person_detection/data` topics | `timeout`, `max_distance`, `include_persons`, `close_body_height` in |
| `IsMutualGazeDiscovered` | `/face_detection/data` topic | `timeout`, `min_duration`, `max_distance` in |
| `IsBatteryOk` | `/diagnostics` topic | `min_percent` in |
| `ListenForSpeech` | `/speech_event/text` topic | `transcription` out |
| `GetVisitorResponse` | `/speech_event/text` topic | `timeout` in; `visitor_response` out |
| `IsVisitorResponseYes` | `dec_interfaces::action::ConversationManager` | `visitor_response` in; `answer` out: the classified answer (`yes`, `no`, anything else when unclear) |
| `CheckBlackboard` | — (pure blackboard) | `key`, `expected` in |
| `SetBlackboardValue` | — (pure blackboard) | `key`, `value` in |
| `RetrieveListOfExhibits` | — (knowledge base) | `exhibit_list` out: the tour's location IDs in visit order |
| `IsListWithExhibit` | — (pure blackboard) | `exhibit_list`, `min_count` in; SUCCESS while it holds at least `min_count` (1) |
| `SelectExhibit` | — (knowledge base) | `exhibit_list` in; `exhibit_speech`, `exhibit_closing_speech`, `exhibit_goal_x/y/theta`, `exhibit_location_x/y/z`, `exhibit_bow_respect`, `exhibit_name`, `exhibit_image`, `exhibit_second_speech`, `exhibit_second_image`, `exhibit_bridge_speech`, `exhibit_point` out |
| `PopExhibitFromList` | — (pure blackboard) | `exhibit_list` in; `remaining_count` out |
| `LogEvent` | — | `message`, `level` in |
| `ClassifyTourRequest` | — | `utterance` in; `request` out: `stop`, `skip`, `repeat`, `continue`, `thanks`, `yes` or `question` |
| `StartTimer`, `IsTimeLeft` | — | `time` out; `since`, `limit` in |
| `WaitSince` | — | `since`, `seconds` in: RUNNING until `seconds` have passed since `since` |
| `TabletDisplay` | `/naoqi_driver/tablet/display` topic | `view`, `title`, `text`, `image`, `buttons` (`Label=answer\|Label=answer`) in |
| `TabletAnswer` | `/naoqi_driver/tablet/answer` topic | `timeout` in; `answer` out: the first button pressed after it starts |
| `RecordTour` | — (writes `tours.csv`) | the tour's start, outcome and counts in (blackboard defaults) |

## 📁 Package Structure

```
behavior_controller/
├── config/
│   └── behavior_controller_configuration.yaml
├── data/
│   ├── asr_cm_tts_pipeline.xml                     # default intent-routed BT scenario
│   ├── listen_cm_tts_pipeline.xml
│   ├── lab_tour.xml, dec_Tour.xml                   # tour scenarios
│   ├── dec_DeicticTest.xml, dec_GestureNavTest.xml  # test scenarios
│   ├── cultureKnowledgeBase.yaml                    # utility phrases
│   ├── labEnvironmentKnowledgeBase.yaml              # location poses, gesture targets, tour sequence
│   ├── decEnvironmentKnowledgeBase(_short).yaml
│   └── XML_USE.md                                   # BT XML authoring guide
├── include/
│   └── behavior_controller/
│       └── behavior_controller_interface.h    # shared class/struct declarations
├── launch/
│   └── behavior_controller.launch.py
├── src/
│   ├── behavior_controller_application.cpp      # node entry point, BT engine setup
│   ├── behavior_controller_implementation.cpp   # BT leaf node implementations
│   └── behavior_controller_utilities.cpp        # ConfigManager/KnowledgeManager
├── test/
│   ├── bt_test_harness.hpp                      # stub servers + fixture for the BT tests
│   ├── test_behavior_controller_utilities.cpp
│   ├── test_bt_nodes.cpp
│   ├── test_bt_scenarios.cpp
│   └── fixtures/                                # config and knowledge-base YAML fixtures
├── CMakeLists.txt
├── package.xml
└── README.md
```

## 🏗️ Architecture

### Components

1. **ConfigManager** — Singleton that loads and exposes all YAML configuration at startup.
2. **KnowledgeManager** — Singleton that loads the culture knowledge base (utility phrases) and the environment knowledge base (location poses, gesture targets, tour sequence).
3. **BehaviorTree execution engine** — Registers all BT leaf nodes, loads the XML scenario, and ticks the tree at the executor rate.

### Intent-Driven Pipeline (`asr_cm_tts_pipeline.xml`)

The conversation pipeline uses `ConversationManager`'s `intent` output to route behavior without a second LLM call:

```
SpeechRecognition
      │
ConversationManager  ──► {intent}, {confidence}, {llm_response}
      │
      └─► CheckBlackboard(intent == "STOP")
               └─► StopAnimateBehavior
          CheckBlackboard(intent == "NAVIGATION_REQUEST")
               └─► Parallel: TTS + Navigate
          CheckBlackboard(intent == "ASK_EXHIBIT_QUESTION")
               └─► Parallel: TTS + Gesture
          <default>
               └─► TTS only
```

**Intent values** produced by the LLM system prompt:

| Intent | Triggered behavior |
|---|---|
| `ASK_EXHIBIT_QUESTION` | Speak answer + point gesture at exhibit |
| `ASK_TOUR_META` | Speak answer only |
| `NAVIGATION_REQUEST` | Speak answer + navigate in parallel |
| `SOCIAL_SMALL_TALK` | Speak answer only |
| `OFF_TOPIC` | Speak polite apology only |
| `STOP` | Stop animation immediately, no speech |
| `AFFIRMATIVE` | Speak "yes" (parent subtree handles) |
| `NEGATIVE` | Speak "no" (parent subtree handles) |

### Behavior Tree Scenarios

XML files are in the `data/` folder. The active scenario is set via `scenario_specification`.

| File | Description |
|------|-------------|
| `lab_tour.xml` | Guided tour of the lab environment |
| `dec_Tour.xml` | Guided tour of the DEC environment |
| `asr_cm_tts_pipeline.xml` | Default scenario (`scenario_specification` default) — intent-routed ASR → ConversationManager → TTS pipeline |
| `listen_cm_tts_pipeline.xml` | Standalone ASR → ConversationManager → TTS pipeline |
| `dec_DeicticTest.xml` | Test tree for the exhibit-loop / deictic gesture nodes |
| `dec_GestureNavTest.xml` | Test tree for gesture and navigation nodes |

## 🧪 Testing

```bash
cd ~/ros2_ws
colcon test --packages-select behavior_controller
colcon test-result --verbose
```

| Test | What it covers |
|------|----------------|
| `test_behavior_controller_utilities` | Text helpers, config and knowledge-base loading (no ROS runtime) |
| `test_bt_nodes` | Each BT node class against in-process stub servers: goals built from ports, outputs from feedback/results, failure, abort, rejection, missing server, halt/cancel; the topic-driven nodes' waits and timeouts; the tour-loop nodes on the fixture knowledge base |
| `test_bt_scenarios` | Every `data/*.xml` builds against the registered node types; each scenario is ticked end to end against a simulated system and visitor, checking where the robot drove, what it pointed at and what it said |

The BT tests run under `ament_add_ros_isolated_gtest`, so each gets its own `ROS_DOMAIN_ID` and a running robot stack cannot interfere. To run one binary directly, set a free domain yourself:

```bash
ROS_DOMAIN_ID=87 ./build/behavior_controller/test_bt_scenarios --gtest_filter='*Tour*'
```

## 💡 Support

For issues or questions:
- Create an issue on the [pepper4dec GitHub repository](https://github.com/yohatad/pepper4dec/issues)
- Contact: <a href="mailto:yohatad123@gmail.com">yohatad123@gmail.com</a>

## 📜 License
Copyright (C) 2025 Carnegie Mellon University Africa
Licensed under the BSD-3-Clause License. See individual package licenses for details.
