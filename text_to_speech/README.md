<div align="center">
<h1>Text-to-Speech (TTS)</h1>
</div>

<div align="center">
  <img src="../images/upanzi-logo.svg" alt="Upanzi Logo" style="width:70%; height:auto;">
</div>

The **Text-to-Speech (TTS)** package is a ROS2 package designed to synthesize and play speech on the Pepper robot. It receives text sentences on `/text_to_speech/input` and speaks them as they arrive — enabling Pepper to start talking before the LLM has finished generating the full response. The package supports multiple synthesis backends including naoqi_ros, Kokoro-82M, and ElevenLabs with both streaming and file-based playback methods.

## ✨ Key Features
- **ROS2 Native**: Built for ROS2 Humble
- **Five Backend Options**: naoqi_ros, kokoro_local, kokoro_pepper, elevenlabs_local, elevenlabs_pepper
- **Two Playback Methods**: stream (PCM chunks via ALAudioDevice) and file (SCP + ALAudioPlayer action)
- **ElevenLabs Streaming**: Audio starts playing within ~200 ms of the first API chunk
- **Sentence Queue**: Background playback thread ensures strict ordering
- **Microphone Muting**: Automatic mic control during playback
- **Co-speech Gestures**: Pepper gestures while it talks, with every engine; deliberate gestures (`gesture_execution`) take priority, and the arms go home when speech ends
- **ROS2 Action Server**: `/text_to_speech` action for programmatic TTS calls with completion feedback

## ✅ Prerequisites
- **ROS2 Humble** or newer
- **Python 3.10** or compatible version
- **Pepper Robot** (for naoqi_ros, kokoro_pepper, elevenlabs_pepper backends)
- **espeak-ng** (for Kokoro phonemiser)

## 🛠️ Installation

### Package Installation

```bash
cd ~/ros2_ws
colcon build --packages-up-to text_to_speech
source install/setup.bash
```

### Python Dependencies

```bash
# Core (all backends)
pip install kokoro soundfile sounddevice scipy

# ElevenLabs backend only
pip install elevenlabs

# espeak-ng for Kokoro phonemiser
sudo apt-get install espeak-ng
```

## 🔧 Configuration

Configuration is managed via ROS2 parameters, loaded from
`config/text_to_speech_configuration.yaml` (`ros2 param get/set /text_to_speech <name>`
also works at runtime; changes take effect on the next `configure`).

### Backend Selection

| `engine` value | Synthesis | Playback |
|----------------|-----------|----------|
| `naoqi_ros` | Pepper on-board ALTextToSpeech | Pepper speakers (no extra deps) |
| `kokoro_local` | Kokoro-82M (local GPU/CPU) | Laptop speakers via sounddevice |
| `kokoro_pepper` | Kokoro-82M (local GPU/CPU) | Pepper speakers via naoqi_driver |
| `elevenlabs_local` | ElevenLabs API (streaming) | Laptop speakers via sounddevice |
| `elevenlabs_pepper` | ElevenLabs API (streaming) | Pepper speakers via naoqi_driver |

### Playback Method (pepper backends only)

| `playback_method` | How it works | Requirements |
|-------------------|--------------|--------------|
| `stream` | Raw PCM chunks → ALAudioDevice.sendRemoteBufferToOutput (no SCP) | None |
| `file` | SCP WAV to robot → ALAudioPlayer.loadFile → play_audio action | Passwordless SSH key to robot |

### All Parameters

> **Note:** the values below are the node's *code* defaults. The committed
> `config/text_to_speech_configuration.yaml` overrides two of them —
> `engine: elevenlabs_pepper` and `playback_method: file` — so a plain
> `ros2 launch text_to_speech text_to_speech.launch.py` speaks through ElevenLabs
> to the robot, not through the on-board `naoqi_ros` voice shown here.

| Parameter | Description | Default |
|-----------|-------------|---------|
| `engine` | Synthesis + playback backend | `naoqi_ros` |
| `playback_method` | `stream` or `file` (pepper backends only) | `stream` |
| `naoqi_speech_topic` | ROS topic for naoqi_bridge (naoqi_ros only) | `/speech` |
| `chars_per_second` | Estimated speaking rate for duration estimation | `12.0` |
| `speech_padding_s` | Extra wait after estimated speech end | `0.5` |
| `voice` | Kokoro-82M voice name (af_bella, af_heart, …) | `af_bella` |
| `sample_rate` | Synthesis sample rate in Hz | `24000` |
| `output_device` | sounddevice output device index (-1 = system default) | `-1` |
| `stream_volume` | PCM amplitude multiplier for stream mode | `1.0` |
| `verbose_mode` | Log each sentence as it is synthesised and played | `false` |
| `elevenlabs_api_key` | ElevenLabs API key | `""` |
| `elevenlabs_voice_id` | ElevenLabs voice ID | `21m00Tcm4TlvDq8ikWAM` (Rachel) |
| `elevenlabs_model` | ElevenLabs model ID | `eleven_turbo_v2_5` |
| `elevenlabs_stability` | ElevenLabs voice stability (0.0–1.0) | `0.5` |
| `elevenlabs_similarity_boost` | ElevenLabs similarity boost (0.0–1.0) | `0.75` |
| `elevenlabs_style` | ElevenLabs style exaggeration (0.0–1.0) | `0.0` |
| `elevenlabs_speed` | ElevenLabs speaking speed multiplier | `1.0` |
| `co_speech_gestures_enabled` | Gesture while talking | `true` |
| `gesture_config` | Gesture vocabulary, relative to the package share or absolute | `data/co_speech_gestures.yaml` |
| `gesture_yield_to_actions` | Comma-separated actions whose active goals stop co-speech gestures | `/gesture_execution,/animate_behavior` |
| `gesture_run_animation_action` | naoqi_driver's animation action | `/naoqi_driver/run_animation` |
| `gesture_joint_angles_topic` | Where the home pose is sent | `/joint_angles` |
| `gesture_cmd_vel_topic` | No gestures while this moves the base | `/cmd_vel` |
| `gesture_home_speed` | Speed of the move home, fraction of max | `0.15` |

## 🙌 Co-speech Gestures

NAOqi gestures only with its own `ALAnimatedSpeech`, which cannot animate audio
synthesised elsewhere and cannot be interrupted by a deliberate gesture. So
`text_to_speech_gesture.py` gestures for every engine itself, from Pepper's
built-in animation library through `naoqi_driver`'s `/naoqi_driver/run_animation`
action:

- When a sentence's audio starts (not when synthesis starts), the first keyword
  in it picks a matching gesture: "hello" waves, "you" points to the listener,
  "this" shows, "I don't know" shrugs ... (`data/co_speech_gestures.yaml`,
  editable). Body-talk gestures fill the rest of the speech.
- When speech ends, the running gesture may finish for 0.6 s (an LLM streaming
  its next sentence keeps it going); then it is cancelled and the arms go to the
  home pose (arms at the sides, as in `animate_behavior`) on `/joint_angles`.
- **Deliberate gestures win.** While `/gesture_execution` or `/animate_behavior`
  has an active goal (seen on its `_action/status` topic), the co-speech gesture
  is cancelled at once (about 0.1 s) and none starts; the arms are left to that
  action, not sent home. If Pepper is still talking when it ends, co-speech
  gestures resume. The behavior tree needs no extra step for this: whatever it
  runs on those actions takes priority.
- No gestures while the base moves (`/cmd_vel`), and the tree can switch them
  off and on with `/text_to_speech/set_gestures_enabled` (`std_srvs/SetBool`).

`naoqi_ros` speaks with `ALTextToSpeech`, so it is gestured the same way.

## 🚀 Running

```bash
# Source the workspace
source ~/ros2_ws/install/setup.bash

# Run the TTS node
ros2 run text_to_speech text_to_speech
```

### Sending Text

```bash
# Generic input topic (any source)
ros2 topic pub --once /text_to_speech/input std_msgs/String 'data: "Hello, I am Pepper."'

# Programmatic call via action server (blocks until speech is complete)
ros2 action send_goal /text_to_speech dec_interfaces/action/TTS "{text: 'Hello, how can I help you?'}"
```

## 🖥️ ROS Interface

### Subscribed Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/text_to_speech/input` | `std_msgs/String` | Text to speak — accepts sentences from any source |
| `/gesture_execution/_action/status`, `/animate_behavior/_action/status` | `action_msgs/GoalStatusArray` | Deliberate gestures: co-speech gestures stop while a goal is active |
| `/cmd_vel` | `geometry_msgs/Twist` | No co-speech gestures while the base moves |

### Published Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/text_to_speech/speaking` | `std_msgs/Bool` | `True` while Pepper is speaking |
| `/speech` | `std_msgs/String` | Text forwarded to NAOqi TTS (naoqi_ros backend only) |
| `/joint_angles` | `naoqi_bridge_msgs/JointAnglesWithSpeed` | Arms' home pose after speech (co-speech gestures) |

### Action Servers

| Action | Type | Description |
|--------|------|-------------|
| `/text_to_speech` | `dec_interfaces/action/TTS` | Speak text and block until complete |

### Services

| Service | Type | Description |
|---------|------|-------------|
| `/text_to_speech/set_gestures_enabled` | `std_srvs/SetBool` | Switch co-speech gestures on or off |

### Service Clients

| Service | Type | Used when |
|---------|------|----------|
| `/speech_event/set_enabled` | `std_srvs/SetBool` | Mute/unmute mic during playback |
| `/naoqi_driver/load_audio_file` | `naoqi_bridge_msgs/srv/LoadAudioFile` | `file` playback mode |
| `/naoqi_driver/unload_audio_file` | `naoqi_bridge_msgs/srv/UnloadAudioFile` | `file` playback mode |
| `/naoqi_driver/send_audio_buffer` | `naoqi_bridge_msgs/srv/SendAudioBuffer` | `stream` playback mode |

### Action Clients

| Action | Type | Used when |
|--------|------|----------|
| `/naoqi_driver/play_audio` | `naoqi_bridge_msgs/action/PlayAudio` | `file` playback mode |
| `/naoqi_driver/run_animation` | `naoqi_bridge_msgs/action/RunBehavior` | Co-speech gestures |

## 🔌 Action Interface

**Action Type:** `dec_interfaces/action/TTS`

### Goal

| Field | Type | Description |
|-------|------|-------------|
| `text` | string | Text to speak |

### Result

| Field | Type | Description |
|-------|------|-------------|
| `success` | bool | Whether speech completed successfully |
| `message` | string | Status message |

### Feedback

| Field | Type | Description |
|-------|------|-------------|
| `status` | string | "queuing" (sentences being enqueued), "speaking" (audio actively playing) |

## 📁 Package Structure

```
text_to_speech/
├── config/
│   └── text_to_speech_configuration.yaml     # ROS2 parameters
├── data/
│   ├── co_speech_gestures.yaml               # keyword gestures, body talk, home pose
│   └── pepper_topics.yaml                    # topic name overrides
├── launch/
│   └── text_to_speech.launch.py
├── scripts/
│   └── text_to_speech                        # venv launcher for `ros2 run`
├── resource/
│   └── text_to_speech
├── test/
│   ├── test_audio_helpers.py                 # sentence splitting, durations, resampling
│   ├── test_gesture.py                       # co-speech gesture decisions
│   ├── test_flake8.py                        # ament_flake8 lint stub (colcon test)
│   └── test_pep257.py                        # ament_pep257 lint stub (colcon test)
├── manual_tests/
│   └── test_play_audio.py                    # manual playback test script — not run by colcon test
├── text_to_speech/
│   ├── __init__.py
│   ├── text_to_speech_application.py         # node entry point, lifecycle node
│   ├── text_to_speech_gesture.py             # co-speech gestures
│   └── text_to_speech_implementation.py      # synthesis/playback backend helpers
├── package.xml
├── setup.py
├── setup.cfg
├── requirements.txt
└── README.md
```

## 🏗️ Architecture

```mermaid
flowchart TD
    A(["/text_to_speech/input"]) --> C["Sentence Queue"]
    B(["/text_to_speech action goal"]) --> C
    C --> D["speak_sentence()"]
    D --> E{"engine"}
    E -- "naoqi_ros" --> F(["/speech"])
    E -- "kokoro_local /\nelevenlabs_local" --> G["sounddevice"]
    E -- "kokoro_pepper /\nelevenlabs_pepper" --> H{"playback_method"}
    H -- "stream" --> I["send_audio_buffer"]
    I --> J["ALAudioDevice"]
    H -- "file" --> K["SCP + play_audio"]
    K --> L["ALAudioPlayer"]
```

### Node Lifecycle

`TextToSpeechNode` is a `LifecycleNode`; `dec_launch`'s `nav2_lifecycle_manager` drives it through these transitions on startup (the standard ROS 2 lifecycle). Several steps are gated by `engine` — see the table below.

| Transition | What happens |
|---|---|
| `configure` | Create the sentence queue/state; warm up Kokoro (`kokoro_local`/`kokoro_pepper` only); create the local `AudioPlayer` (`kokoro_local`/`elevenlabs_local` only); create the `/text_to_speech/speaking` publisher (+ NAOqi speech topic publisher for `naoqi_ros`); create the mic-mute client, the co-speech gestures (animation client, home-pose publisher, `/text_to_speech/set_gestures_enabled`), and the pepper-backend load/unload/send-buffer/play_audio clients (`kokoro_pepper`/`elevenlabs_pepper` only); create the `/text_to_speech` action server |
| `activate` | Subscribe to `/text_to_speech/input`, start the background playback thread |
| `deactivate` | Stop the playback thread, drain the sentence queue, destroy the subscription |
| `cleanup` | Destroy publishers/clients/action server (engine-dependent, mirroring `configure`), release the audio player |
| `shutdown` | Log shutdown and exit (reachable from any state) |

## 🧪 Testing

```bash
cd ~/ros2_ws
colcon test --packages-select text_to_speech
colcon test-result --verbose
```

Besides the linters, this runs unit tests for sentence splitting, speech-duration estimation, the audio resampling/chunking, and the co-speech gesture decisions (keyword gestures, body talk, arms home after speech, deliberate gestures taking priority).

To test playback without the node, from `text_to_speech/`:

```bash
PY=~/ros2_ws/.venvs/tts_virtual_env/bin/python3
$PY manual_tests/test_play_audio.py "Hello." --method stream   # robot speakers
$PY manual_tests/test_play_audio.py "Hello." --method file     # robot speakers, needs the SSH key
$PY manual_tests/test_play_audio.py "Hello." --local           # local speakers
```

## 💡 Support

For issues or questions:
- Create an issue on the [pepper4dec GitHub repository](https://github.com/yohatad/pepper4dec/issues)
- Contact: <a href="mailto:yohatad123@gmail.com">yohatad123@gmail.com</a>

## 🧠 Pretrained Models
Kokoro-82M is Apache-2.0 upstream; ElevenLabs is a cloud API (no weights
shipped or run locally) governed by its own terms of service — see
[MODELS.md](../MODELS.md) at the repo root for full attribution and
licensing details on every model used across pepper4dec.

## 📜 License
Copyright (C) 2025 Carnegie Mellon University Africa
Licensed under the BSD-3-Clause License. See individual package licenses for details.
