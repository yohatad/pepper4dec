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
also works at runtime; changes take effect on the next `configure`). The launch
argument `tts_engine:=<engine>` overrides `engine` for one run.

### Backend Selection

| `engine` value | Synthesis | Playback |
|----------------|-----------|----------|
| `naoqi_ros` | Pepper's own NAOqi voice (`/naoqi_driver/speech_with_feedback`) | Pepper speakers (no extra deps) |
| `kokoro_local` | Kokoro-82M (local GPU/CPU) | Laptop speakers via sounddevice |
| `kokoro_pepper` | Kokoro-82M (local GPU/CPU) | Pepper speakers via naoqi_driver |
| `elevenlabs_local` | ElevenLabs API (streaming) | Laptop speakers via sounddevice |
| `elevenlabs_pepper` | ElevenLabs API (streaming) | Pepper speakers via naoqi_driver |

### Playback Method (pepper backends only)

| `playback_method` | How it works | Requirements |
|-------------------|--------------|--------------|
| `stream` | Raw PCM chunks → ALAudioDevice.sendRemoteBufferToOutput (no SCP) | None |
| `file` | SCP WAV to robot → ALAudioPlayer.loadFile → play_audio action | Passwordless SSH key to robot |

In `stream` mode the chunks are sent on the clock from the first one
(`StreamPacer`), keeping 0.15 s of audio queued on Pepper, so its buffer never
runs dry mid-sentence.

### Main Parameters

The file lists the rest (sample rate and output device, ElevenLabs voice
settings, gesture topics and actions, the end-of-speech timing) with comments.

| Parameter | Description | Value |
|-----------|-------------|-------|
| `engine` | Synthesis + playback backend (above) | `naoqi_ros` |
| `playback_method` | `stream` or `file` (pepper backends only) | `stream` |
| `voice` | Kokoro-82M voice (`af_bella`, `af_heart`, …) | `af_bella` |
| `elevenlabs_voice_id` | ElevenLabs voice; the API key comes from `ELEVENLABS_API_KEY` | `hpp4J3VqNfWAUOO0d1Us` (Bella, American) |
| `kokoro_speed_child`, `kokoro_speed_older` | Kokoro's speaking rate for a goal's `age_group` `child` or `older` (`kokoro_speed` otherwise) | `0.95`, `0.85` |
| `elevenlabs_{stability,style,speed}_child` | ElevenLabs settings for `age_group` `child`: a little livelier | `0.6`, `0.35`, `1.0` |
| `elevenlabs_{stability,style,speed}_older` | ElevenLabs settings for `age_group` `older`: calmer, slower | `0.9`, `0.1`, `0.85` |
| `stream_volume` | PCM amplitude multiplier in `stream` mode | `2.0` |
| `loudness` | Pepper's loudness in percent of the configured volume: the `\vol=` tag for Pepper's own voice, a gain on streamed and local audio. `-1`: the culture knowledge base's `expression_loudness` (CSSR4Africa D1.2; 100 without it). `ros2 param set /text_to_speech loudness 60` changes it while running | `-1` (40) |
| `loudness_ramp_s` | Seconds a loudness change takes; streamed audio ramps within the sentence, Pepper's own voice changes at the next sentence | `0.5` |
| `culture_knowledge_base` | `""`: behavior_controller's `data/cultureKnowledgeBase.yaml` | `""` |
| `tablet_subtitles` | Each sentence as a subtitle on the tablet page (`tablet_display`), as it is heard | `true` |
| `co_speech_gestures_enabled` | Gesture while talking (below) | `true` |
| `speaker_lag_s` | How long Pepper still plays streamed audio after its play time | `0.6` |
| `echo_tail_s` | Echo time after the sound ends, before speech recognition listens again | `0.3` |
| `reference_audio_topic` | Every chunk streamed to Pepper is also published here, for speech_event to cancel Pepper's voice (`kokoro_pepper`/`elevenlabs_pepper` with `stream`); `""` = off | `/text_to_speech/reference_audio` |
| `verbose_mode` | Log each sentence as it is synthesised and played | `false` |

## 🙌 Co-speech Gestures

NAOqi gestures only with its own `ALAnimatedSpeech`, which cannot animate audio
synthesised elsewhere and cannot be interrupted by a deliberate gesture. So
`text_to_speech_gesture.py` gestures for every engine itself, from Pepper's
built-in animation library through `naoqi_driver`'s `/naoqi_driver/run_animation`
action:

- When a sentence's audio starts (not when synthesis starts), the first keyword
  in it picks a matching gesture: "you" points to the listener,
  "this" shows, "I don't know" shrugs ... (`data/co_speech_gestures.yaml`,
  editable). Body-talk gestures fill the rest of the speech. A sentence's
  keyword gesture takes over from the running gesture: at once from body-talk,
  and from an earlier keyword gesture once that has run 1 s.
- "Yes" and "no" (groups with `head_gesture`) are a `nod` or `head_shake` goal
  for `/gesture_execution`, made around where the head is looking, while the
  arms go on with body-talk. Skipped if gesture_execution is not running. No
  animation in the list moves the head, so `overt_attention` keeps it on the
  visitor.
- A sentence mentioning a bow ("bow", "bowed" ...; the `bow` group) asks
  `/gesture_execution` for its bow (`gesture_bow_angle_deg`, 10 deg as in the
  tours). The running gesture stops and the arms go home for it; gestures
  resume when it ends.
- With `elevenlabs_pepper` streamed (the default), the whole text is one
  request and each sentence's start comes from ElevenLabs' character
  timestamps. Pepper's speaker plays streamed audio ~0.6 s after it is sent, so
  gestures start `gesture_start_delay_s` (0.4 s) later; a gesture should lead
  its word a little.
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

`naoqi_ros` speaks through `naoqi_driver`'s speech action with NAOqi's own body
language off, so it is gestured the same way.

### Generated gestures (`gesture_mode: generated`)

Instead of library animations, the arms follow a motion made for each
sentence's own audio by a pretrained co-speech gesture model:

- After a sentence is synthesised, `text_to_speech` sends its audio to
  `/gesture_generator/generate` (`dec_interfaces/srv/GenerateGesture`). The
  `gesture_generator` node runs EMAGE (pretrained, audio only) and puts the
  speaking person's arms on Pepper's shoulder and elbow joints
  within their limits, from and back to the home pose.
- The motion plays from when the sentence's audio starts, streamed to
  `/joint_angles` (20 Hz) at `gesture_generated_speed` of the joints' top
  speed. The head is left to `overt_attention`; no nods.
- The same rules as above: deliberate gestures and a moving base stop it, and
  `set_gestures_enabled` switches it off.
- Kokoro voices only (their audio is known before it plays). ElevenLabs,
  `naoqi_ros`, a sentence whose motion takes longer than
  `gesture_generator_timeout_s`, or no `gesture_generator` running: keyword
  gestures for that sentence.
- `gesture_mode` is read for each sentence:
  `ros2 param set /text_to_speech gesture_mode generated`.

### Hybrid gestures (`gesture_mode: hybrid`)

The generated motion gives the rhythm; the sentence's keyword gesture (the
groups above, at most one a sentence) gives the meaning, played when its word
is heard rather than at the sentence's start: Pepper points at itself on
"me", at the listener on "you", bows on "bow".

- The word is the first group's first listed word in the sentence (so "me"
  before "I"). Its time comes from Kokoro's word timestamps (they come with
  the synthesis, no extra cost), or else from its character position over the
  voiced part of the audio.
- A library animation starts `gesture_keyword_lead_s` (1.2 s) before its word,
  as the Me and You ones make their point (hand at the chest, arm towards the
  listener) 1.1-1.7 s after they start; the bow a third of its duration
  before (gesture_execution holds still for that third); a nod 0.2 s before.
- The stream pauses while the animation or the bow runs (they take the joints
  from where they are), then goes on at the current time; for
  `gesture_resume_s` (1.5 s) the arms follow it at `gesture_home_speed`, so they
  catch up gently from where the gesture left them. A nod or head shake
  leaves the stream running.
- The bow is our own `/gesture_execution` goal: it pauses the stream (the arms
  home) instead of stopping it as another node's deliberate gesture does.
  Deliberate gestures, a moving base and `set_gestures_enabled` stop
  everything as above.

The generator is its own package, `gesture_generator` (see its README for the
setup, its virtual environment and running it). Without it running, every
sentence gets keyword gestures.

#### Planned gestures (`gesture_plans`)

The keyword groups only see words; which gesture a sentence really calls for
(is "this" a thing to present, or just "this means"?) is planned offline for the
tour's texts. An LLM (DeepSeek, through the API `conversation_manager` uses)
reads every sentence the knowledge base makes Pepper say and picks at most one
intent from `data/gesture_inventory.yaml` (point at itself, at the listener,
present this, a bow ...) and the words it goes with. The result,
`data/gesture_plans.yaml`, is checked (known intent, words in the sentence) and
meant to be reviewed before use. Only the knowledge base's texts are sent,
nothing about visitors.

- In hybrid mode a sentence in the plans gets its planned gesture at its words,
  or none if it was planned without one; other sentences (live answers, new
  texts) use the keyword groups.
- Re-plan after changing a knowledge base's texts (the key in `LLM_API_KEY`);
  sentences already planned keep their plan unless `--replan` is given:

```bash
ros2 run text_to_speech plan_co_speech_gestures --kb labEnvironmentKnowledgeBase.yaml \
    --out ~/ros2_ws/src/pepper4dec/text_to_speech/data/gesture_plans.yaml
colcon build --packages-select text_to_speech
```

- `gesture_plans: ""` switches the plans off (keywords only).

## 🔇 Not Hearing Itself

While Pepper speaks, speech recognition is muted through
`/speech_event/set_enabled`, for every engine, and a `/text_to_speech` goal
succeeds only once Pepper has really finished: the behaviour tree can start
listening the moment the goal returns. The end of speech is:

- `naoqi_ros`: the result of `/naoqi_driver/speech_with_feedback`, sent when
  NAOqi has finished speaking. Pepper's echo cancellation does not keep its own
  voice out of the microphones.
- `file` playback: the end reported by ALAudioPlayer.
- `stream` playback: the audio's play time plus `speaker_lag_s` (0.6 s), as
  Pepper's speaker plays streamed audio that much after it is sent.

Then `echo_tail_s` (0.3 s) more for the room's echo. Without this, speech_event
transcribed the last word or two of Pepper's replies (all of them with
`naoqi_ros`).

To hear a visitor *while* Pepper speaks, speech_event cancels Pepper's voice
from its microphones with the exact audio it was given: with `stream`
playback, every chunk sent to Pepper is also published on
`/text_to_speech/reference_audio` (see speech_event's README, *Voice
activity*). `naoqi_ros` and `file` playback publish nothing there, so with them
Pepper's own voice counts as someone speaking.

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
| `/text_to_speech/reference_audio` | `naoqi_bridge_msgs/AudioBuffer` | Each audio chunk streamed to Pepper, as sent (48 kHz, one channel, stamped when sent); `kokoro_pepper`/`elevenlabs_pepper` with `stream` only |
| `/naoqi_driver/tablet/display` | `std_msgs/String` | `{"subtitle": ...}`: the sentence heard now, `""` when speech ends (`tablet_subtitles`) |
| `/joint_angles` | `naoqi_bridge_msgs/JointAnglesWithSpeed` | Arms' home pose after speech (co-speech gestures) |

### Action Servers

| Action | Type | Description |
|--------|------|-------------|
| `/text_to_speech` | `dec_interfaces/action/TTS` | Speak text; succeeds once Pepper has finished speaking it |

### Services

| Service | Type | Description |
|---------|------|-------------|
| `/text_to_speech/set_gestures_enabled` | `std_srvs/SetBool` | Switch co-speech gestures on or off |
| `/gesture_generator/generate` | `dec_interfaces/srv/GenerateGesture` | (`gesture_generator` node) a sentence's audio in, Pepper's arm motion out |

### Service Clients

| Service | Type | Used when |
|---------|------|----------|
| `/speech_event/set_enabled` | `std_srvs/SetBool` | Mute speech recognition until Pepper has finished speaking |
| `/naoqi_driver/load_audio_file` | `naoqi_bridge_msgs/srv/LoadAudioFile` | `file` playback mode |
| `/naoqi_driver/unload_audio_file` | `naoqi_bridge_msgs/srv/UnloadAudioFile` | `file` playback mode |
| `/naoqi_driver/send_audio_buffer` | `naoqi_bridge_msgs/srv/SendAudioBuffer` | `stream` playback mode |
| `/gesture_generator/generate` | `dec_interfaces/srv/GenerateGesture` | `gesture_mode: generated` or `hybrid` |

### Action Clients

| Action | Type | Used when |
|--------|------|----------|
| `/naoqi_driver/speech_with_feedback` | `naoqi_bridge_msgs/action/SpeechWithFeedback` | `naoqi_ros` engine |
| `/naoqi_driver/play_audio` | `naoqi_bridge_msgs/action/PlayAudio` | `file` playback mode |
| `/naoqi_driver/run_animation` | `naoqi_bridge_msgs/action/RunBehavior` | Co-speech gestures |
| `/gesture_execution` | `dec_interfaces/action/Gesture` | Nod / head shake for "yes" / "no", bow when a bow is mentioned |

## 🔌 Action Interface

**Action Type:** `dec_interfaces/action/TTS`

### Goal

| Field | Type | Description |
|-------|------|-------------|
| `text` | string | Text to speak |
| `volume_scale` | float32 | Volume relative to the configured one (0 = unset = 1; at most 1) |
| `age_group` | string | `child` or `older`: that age's voice settings (above); `""` or `adult`: the configured ones |
| `language` | string | `""` English, `rw` Kinyarwanda. Kokoro has no Kinyarwanda: `kokoro_local`/`kokoro_pepper` skip the goal (it succeeds, nothing is said) |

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
│   ├── gesture_inventory.yaml                # intents the planner picks from
│   └── gesture_plans.yaml                    # planned gesture per tour sentence
├── launch/
│   └── text_to_speech.launch.py
├── scripts/
│   ├── text_to_speech                        # venv launcher for `ros2 run`
│   ├── calibrate_voice_levels
│   └── plan_co_speech_gestures               # offline gesture planner (LLM)
├── resource/
│   └── text_to_speech
├── test/
│   ├── test_audio_helpers.py                 # sentence splitting, durations, resampling
│   ├── test_gesture.py                       # co-speech gesture decisions
│   ├── test_hybrid_gesture.py                # hybrid gestures: word times, cues, streaming
│   ├── test_gesture_plans.py                 # planned gestures before keywords
│   ├── test_flake8.py                        # ament_flake8 lint stub (colcon test)
│   └── test_pep257.py                        # ament_pep257 lint stub (colcon test)
├── manual_tests/
│   └── test_play_audio.py                    # manual playback test script — not run by colcon test
├── text_to_speech/
│   ├── __init__.py
│   ├── text_to_speech_application.py         # node entry point, lifecycle node
│   ├── text_to_speech_gesture.py             # co-speech gestures
│   ├── plan_co_speech_gestures.py            # offline gesture planner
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
    E -- "naoqi_ros" --> F(["/naoqi_driver/speech_with_feedback"])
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
Kokoro-82M is Apache-2.0 upstream; EMAGE (the gesture generator; PantoMatrix
code, Apache-2.0, weights `haiyangliu0/emage_audio`) is used as released, not
retrained; ElevenLabs is a cloud API (no weights
shipped or run locally) governed by its own terms of service — see
[MODELS.md](../MODELS.md) at the repo root for full attribution and
licensing details on every model used across pepper4dec.

## 📜 License
Copyright (C) 2025 Carnegie Mellon University Africa
Licensed under the BSD-3-Clause License. See individual package licenses for details.
