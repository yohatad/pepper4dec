<div align="center">
<h1>Speech Event Recognition and Localization</h1>
</div>

<div align="center">
  <img src="../images/upanzi-logo.svg" alt="Upanzi Logo" style="width:70%; height:auto;">
</div>

The **Speech Event Recognition and Localization** package turns Pepper's four microphones (48 kHz, `naoqi_bridge_msgs/AudioBuffer`) into one enhanced channel, detects speech with Silero VAD, and transcribes it with Whisper, through an action server or on a topic. It also reports whether someone other than Pepper is speaking, even while Pepper talks, and can estimate the direction of a sound (SRP-PHAT).

## ✨ Key Features
- **ROS2 Native**: Built for ROS2 Humble, lifecycle node
- **Whisper ASR**: `faster-whisper-large-v3-turbo` on CTranslate2
- **Silero VAD**: speech segments with two-threshold hysteresis
- **Front end**: beamforming over the four head microphones and hum removal, before VAD (see [Front end](#-front-end))
- **Voice activity while Pepper speaks**: Pepper's own voice cancelled from its microphones (see [Voice activity](#-voice-activity))
- **Sound Localization**: optional SRP-PHAT azimuth estimation

## ✅ Prerequisites
- **ROS2 Humble** or newer
- **Python 3.10** and the sound venv (`~/ros2_ws/.venvs/sound`)
- **CUDA-capable GPU** (recommended for Whisper)

## 🛠️ Installation

```bash
cd ~/ros2_ws
colcon build --packages-up-to speech_event
source install/setup.bash

# The nodes run in the `sound` venv (scripts/ start them with it, see ~/ros2_ws/.venvs/venv_map.sh)
python3 -m venv ~/ros2_ws/.venvs/sound
~/ros2_ws/.venvs/sound/bin/pip install -r ~/ros2_ws/src/pepper4dec/speech_event/requirements.txt
```

No PyTorch: Silero runs on onnxruntime (`onnxruntime-gpu` for the GPU) and Whisper on CTranslate2.
`src/pepper4dec/scripts/fetch_models.sh` downloads `models/silero_vad.onnx`; Whisper downloads itself on first start.

## 🔧 Configuration

The main `speech_recognition` parameters, from `config/speech_event_configuration.yaml`;
the file lists the rest with comments.

| Parameter | Description | Value |
|-----------|-------------|-------|
| `microphone_topic` | Microphone input | `/audio` |
| `device` / `compute_type` | Whisper device and precision | `cuda` / `float16` |
| `asr_engine` | `whisper` (local) or `elevenlabs` (ElevenLabs Scribe in the cloud, see [ElevenLabs speech-to-text](#️-elevenlabs-speech-to-text)); launch argument `asr_engine:=` overrides it | `whisper` |
| `elevenlabs_stt_model` | Scribe model: `scribe_v2` (numbers as words) or `scribe_v3` (digits) | `scribe_v2` |
| `language` | ASR language (ISO 639-1; `elevenlabs` also takes 639-3, and `""`/`auto` to detect it) | `en` |
| `whisper_model_id` | HuggingFace model ID or local path | `deepdml/faster-whisper-large-v3-turbo-ct2` |
| `speech_threshold` / `min_silence_duration_ms` | VAD probability that starts speech; silence that ends it (ms) | `0.7` / `800` |
| `action_server` | `true` = action server; `false` = continuous, publishes `/speech_event/text` | `true` |
| `front_end_enabled` / `beamformer` | Front end on; `delay_and_sum`, `superdirective` or `none` | `true` / `delay_and_sum` |
| `voice_activity_enabled` | Publish the voice activity topics | `true` |
| `save_utterances_dir` | Save every utterance passed to Whisper or ElevenLabs (WAV + transcript); `""` = off | `""` |
| `verbose_mode` | Log every segment and Whisper's timing | `false` |

## 🚀 Running

```bash
source ~/ros2_ws/install/setup.bash

# speech_recognition and sound_localization, with the configuration file
ros2 launch speech_event speech_event.launch.py
ros2 launch speech_event speech_event.launch.py record_audio:=true   # also record the raw microphones

# One node on its own: pass the configuration file, or it runs on the code defaults
ros2 run speech_event speech_event --ros-args --params-file \
    ~/ros2_ws/install/speech_event/share/speech_event/config/speech_event_configuration.yaml
```

`speech_recognition` starts unconfigured: `ros2 lifecycle set /speech_recognition configure`,
then `activate` (`dec_launch`'s `dec_system.launch.py` does this for you). The recorder writes
to `~/.ros/speech_event/` (about 1.4 GB an hour) and stops after `max_seconds` (1 hour).

### Trying it

```bash
# Wait up to 10 s for someone to speak; the result is the transcript
ros2 action send_goal --feedback /speech_recognition dec_interfaces/action/SpeechRecognition "{wait: 10.0}"

# Someone other than Pepper speaking, and the VAD probability
ros2 topic echo /speech_event/voice_activity
ros2 topic echo /speech_event/vad_speech_prob

# Pause and resume listening
ros2 service call /speech_event/set_enabled std_srvs/srv/SetBool "{data: false}"
```

### Troubleshooting

- **Nothing happens**: `/audio` exists only with naoqi_driver's audio converter on.
  `dec_launch`'s `naoqi_driver.launch.py` turns it on; naoqi_driver2's own default leaves it off.
- **Whisper on the CPU**: the log should say `Silero VAD using: GPU (CUDA)`. Start the node
  through `ros2 run` or the launch file: its launcher also puts the venv's cuDNN first,
  without which Whisper's GPU start-up aborts.
- **Pepper's own voice counts as speech**: `text_to_speech` must use `kokoro_pepper` or
  `elevenlabs_pepper` with `playback_method: stream` (see [Voice activity](#-voice-activity)).

## ☁️ ElevenLabs speech-to-text

With `asr_engine: "elevenlabs"`, speech_event still finds each utterance on
the robot (front end, Silero VAD, segmentation); only the transcription goes
to ElevenLabs Scribe (`speech_event_elevenlabs.py`). Whisper is not loaded.
Set the key in the environment before launching (it is never a ROS
parameter); configure fails without it.
If a request fails, the error is logged and the goal returns an empty
transcript.

```bash
export ELEVENLABS_API_KEY=...
ros2 launch speech_event speech_event.launch.py asr_engine:=elevenlabs
ros2 launch dec_launch asr_cm_pipeline.launch.py tts:=text_to_speech asr_engine:=elevenlabs
```

## 🎚️ Front end

`speech_event_front_end.py` turns the four microphones into one 16 kHz channel:
decimation, a beam fixed straight ahead of the head (`overt_attention` turns the head
toward the visitor), an optional post-filter (off), and notches at the fan and mains
hum lines it finds. Audio it cannot use falls back to the front-left microphone.

## 🗣️ Voice activity

- `/speech_event/voice_activity`: someone other than Pepper is speaking now.
- `/speech_event/addressed`: ... and was looking at Pepper when they started.

While Pepper speaks, its voice is removed first: an echo canceller per microphone and a
residual echo suppressor (`speech_event_echo.py`) use the audio `text_to_speech` streamed
to Pepper, then `VoiceActivity` (`speech_event_voice.py`) decides with Silero on what is
left. This needs `text_to_speech` with `kokoro_pepper` or `elevenlabs_pepper` and
`playback_method: stream`; with `naoqi_ros`, Pepper's own voice counts as speech. Its
parameters (`echo_*`, `voice_*`, `gaze_*`) are in the configuration file.

Tools, in `tools/`: `record_voice_session.py` records test trials on the robot,
`evaluate_voice_activity.py` replays a bag through the detector, and
`evaluate_front_ends.py` compares front ends on recordings. Each has `--help`.

## 🖥️ ROS Interface

### Subscribed Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/audio` | `naoqi_bridge_msgs/AudioBuffer` | Raw multi-channel audio from robot microphone (48 kHz, 4 channels) |
| `/text_to_speech/reference_audio` | `naoqi_bridge_msgs/AudioBuffer` | What `text_to_speech` streamed to Pepper, to cancel Pepper's voice (voice activity) |
| `/face_detection/data` | `dec_interfaces/FaceDetection` | Mutual gaze, for `/speech_event/addressed` |

### Published Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/speech_event/vad_speech_prob` | `std_msgs/Float32` | Real-time VAD probability (0–1) |
| `/speech_event/text` | `std_msgs/String` | Recognized speech text (standalone mode only) |
| `/speech_event/voice_activity` | `std_msgs/Bool` | Someone other than Pepper is speaking, also while Pepper speaks (every microphone message) |
| `/speech_event/addressed` | `std_msgs/Bool` | ... and was looking at Pepper when they started |

### Action Servers

| Action | Type | Description |
|--------|------|-------------|
| `/speech_recognition` | `dec_interfaces/action/SpeechRecognition` | Synchronous transcription requests |

### Services

| Service | Type | Description |
|---------|------|-------------|
| `/speech_event/set_enabled` | `std_srvs/SetBool` | Enable or disable audio processing (e.g. mute mic during TTS) |

## 🔌 Action Interface

`dec_interfaces/action/SpeechRecognition`: goal `wait` (seconds to wait for speech to
start), result `transcription`, feedback `status` (`waiting`, `speech`, `transcribing`).

## 🎙️ Sound Source Localization

`speech_event_localization` estimates the azimuth of a sound with SRP-PHAT on the four
microphones and publishes `/sound_localization/direction` (`geometry_msgs/Vector3Stamped`),
`/sound_localization/azimuth` and `/sound_localization/confidence` (`std_msgs/Float32`).

## 📁 Package Structure

```
speech_event/
├── config/
│   └── speech_event_configuration.yaml       # ROS2 parameters
├── data/
│   └── cssr4africa_sound_references.json     # what is said in the sound bags, for scoring
├── launch/
│   └── speech_event.launch.py                # the three nodes with the configuration file
├── models/
│   └── silero_vad.onnx                       # Silero VAD weights
├── scripts/
│   ├── speech_event                          # venv launcher for `ros2 run`
│   ├── speech_event_localization
│   └── speech_event_recorder
├── resource/
│   └── speech_event
├── speech_event/
│   ├── __init__.py
│   ├── speech_event_application.py           # node entry point, lifecycle node
│   ├── speech_event_elevenlabs.py            # ElevenLabs Scribe client (asr_engine elevenlabs)
│   ├── speech_event_echo.py                  # Pepper's voice cancelled from the microphones
│   ├── speech_event_front_end.py             # microphone messages read; beamforming + hum removal
│   ├── speech_event_implementation.py        # the node: action server, Whisper transcription
│   ├── speech_event_voice.py                 # Silero, speech segments, voice activity + topics
│   ├── speech_event_localization.py          # SRP-PHAT sound-source localization node
│   └── speech_event_recorder.py              # standalone audio recorder (debugging)
├── test/                                     # unit tests (colcon test)
├── tools/
│   ├── evaluate_front_ends.py                # SNR and word error rate per front end
│   ├── evaluate_voice_activity.py            # replay a bag through the voice activity detector
│   └── record_voice_session.py               # trials on the robot, recorded for the above
├── package.xml
├── setup.py
├── setup.cfg
├── requirements.txt
└── README.md
```

## 🏗️ Architecture

```mermaid
flowchart TD
    A["/audio"] --> B["Front end: 48 to 16 kHz,\nbeamforming, hum removal"]
    B --> C{"Silero VAD"}
    C -- "per-frame probability" --> D(["/speech_event/vad_speech_prob"])
    C -- "speech segment detected" --> E["Speech Segment Buffer"]
    E --> G["Whisper ASR"]
    G --> H{"action_server mode?"}
    H -- "true (default): gated,\nonly while a goal is active" --> I(["/speech_recognition\naction result"])
    H -- "false: standalone,\nalways listening" --> J(["/speech_event/text"])

    A -- "four microphones" --> V["Echo canceller per microphone,\ndelay-and-sum (Pepper's voice out)"]
    R["/text_to_speech/reference_audio"] --> V
    V --> S2["Residual echo suppressor"]
    S2 --> W{"Silero VAD,\nstricter while Pepper speaks"}
    W --> X(["/speech_event/voice_activity"])
    W --> Y["Mutual-gaze latch"]
    F["/face_detection/data"] --> Y
    Y --> Z(["/speech_event/addressed"])

    A --> K["speech_event_localization node\n(SRP-PHAT beamforming)"]
    K --> L(["/sound_localization/direction"])
    K --> M(["/sound_localization/azimuth"])
    K --> N(["/sound_localization/confidence"])
```

## 🧪 Testing

```bash
cd ~/ros2_ws
colcon test --packages-select speech_event
colcon test-result --verbose
```

Besides the linters: the echo cancellers and voice activity, the front end, the speech
segments, the audio-gap watchdog, transcription and timeouts, the localization helpers
and the recorder.

`test/test_voice_session_bags.py` replays two voice activity sessions recorded on
Pepper (`scripts/fetch_test_bags.sh` downloads them). It needs the sound venv and
skips under colcon:

```bash
~/ros2_ws/.venvs/sound/bin/python3 -m pytest -p no:launch_testing -p no:launch_ros \
    src/pepper4dec/speech_event/test/test_voice_session_bags.py
```

## 💡 Support

For issues or questions:
- Create an issue on the [pepper4dec GitHub repository](https://github.com/yohatad/pepper4dec/issues)
- Contact: <a href="mailto:yohatad123@gmail.com">yohatad123@gmail.com</a>

## 🧠 Pretrained Models
Whisper (`faster-whisper`) and Silero VAD are both MIT-licensed upstream;
see [MODELS.md](../MODELS.md) at the repo root for full attribution and
licensing details on every model used across pepper4dec.

## 📜 License
Copyright (C) 2025 Carnegie Mellon University Africa
Licensed under the BSD-3-Clause License. See individual package licenses for details.
