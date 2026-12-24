<div align="center">
<h1>Speech Event Recognition and Localization</h1>
</div>

<div align="center">
  <img src="../images/upanzi-logo.svg" alt="Upanzi Logo" style="width:70%; height:auto;">
</div>

The **Speech Event Recognition and Localization** package provides real-time speech recognition using Whisper ASR, voice activity detection (VAD) with Silero VAD (ONNX), and optional sound-source localization. It processes the robot's microphone audio (48 kHz, `naoqi_bridge_msgs/AudioBuffer`), combines its four microphones into one enhanced channel (beamforming toward the head's look direction and fan/mains hum removal), detects speech segments, transcribes them with a low-latency Whisper model, and publishes the recognized text. The module can also estimate the direction-of-arrival of a sound using SRP-PHAT beamforming on Pepper's 4-microphone array.

## ✨ Key Features
- **ROS2 Native**: Built for ROS2 Humble
- **Whisper ASR**: State-of-the-art speech recognition with low latency
- **Silero VAD**: Voice activity detection with two-threshold hysteresis
- **Front end**: superdirective beamforming over the four head microphones and removal of the fan and mains hum, before VAD and Whisper (see [Front end](#-front-end))
- **Voice activity while Pepper speaks**: Pepper's own voice cancelled from its microphones with the audio `text_to_speech` streams to it; `/speech_event/voice_activity` (someone is speaking) and `/speech_event/addressed` (and was looking at Pepper) (see [Voice activity](#-voice-activity-someone-speaking-to-pepper))
- **Sound Localization**: SRP-PHAT beamforming for azimuth estimation
- **Action Server Interface**: Synchronous transcription requests with feedback
- **Multi-microphone Array**: 4-channel audio processing for localization

## ✅ Prerequisites
- **ROS2 Humble** or newer
- **Python 3.10** or compatible version
- **CUDA-capable GPU** (optional but recommended for Whisper acceleration)
- **Pepper robot** (its 4-microphone array enables the optional SRP-PHAT sound-source localization)

## 🛠️ Installation

### Package Installation

```bash
cd ~/ros2_ws
colcon build --packages-up-to speech_event
source install/setup.bash
```

### Python Dependencies

```bash
pip install -r ~/ros2_ws/src/pepper4dec/speech_event/requirements.txt
```

PyTorch is **not** needed. The Silero VAD runs on onnxruntime and Whisper on
CTranslate2 (via faster-whisper), both of which ship their own native runtimes.
For GPU, install the CUDA build of `onnxruntime-gpu`; `device: cuda` below is
passed straight to CTranslate2, not to torch.

## 🔧 Configuration

The main `speech_recognition` parameters, from `config/speech_event_configuration.yaml`.
The file documents the rest, with the reasons for their values: VAD timing, the
front end's beamformer and hum-removal tuning, and the `sound_localization` and
`audio_recorder` nodes.

| Parameter | Description | Value |
|-----------|-------------|-------|
| `microphone_topic` | `naoqi_bridge_msgs/AudioBuffer` input | `/audio` |
| `device` / `compute_type` | Whisper inference device and precision | `cuda` / `float16` |
| `language` | ASR language (ISO 639-1) | `en` |
| `whisper_model_id` | HuggingFace model ID or local path | `deepdml/faster-whisper-large-v3-turbo-ct2` |
| `speech_threshold` | VAD probability that starts speech | `0.7` |
| `min_silence_duration_ms` | Silence that ends a segment (ms) | `800` |
| `action_server` | `true` = action server; `false` = continuous, publishes `/speech_event/text` | `true` |
| `front_end_enabled` | Beamform the four microphones and remove hum before VAD (see [Front end](#-front-end)) | `true` |
| `beamformer` | `none`, `delay_and_sum` or `superdirective` | `superdirective` |
| `verbose_mode` | Log VAD start/end and Whisper timing for every segment | `false` |
| `transcription_timeout_s` | How long to wait for the transcript once the utterance has ended (s) | `5.0` |
| `save_utterances_dir` | Save every utterance passed to Whisper (filtered 16 kHz WAV + `.txt` transcript) here; `""` = off | `""` |
| `voice_activity_enabled` | Publish `/speech_event/voice_activity` and `/speech_event/addressed` (see [Voice activity](#-voice-activity-someone-speaking-to-pepper)) | `true` |
| `reference_audio_topic` | What `text_to_speech` streamed to Pepper, to cancel its voice with | `/text_to_speech/reference_audio` |
| `gaze_topic` / `gaze_window_s` | Mutual gaze, and how recent a look counts for `addressed` (s) | `/face_detection/data` / `1.5` |
| `echo_speech_threshold` / `echo_margin_db` / `echo_min_reduction_db` | While Pepper speaks: Silero threshold on what the canceller leaves, how much louder it must be than what usually remains of Pepper's voice, and how much of Pepper's voice the canceller must remove before anything is decided | `0.8` / `-3` / `12` |
| `echo_microphones` | `all`: an echo canceller on each microphone, the four residuals delay-and-summed toward the front; `front_left`: one canceller on the front-left microphone | `all` |
| `echo_suppressor_enabled` / `echo_suppressor_floor_db` / `echo_suppressor_overestimate` | Residual echo suppressor after the cancellers: on/off, lowest gain (dB), and the factor on the estimated remaining echo | `true` / `-30` / `4` |
| `voice_vad_reset_s` | The voice-activity Silero's recurrent state is reset this often (two copies, half a period apart); `0` = never | `2.0` |

## 🎚️ Front end

Before VAD and Whisper, `speech_event_front_end.py` turns the four 48 kHz head
microphones into one 16 kHz channel. The beam is fixed straight ahead of the
head; `overt_attention` turns the head toward the person it attends to, so the
beam follows that person without a direction estimate. It runs on every
message, also while listening is gated off, so its filters and hum detection
see continuous audio. Audio it cannot use (not 48 kHz, or channels other than
the four head microphones) falls back to the front-left microphone, with a
warning. `front_end_enabled: false` restores the old behaviour exactly.

### Pipeline

1. **Decimation** to 16 kHz, with the filter state carried across messages, so
   message boundaries leave no trace.
2. **Beamforming** in a 512-point STFT (32 ms frames, 50 % overlap), one of:
   - `superdirective` (default): MVDR against diffuse noise, distortionless
     toward the look direction, with the diagonal loading set per frequency so
     the white-noise gain stays above `min_white_noise_gain_db`.
   - `delay_and_sum`: align the microphones on the look direction and average.
   - `none`: the front-left microphone alone, for A/B comparisons.
3. **Post-filter** (off by default): single-channel noise suppression with a
   speech-presence-probability noise tracker and a decision-directed Wiener
   gain.
4. **Hum removal** (on by default): a 70 Hz high-pass, then 4 Hz-wide notches
   at the tonal lines found in the median of the last 8 s of 1 s spectra
   (speech harmonics move, so the median drops them; hum lines do not),
   re-checked every 2 s. `hum_frequencies_hz` replaces detection with a
   fixed list.

Latency: about 18 ms (16 ms of STFT, 2 ms of decimation filter).

### What Pepper's microphones pick up

In the three CSSR4Africa sound detection recordings (`sound_angle`,
`sound_distance`, `sound_noise`), 70-82 % of the noise power in speech pauses
sits in narrow lines at the same frequencies, to 1 Hz, in all three: 50, 100,
150 and 250 Hz, 171 and 343 Hz (a fan and its harmonic), 448, 514, 934 Hz,
4 and 6 kHz. The lines are coherent across the microphones, but with lags no
sound wave can produce (2.1 ms across 6.9 cm), so they are picked up inside
the head and no beam can steer away from them. 64 % of the noise power is
below 300 Hz and 34 % in 300-1000 Hz; above 1 kHz there is almost none.

### Results

Measured with `tools/evaluate_front_ends.py` on the three recordings (119
words of known text, `data/cssr4africa_sound_references.json`), with Whisper
`faster-whisper-large-v3-turbo`, the model `speech_event` uses. "today" is
`speech_event` without the front end (`front_end_enabled: false`): the
front-left microphone, resampled per message.

Word error rate with Pepper's own noise added (the recordings' four-channel
pauses), six noise draws:

| Front end | +0 dB noise (SNR 7.8 dB) | +5 dB (2.8 dB) | +10 dB (-2.2 dB) |
|---|---|---|---|
| today | 13.2 % | 26.6 % | 55.8 % |
| hum removal only | 12.8 % | 26.3 % | 55.6 % |
| superdirective only | 12.8 % | 19.6 % | 36.2 % |
| **superdirective + hum removal (default)** | **10.6 %** | **16.5 %** | **35.8 %** |
| superdirective + hum removal + post-filter | 15.1 % | 20.4 % | 39.7 % |

Whisper on the GPU is not bit-reproducible: the same front end varies by
about 2 points between runs, so smaller differences are not real.

Exact SNR gain at +10 dB, by band. The recording and the added noise go
through the front end separately with identical filters (the beamformer,
high-pass and notches are linear; the post-filter's gains are computed on the
mixture and applied to both), so the output's speech and noise parts are
known exactly. "Speech" is the change in the talker's level, 300-3400 Hz.

| Front end | < 300 Hz | 300 Hz-1 kHz | 1-3.4 kHz | 3.4-8 kHz | speech |
|---|---|---|---|---|---|
| hum removal only | +3.3 dB | +1.6 dB | +0.0 dB | +0.2 dB | -0.2 dB |
| superdirective only | +1.7 dB | +0.1 dB | +1.8 dB | +0.7 dB | -1.6 dB |
| superdirective + hum removal | +5.7 dB | +1.9 dB | +1.9 dB | +0.8 dB | -1.9 dB |
| ... + post-filter | +11.2 dB | +8.4 dB | +7.5 dB | +1.3 dB | -5.3 dB |

What the two tables say together:

- Hum removal takes the most noise out (below 1 kHz, where it is), but on
  its own does not help Whisper, which already copes with steady hum. With
  the beamformer, it helps at +0 and +5 dB.
- The beamformer's gain is only about 2 dB, mostly in 1-3.4 kHz where the
  consonants are, and it is the change that helps recognition most.
- The post-filter has the largest SNR gain and the worst recognition: it cuts
  the talker by 4-5 dB and distorts it. A higher SNR is not a better input to
  Whisper, which is why it ships off.

On the recordings as they are (no noise added), hum removal lowers the pause
level by 5-7 dB and raises the estimated SNR (300-3400 Hz) by 3-6 dB; word
error rates are 0-3 % for the counting and distance recordings with every
front end, and 15-19 % for `sound_angle`, where the talker moves from the robot's
right to its left.

### Evaluating a front end

`tools/evaluate_front_ends.py` takes four-channel 48 kHz WAVs (from
`speech_event_recorder`, or `scripts/convert_cssr4africa_audio_bags.py
--wav-dir`) and a manifest of what is said in them
(`data/cssr4africa_sound_references.json`), and prints the tables above. Run
it in the sound venv:

```bash
~/ros2_ws/.venvs/sound/bin/python3 speech_event/tools/evaluate_front_ends.py \
    --wav-dir <dir with sound_angle.wav, sound_distance.wav, sound_noise.wav>
```

## 🗣️ Voice activity: someone speaking to Pepper

Two topics say, on every microphone message (about 12 a second), whether
someone other than Pepper is speaking, also while Pepper itself talks and
speech recognition is muted:

- `/speech_event/voice_activity` (`std_msgs/Bool`): someone is speaking now.
- `/speech_event/addressed` (`std_msgs/Bool`): someone is speaking and was
  looking at Pepper when they started (mutual gaze on `/face_detection/data`
  within `gaze_window_s`); it stays true until they stop, even if they look
  away meanwhile.

While Pepper is silent this is Silero VAD on the front end's output, as for
speech recognition. While Pepper speaks, its microphones hear it far louder
than any visitor, so its voice is first cancelled with the exact audio
`text_to_speech` streamed to it (`/text_to_speech/reference_audio`):

1. Each chunk of Pepper's speech is placed on the microphones' timeline by
   its header stamp: `text_to_speech` stamps a chunk when it sends it,
   naoqi_driver a microphone message when it receives it, both on this
   computer's clock (without stamps, by when speech_event receives them).
   Pepper's voice reaches the microphones about 0.7 s later, and a few
   milliseconds differently for each utterance, so the delay is measured on
   each utterance about 1.6 s into it (GCC-PHAT, to 1/32 of a sample).
2. An adaptive filter on each of the four raw microphones (`EchoCanceller`
   in `speech_event_echo.py`, 256 ms of echo path) predicts what that
   microphone hears of Pepper and subtracts it; the four residuals are then
   delay-and-summed toward the front (`echo_microphones`).
3. A residual echo suppressor (`ResidualEchoSuppressor`) turns down, per
   frequency, what the cancellers still leave of Pepper's voice, learnt from
   their echo estimate and Pepper's reference. Silero hears its output, with
   the front end's hum notches; its recurrent state is reset every
   `voice_vad_reset_s` (two staggered copies), because after minutes of
   Pepper's voice it stops reacting to a visitor.
4. A 32 ms frame counts as speech when what is left sounds like speech to
   Silero (`echo_speech_threshold`), is at least `echo_margin_db` louder than
   what usually remains of Pepper's voice, and does not look like Pepper's
   voice. Nothing is decided until the canceller removes at least
   `echo_min_reduction_db` of the current utterance.
5. `voice_activity` turns on after `voice_min_speech_s` of speech frames and
   off after `voice_hangover_s` without.

It needs `text_to_speech` with engine `kokoro_pepper` or `elevenlabs_pepper`
and `playback_method: stream`. With `naoqi_ros` (the default engine) there is
no audio to cancel with, and Pepper's own voice counts as someone speaking.

Limits: nothing is decided in the first 1.6 s or so of each of Pepper's
utterances, and a visitor is heard over Pepper only when louder than what is
left of Pepper's voice: the cancellers remove about 18 dB of it on the robot,
the suppressor more for the detector. On one 17-trial robot session the
settings above caught 9 of 10 visitors who spoke over Pepper (normal voice at
1.5 m, loud at 1 m, looking away) with no false stops; check them on more
recordings from the robot (below).

### Recording a test session on the robot

`tools/record_voice_session.py` runs a set of trials and records everything
the detector needs into one bag. In each trial Pepper reads a text and the
tester stays silent or speaks when the terminal shows SPEAK NOW: loudly at
1 m, normally at 1.5 m, looking away, a short "mm-hmm", or with Pepper
silent. About 12 minutes and 300 MB. The tester has to see the terminal.

```bash
# naoqi_driver with the microphones on, and text_to_speech with Kokoro, active:
ros2 launch dec_launch naoqi_driver.launch.py nao_ip:=<PEPPER_IP>
ros2 launch text_to_speech text_to_speech.launch.py tts_engine:=kokoro_pepper
ros2 lifecycle set /text_to_speech configure && ros2 lifecycle set /text_to_speech activate
# optional: face_detection (for addressed) and speech_event (its live decisions are recorded too)

python3 ~/ros2_ws/src/pepper4dec/speech_event/tools/record_voice_session.py
```

`--only loud_1m quiet` runs only some kinds of trial, `--repeat 2` runs the set
twice; the bag goes to `~/ros2_ws/bags/voice_session_<date>_<time>` unless
`--out` says otherwise.

### Evaluating

`tools/evaluate_voice_activity.py` replays a bag through the node's own code
and settings (from the configuration file) and reports how much of Pepper's
voice was removed, which prompted interruptions were caught and how soon,
and false stops: someone "speaking" over Pepper with no prompt to explain it,
per minute of Pepper's speech. `--sweep` tries other values of
`echo_speech_threshold`, `echo_margin_db` and `echo_min_reduction_db`;
`--set name=value` changes one setting; `--labels FILE` scores against
hand-marked speech (`start_s end_s` per line), for any bag with `/audio` and
`/text_to_speech/reference_audio`, e.g. a tour. In the sound venv, with ROS
sourced:

```bash
~/ros2_ws/.venvs/sound/bin/python3 ~/ros2_ws/src/pepper4dec/speech_event/tools/evaluate_voice_activity.py \
    ~/ros2_ws/bags/voice_session_<date>_<time> --sweep
```

## 🚀 Running

```bash
# Source the workspace
source ~/ros2_ws/install/setup.bash

# Run the speech event node (action server mode by default)
ros2 run speech_event speech_event

# Run in standalone (topic-only) mode
ros2 run speech_event speech_event --ros-args -p action_server:=false
```

### Optional Nodes

```bash
# Audio recorder (for debugging/data collection), on its own or with the launch
ros2 run speech_event speech_event_recorder
ros2 launch speech_event speech_event.launch.py record_audio:=true

# Sound-source localization (requires 4-mic array)
ros2 run speech_event speech_event_localization
```

The recorder is off unless asked for: `speech_event.launch.py` (and `dec_system.launch.py`) start it only with `record_audio:=true`. It writes the raw 4-microphone stream, about 1.4 GB an hour, to `~/.ros/speech_event/pepper_audio_<YYYYmmdd-HHMMSS>_48000Hz_4ch.wav`, and stops after `max_seconds` (1 hour in the shipped configuration; `0` = until Ctrl-C) or at the 4 GB WAV limit. Set `output_base` in the `audio_recorder` block of the configuration to write elsewhere.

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

**Action Type:** `dec_interfaces/action/SpeechRecognition`

### Goal

| Field | Type | Description |
|-------|------|-------------|
| `wait` | float64 | Maximum seconds to wait for speech onset |

### Result

| Field | Type | Description |
|-------|------|-------------|
| `transcription` | string | The transcribed speech text |

### Feedback

| Field | Type | Description |
|-------|------|-------------|
| `status` | string | "waiting", "speech", "transcribing" |

## 🎙️ Sound Source Localization

The `speech_event_localization` node provides real-time sound source localization using SRP-PHAT beamforming.

### Microphone Array Geometry (Pepper)

| Microphone | X (m) | Y (m) | Z (m) |
|------------|-------|-------|-------|
| Rear Left | -0.0267 | +0.0343 | 0.2066 |
| Rear Right | -0.0267 | -0.0343 | 0.2066 |
| Front Left | +0.0313 | +0.0343 | 0.2066 |
| Front Right | +0.0313 | -0.0343 | 0.2066 |

### Localization Published Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/sound_localization/direction` | `geometry_msgs/Vector3Stamped` | 2D unit direction vector |
| `/sound_localization/azimuth` | `std_msgs/Float32` | Azimuth angle in degrees |
| `/sound_localization/confidence` | `std_msgs/Float32` | Confidence score (0–1) |

## 📁 Package Structure

```
speech_event/
├── config/
│   └── speech_event_configuration.yaml       # ROS2 parameters
├── data/
│   ├── cssr4africa_sound_references.json     # what is said in the sound bags, for scoring
│   └── pepper_topics.yaml                    # topic name overrides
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
│   ├── speech_event_echo.py                  # Pepper's voice cancelled from the microphones
│   ├── speech_event_front_end.py             # microphone messages read; beamforming + hum removal
│   ├── speech_event_implementation.py        # the node: action server, Whisper transcription
│   ├── speech_event_voice.py                 # Silero, speech segments, voice activity + topics
│   ├── speech_event_localization.py          # SRP-PHAT sound-source localization node
│   └── speech_event_recorder.py              # standalone audio recorder (debugging)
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

### Node Lifecycle

`SpeechRecognitionNode` is a `LifecycleNode`; `dec_launch`'s `nav2_lifecycle_manager` drives it through these transitions on startup (the standard ROS 2 lifecycle):

| Transition | What happens |
|---|---|
| `configure` | Load Silero VAD + Whisper models, construct the front end, create publishers, `set_enabled` service, and action server |
| `activate` | Activate publishers, subscribe to `/audio` |
| `deactivate` | Destroy the audio subscription, deactivate publishers |
| `cleanup` | Destroy publishers/service/action server, release Whisper/Silero instances |
| `shutdown` | Log shutdown and exit (reachable from any state) |

## 🧪 Testing

```bash
cd ~/ros2_ws
colcon test --packages-select speech_event
colcon test-result --verbose
```

Besides the linters, this runs unit tests for the voice activity detector (`test_echo.py`: the canceller on a synthetic echo, the delay to a fraction of a sample, each utterance cancelled at its own delay, Pepper alone never taken for a visitor, a visitor over Pepper heard, also with four microphones and the residual echo suppressor, the suppressor keeping a visitor, the staggered Silero resets, the mutual-gaze latch), the front end (`test_front_end.py`: a distortionless beam toward the look direction, the white-noise-gain bound, side rejection, block-size independence, the decimator's bands, hum lines found and removed without notching a moving voice, and the fallback for audio it cannot beamform), the audio-gap watchdog, the localization angle helpers, and the recorder's output path and recording limit.

## 💡 Support

For issues or questions:
- Create an issue on the [pepper4dec GitHub repository](https://github.com/yohatad/pepper4dec/issues)
- Contact: <a href="mailto:yohatad123@gmail.com">yohatad123@gmail.com</a>

## 🧠 Pretrained Models
Whisper (`faster-whisper`) and Silero VAD are both MIT-licensed upstream —
see [MODELS.md](../MODELS.md) at the repo root for full attribution and
licensing details on every model used across pepper4dec.

## 📜 License
Copyright (C) 2025 Carnegie Mellon University Africa
Licensed under the BSD-3-Clause License. See individual package licenses for details.
