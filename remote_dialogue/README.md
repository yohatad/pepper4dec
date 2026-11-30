<div align="center">
<h1>Remote Dialogue</h1>
</div>

<div align="center">
  <img src="../images/upanzi-logo.svg" alt="Upanzi Logo" style="width:70%; height:auto;">
</div>

The **Remote Dialogue Package** connects Pepper to the remote `/ws/pepper` voice server (API v1.1). The server runs speech recognition, retrieval, the language model and speech synthesis on a GPU server, in several languages (English and Kinyarwanda tested; Amharic, Swahili and French supported). All the audio processing is done on the robot, exactly as speech_event does it for Whisper: the microphones are filtered, the VAD cuts out each utterance, and the server gets only that filtered utterance to transcribe. The node also plays the spoken replies and exposes each conversation turn as a ROS action for the behavior tree.

It replaces the local `SpeechRecognition → ConversationManager → SpeechWithFeedback` sequence with one `RemoteDialogueTurn`. The local pipeline is untouched and stays available.

## ✨ Key Features
- **Only the utterance is sent**: the robot runs speech_event's Silero VAD and segmentation (`remote_dialogue_vad.py`: start at 0.7, end after 800 ms below 0.35, 200 ms lookback, at most 10 s). When an utterance ends, it is sent as raw 16 kHz 16-bit mono PCM in 20 ms frames (640 bytes, one binary message each), followed by `end_silence_s` (1 s) of zeros so the server's end-of-speech detection closes it. The server ignores one large message, such as a whole WAV file. Nothing is sent between utterances, and an utterance dropped before it ends (too short, or the turn closed) is not sent at all
- **Filtered speech, the same as speech_event's**: the four microphones go through speech_event's front end (a superdirective beamformer toward where the head looks, and fan and mains hum removal) before the server hears them. `remote_dialogue_front_end.py` is a copy of `speech_event_front_end.py`, so each package stands alone: change both together
- **Half duplex**: the microphone is listened to only while a turn is open (one utterance per turn), never while the robot speaks or for 300 ms after
- **Exact end of playback**: replies are paced to Pepper's speaker in short pieces, and `playback_done` is timed from the samples actually sent
- **Self-reconnecting session**: reconnects after a drop with `"greet": false`, as the API asks
- **Language switching**: `set_language` service, confirmed by the server
- **Token kept out of ROS**: read from an environment variable, never a parameter, never logged

## ✅ Prerequisites
- **ROS2 Humble**, **Python 3.10**
- **naoqi_driver** with audio on (`ros2 launch dec_launch naoqi_driver.launch.py`), which publishes `/audio` and serves `/naoqi_driver/send_audio_buffer`
- The server's address and token, from the server team. The server runs in a GPU job of about two hours; a new job may come with a new address and token.

## 🛠️ Installation

```bash
cd ~/ros2_ws
colcon build --packages-up-to remote_dialogue
source install/setup.bash
```

The node runs in its own venv, `~/ros2_ws/.venvs/remote_dialogue` (`$VENV_REMOTE_DIALOGUE` in `venv_map.sh`):

```bash
python3 -m venv ~/ros2_ws/.venvs/remote_dialogue
~/ros2_ws/.venvs/remote_dialogue/bin/pip install -r ~/ros2_ws/src/pepper4dec/remote_dialogue/requirements.txt
```

The VAD model, `models/silero_vad.onnx` (git-ignored, MIT; see `MODELS.md`), comes with the other models: `scripts/fetch_models.sh`, then rebuild.

## 🔧 Configuration
Parameters are in `config/remote_dialogue_configuration.yaml`. Two settings come from the environment instead:

| Variable | Meaning |
|---|---|
| `REMOTE_DIALOGUE_TOKEN` | The server's shared secret. Required. Kept out of ROS parameters, which anyone on the ROS graph can read |
| `REMOTE_DIALOGUE_URL` | `ws://<laptop-ip>:<port>/ws/pepper`. Overrides `server_url`, since the address changes with each GPU job |

| Parameter | Description | Default |
|---|---|---|
| `server_url` | Server URL without `?token=` | `""` |
| `language` | `eng`, `kin`, `amh`, `swh`, `fra` | `eng` |
| `output_sample_rate` | Reply audio rate; 48000 is Pepper's speaker rate | `48000` |
| `greet_on_connect` | Speak the welcome line on first connect | `false` |
| `microphone_topic` | naoqi microphone topic | `/audio` |
| `front_end_enabled` | Send the front end's filtered speech; false sends `microphone_channel` alone | `true` |
| `beamformer` | `none`, `delay_and_sum` or `superdirective` | `superdirective` |
| `look_azimuth_deg` | Beam direction in the head frame, 0 = straight ahead, positive = left | `0.0` |
| `postfilter_enabled` | Noise suppression after the beam (cuts the talker by 4-5 dB) | `false` |
| `hum_removal_enabled` | High-pass plus notches at the fan and mains lines | `true` |
| `microphone_channel` | Channel sent with the front end off, or for audio it cannot take: 0 front-left, 2 front-right, 3 rear-left, 5 rear-right | `0` |
| `mic_guard_s` | Keep the microphone closed this long after the robot's speech ends | `0.3` |
| `speech_threshold` / `neg_threshold` | VAD: speech starts at this probability / a chunk below this is silence | `0.7` / `0.35` |
| `min_silence_duration_ms` | Silence that ends an utterance | `800` |
| `max_speech_duration_s` | Longest utterance | `10.0` |
| `pre_speech_buffer_ms` | Audio kept from before speech started | `200` |
| `end_silence_s` | Zeros sent after each utterance, so the server closes it | `1.0` |
| `vad_model_path` | Silero model; empty = this package's `models/silero_vad.onnx` | `""` |
| `send_audio_buffer_service` | Speaker service | `/naoqi_driver/send_audio_buffer` |
| `playback_piece_s` | Length of each piece sent to the speaker (max ~0.34 s) | `0.2` |
| `playback_lead_s` | Send the next piece when Pepper has at most this much left | `0.15` |
| `playback_tail_s` | Added to the computed playback end before `playback_done` | `0.15` |
| `turn_timeout_s` | Longest a whole turn may take | `90.0` |
| `language_timeout_s` | Wait for the server to confirm `set_language` | `5.0` |
| `reconnect_interval_s` | Pause between reconnect attempts | `3.0` |
| `verbose_mode` | Log every server message | `false` |

## 🚀 Running

```bash
export REMOTE_DIALOGUE_TOKEN=<token>
export REMOTE_DIALOGUE_URL=ws://<laptop-ip>:<port>/ws/pepper

# Terminal 1: the robot
ros2 launch dec_launch naoqi_driver.launch.py nao_ip:=<PEPPER_IP>

# Terminal 2: remote_dialogue + behavior_controller (remote_dialogue_pipeline.xml)
ros2 launch dec_launch remote_dialogue_pipeline.launch.py
ros2 launch dec_launch remote_dialogue_pipeline.launch.py language:=kin
```

Do not run `speech_event` at the same time: the server does the recognition.

With face following: Pepper looks for faces, starts a conversation when
someone within 2 m makes eye contact, keeps its head on them while they talk,
and resets the conversation for the next visitor
(`remote_dialogue_attention.xml`). The server's greeting is spoken once per
launch, to the first visitor. This needs Pepper's front camera:

```bash
ssh nao@<PEPPER_IP> ./start_camera.sh
ros2 launch dec_launch naoqi_driver.launch.py nao_ip:=<PEPPER_IP> use_camera:=true
ros2 launch dec_launch remote_dialogue_pipeline.launch.py attention:=true
```

The node alone, without the behavior tree:

```bash
ros2 launch remote_dialogue remote_dialogue.launch.py verbose_mode:=true
ros2 lifecycle set /remote_dialogue configure
ros2 lifecycle set /remote_dialogue activate

# A typed question (no microphone): Pepper speaks the answer
ros2 action send_goal /remote_dialogue dec_interfaces/action/RemoteDialogueTurn \
  "{text: 'Can you tell me about the Digital Experience Center?'}"

# A spoken turn: wait up to 20 s for the visitor
ros2 action send_goal /remote_dialogue dec_interfaces/action/RemoteDialogueTurn "{wait: 20.0}"

ros2 service call /remote_dialogue/set_language dec_interfaces/srv/SetDialogueLanguage "{language: kin}"
ros2 service call /remote_dialogue/reset dec_interfaces/srv/ResetDialogue "{greet: true}"
```

## 🖥️ ROS Interface

### Action Server

#### `/remote_dialogue` (`dec_interfaces/action/RemoteDialogueTurn`)
One conversation turn. The node opens the microphone gate, waits for the visitor to start speaking, plays the reply and returns once Pepper has finished speaking it. With `text` set, the question is sent as `text_input` and the microphone is not used. One turn at a time; a second goal is rejected.

| Goal | Type | Description |
|---|---|---|
| `wait` | float32 | Seconds to wait for the visitor to start speaking |
| `text` | string | Optional typed question |

| Result | Type | Description |
|---|---|---|
| `success` | bool | A reply was received and played to the end |
| `status` | string | `completed`, `no_speech`, `not_connected`, `disconnected`, `timeout`, `cancelled`, `busy` |
| `user_text` | string | What the server heard (or the typed `text`) |
| `assistant_text` | string | The reply, all sentences joined |
| `language` | string | Session language when the turn ended |
| `turn_id` | int32 | Server turn number |

Feedback: `state` = `waiting` / `listening` / `thinking` / `speaking`.

A turn that ends without a reply is aborted with the result filled in, so the behavior tree's `RemoteDialogueTurn` node still reports `status`.

### Services

| Service | Type | Description |
|---|---|---|
| `/remote_dialogue/set_language` | `dec_interfaces/srv/SetDialogueLanguage` | Switch language; succeeds once the server confirms |
| `/remote_dialogue/reset` | `dec_interfaces/srv/ResetDialogue` | New visitor: clear the conversation, optionally `greet` and change `language` |
| `/remote_dialogue/set_listening` | `std_srvs/srv/SetBool` | Keep the microphone gate open outside turns |

### Topics

| Topic | Type | Description |
|---|---|---|
| `/audio` (sub) | `naoqi_bridge_msgs/AudioBuffer` | Pepper's microphones |
| `/remote_dialogue/state` | `std_msgs/String` | Server state: `listening`, `thinking`, `speaking`, `idle` |
| `/remote_dialogue/transcript` | `dec_interfaces/msg/DialogueTranscript` | `user` and `assistant` lines with `turn_id` |
| `/remote_dialogue/language` | `std_msgs/String` (transient local) | Current language |
| `/remote_dialogue/connected` | `std_msgs/Bool` (transient local) | Server session ready |

### Service Clients

| Service | Type | Description |
|---|---|---|
| `/naoqi_driver/send_audio_buffer` | `naoqi_bridge_msgs/srv/SendAudioBuffer` | Reply audio, 48 kHz stereo, one piece per call |

## 🏗️ Architecture

```
/audio (48 kHz, 4 mics) ─► front end ─► 16 kHz ─► gate ─► Silero VAD ─► utterance + 1 s zeros, 20 ms frames ─► server
                           (beamformer,          │       (speech_event's
                            hum removal)         │        segmentation)
                                     open only while a turn listens,
                                     closed while Pepper speaks
server ─► reply PCM ─► queue ─► 48 kHz stereo pieces, paced ─► send_audio_buffer
                                    │
                         end of playback = samples sent ─► playback_done
server ─► state / transcript / language ─► ROS topics, action feedback and result
```

Three threads: the ROS executor (microphone callback, services, action), the WebSocket session (its own asyncio loop), and playback. The protocol and timing logic is in modules that do not touch ROS, so they are tested directly.

## 📁 Package Structure

```
remote_dialogue/
├── config/remote_dialogue_configuration.yaml
├── launch/remote_dialogue.launch.py
├── models/silero_vad.onnx                       # git-ignored: scripts/fetch_models.sh
├── scripts/remote_dialogue                      # venv launcher for `ros2 run`
├── remote_dialogue/
│   ├── remote_dialogue_application.py           # entry point, ROS interface docs
│   ├── remote_dialogue_implementation.py        # lifecycle node
│   ├── remote_dialogue_session.py               # WebSocket client, reconnects
│   ├── remote_dialogue_logic.py                 # playback pacing, mic gate, turn outcome
│   ├── remote_dialogue_audio.py                 # format conversion
│   ├── remote_dialogue_vad.py                   # Silero VAD, speech_event's segmentation
│   └── remote_dialogue_front_end.py             # beamformer, hum removal (copy of speech_event's)
├── test/
│   ├── voice_server_stub.py                     # stub of the /ws/pepper server
│   ├── test_audio.py, test_logic.py             # pure unit tests
│   ├── test_front_end.py                        # the front end (same tests as speech_event's)
│   ├── test_vad.py                              # segmentation, chunk by chunk; the Silero model
│   ├── test_session.py                          # client against the server stub
│   ├── test_node.py                             # node + driver + Pepper and server stubs
│   └── test_flake8.py, test_pep257.py
├── requirements.txt
├── package.xml, setup.py, setup.cfg
└── README.md
```

## 🧪 Testing

```bash
cd ~/ros2_ws
colcon test --packages-select remote_dialogue
colcon test-result --verbose
```

No robot or real server is needed. `test_node.py` exercises the node with a driver and two stubs:
- **Driver** (`DialogueDriver`): sends `RemoteDialogueTurn` goals, calls `set_language`, `reset` and `set_listening`, and records what the node publishes, as the behavior tree would.
- **Voice server stub** (`voice_server_stub.py`, `VoiceServerStub`): implements the `/ws/pepper` protocol: 20 ms PCM frames, an utterance closed by 1 s of zeros.
- **EnergyVad**, in place of Silero in `test_node.py` (Silero does not take the Pepper stub's sine for speech); `test_vad.py` tests the real model.
- **Pepper stub** (`PepperStub`, for naoqi_driver): publishes `/audio` at real-time rate, serves `send_audio_buffer`, and echoes its own speaker into its microphones.

`test_session.py` runs the WebSocket client alone against the voice server stub. The tests check that:
- no utterance reaches the server while a reply plays, and nothing between turns;
- each utterance arrives as 640-byte frames of the expected length, then 1 s of zeros;
- `playback_done` arrives only after the last sample has played;
- typed and spoken turns, language changes, resets and reconnects all work.

## ⚠️ Not Yet Handled
These are left for the server team, once the pipeline runs on the robot:
- **No intent:** the server returns no intent (navigation, stop, yes/no), and it refuses movement requests.
- **No scripted lines:** the server can't speak exact text, such as the tour's fixed lines in Kinyarwanda or Amharic.
- **No exhibit context:** there's no way to tell the server which exhibit the robot is at.
- **No interrupting:** a visitor can't cut in while the robot speaks.

## 💡 Support

For issues or questions:
- Create an issue on the [pepper4dec GitHub repository](https://github.com/yohatad/pepper4dec/issues)
- Contact: <a href="mailto:yohatad123@gmail.com">yohatad123@gmail.com</a>
