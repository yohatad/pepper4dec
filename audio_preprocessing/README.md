# audio_preprocessing

A beamforming front-end for Pepper's four head microphones. It takes the
48 kHz four-channel `/audio` stream from `naoqi_driver2`, steers a fixed beam
toward the head's look direction, and publishes one enhanced 16 kHz channel on
`/audio/enhanced`, the rate Silero VAD and Whisper use.

Pepper's microphones are on its head, and `overt_attention` turns the head
toward the person it attends to, so the default beam, straight ahead, follows
that person without a direction estimate.

## Pipeline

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

Latency: about 18 ms (16 ms of STFT, 2 ms of decimation filter).

## Why superdirective, and why the post-filter is off

Pepper's microphones are 5.8 cm (front to rear) and 6.9 cm (left to right)
apart. Below about 1 kHz, where most speech energy is, delay-and-sum hardly
steers at all at that size: its diffuse-noise directivity is 0.5 dB at 500 Hz.
Superdirective keeps about 6 dB from 250 Hz up, at the price of amplifying
microphone self-noise at low frequencies, which `min_white_noise_gain_db`
bounds.

Measured on the three CSSR4Africa sound detection recordings
(`sound_angle`, `sound_distance`, `sound_noise`; 85 words of known text),
with more of Pepper's own four-channel noise added from the pauses of the same
recordings, transcribed by `faster-whisper-large-v3-turbo` (the model
`speech_event` uses), mean word error rate over six noise draws:

| Front-end | +0 dB noise | +5 dB | +10 dB (about 0 dB SNR) |
|---|---|---|---|
| speech_event today (front-left, resampled per message) | 7.3 % | 18.4 % | 42.0 % |
| `delay_and_sum` | 6.1 % | 12.0 % | 29.2 % |
| `superdirective` | 6.9 % | 9.8 % | 17.8 % |
| `delay_and_sum` + post-filter | 5.7 % | 11.8 % | 36.5 % |
| `superdirective` + post-filter | 6.7 % | 10.6 % | 22.0 % |

`superdirective` beat today's front end in all six draws at +10 dB. The
post-filter made the hardest condition worse, and on the recordings with no
noise added it caused the only transcription errors seen ("CSSR for Africa"
heard as "CSA Sarfo Africa"). Limits of this test: 85 words from three
recordings, one room, and only the robot's own noise; see the open items below.

## Topics

| Direction | Topic | Type |
|---|---|---|
| in | `/audio` (`microphone_topic`) | `naoqi_bridge_msgs/AudioBuffer`, 4 channels, 48 kHz |
| out | `/audio/enhanced` (`output_topic`) | `naoqi_bridge_msgs/AudioBuffer`, 1 channel, 16 kHz |

The output channel is labelled `output_channel_label`, front left (0) by
default, because that is the channel `speech_event` reads. To use the
enhanced audio, point `speech_event`'s `microphone_topic` at
`/audio/enhanced`; it then also skips its own resampling.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `microphone_topic` | `/audio` | Input topic |
| `output_topic` | `/audio/enhanced` | Output topic |
| `beamformer` | `superdirective` | `none`, `delay_and_sum` or `superdirective` |
| `look_azimuth_deg` | `0.0` | Beam direction in the head frame, + = left (REP 103) |
| `min_white_noise_gain_db` | `-10.0` | Lowest white-noise gain allowed for `superdirective` |
| `postfilter_enabled` | `false` | Single-channel noise suppression after the beam |
| `postfilter_gain_floor_db` | `-12.0` | Lowest post-filter gain |
| `output_channel_label` | `0` | AudioBuffer channel enum of the output channel |
| `verbose_mode` | `false` | Log the processing load every 10 s |

All are set in `config/audio_preprocessing_configuration.yaml`.

## Running

```bash
ros2 launch audio_preprocessing audio_preprocessing.launch.py
```

Against a recording instead of the robot, with the ROS 2 copies of the
CSSR4Africa bags (`scripts/convert_cssr4africa_audio_bags.py`):

```bash
ros2 bag play <bags>/sound_detection_test/data/sound_detection_test_input_sound_noise
```

## Tests

```bash
colcon test --packages-select audio_preprocessing
```

`test_dsp.py` checks the signal processing with exact signals: lossless
reconstruction with no beamforming, a distortionless beam toward the look
direction, the white-noise-gain bound, side rejection and directivity below
1 kHz, block-size independence and the decimator's bands. `test_node.py`
runs the node in-process on synthetic `AudioBuffer` messages.

## Open items

- A word-error-rate test on Pepper with scripted speech at several distances
  and angles, in DEC noise (chatter, air conditioning) and with Pepper moving:
  the measurements above use only the robot's own idle noise.
- The beam assumes the talker is where the head points. When the head is not
  turned to the talker, `look_azimuth_deg` could follow `speech_event`'s
  sound localization instead.
- Muting during the robot's own speech (echo) is not handled here.

## Author

Yohannes Tadesse Haile, Carnegie Mellon University Africa
