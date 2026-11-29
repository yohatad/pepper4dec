# audio_preprocessing

A front end for Pepper's four head microphones. It takes the 48 kHz
four-channel `/audio` stream from `naoqi_driver2`, steers a fixed beam toward
the head's look direction, removes the fan and mains hum, and publishes one
enhanced 16 kHz channel on `/audio/enhanced`, the rate Silero VAD and Whisper
use.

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
4. **Hum removal** (on by default): a 70 Hz high-pass, then 4 Hz-wide notches
   at the tonal lines found in the median of the last 8 s of 1 s spectra
   (speech harmonics move, so the median drops them; hum lines do not),
   re-checked every 2 s. `hum_frequencies_hz` replaces detection with a
   fixed list.

Latency: about 18 ms (16 ms of STFT, 2 ms of decimation filter).

## What Pepper's microphones pick up

In the three CSSR4Africa sound detection recordings (`sound_angle`,
`sound_distance`, `sound_noise`), 70-82 % of the noise power in speech pauses
sits in narrow lines at the same frequencies, to 1 Hz, in all three: 50, 100,
150 and 250 Hz, 171 and 343 Hz (a fan and its harmonic), 448, 514, 934 Hz,
4 and 6 kHz. The lines are coherent across the microphones, but with lags no
sound wave can produce (2.1 ms across 6.9 cm), so they are picked up inside
the head and no beam can steer away from them. 64 % of the noise power is
below 300 Hz and 34 % in 300-1000 Hz; above 1 kHz there is almost none.

## Results

Measured with `tools/evaluate_front_ends.py` on the three recordings (119
words of known text, `data/cssr4africa_sound_references.json`), with Whisper
`faster-whisper-large-v3-turbo`, the model `speech_event` uses. "today" is
`speech_event` now: the front-left microphone, resampled per message.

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
| `hum_removal_enabled` | `true` | High-pass and notches at the hum lines |
| `hum_highpass_hz` | `70.0` | High-pass corner; 0 = none |
| `hum_max_frequency_hz` | `7500.0` | Highest line notched |
| `hum_min_prominence_db` | `10.0` | How far above the local floor a line must stand |
| `hum_notch_bandwidth_hz` | `4.0` | Width of each notch |
| `hum_max_lines` | `20` | Most notches at once |
| `hum_frequencies_hz` | `""` | Comma-separated fixed lines, e.g. `"50,100,171,343"`; empty = detect |
| `output_channel_label` | `0` | AudioBuffer channel enum of the output channel |
| `verbose_mode` | `false` | Log the hum lines when they change, and the load every 10 s |

All are set in `config/audio_preprocessing_configuration.yaml`.

To switch the processing off, set `beamformer: "none"` and
`hum_removal_enabled: false`; only the conversion to 16 kHz is left. To
bypass the node entirely, leave `speech_event`'s `microphone_topic` on
`/audio`. A parameter file passed later overrides the package one (a bare
`-p` does not override a node-named YAML entry):

```bash
ros2 run audio_preprocessing audio_preprocessing --ros-args \
    --params-file <package share>/config/audio_preprocessing_configuration.yaml \
    --params-file my_overrides.yaml
```

## Running

```bash
ros2 launch audio_preprocessing audio_preprocessing.launch.py
```

Against a recording instead of the robot, with the ROS 2 copies of the
CSSR4Africa bags (`scripts/convert_cssr4africa_audio_bags.py`):

```bash
ros2 bag play <bags>/sound_detection_test/data/sound_detection_test_input_sound_noise
```

## Evaluating a front end

`tools/evaluate_front_ends.py` takes four-channel 48 kHz WAVs, as
`speech_event_recorder` writes them (or
`scripts/convert_cssr4africa_audio_bags.py --wav-dir`), and a manifest of what
is said in them, and prints the tables above. It needs numpy, scipy and, for
word error rates, faster_whisper, so run it in the sound venv:

```bash
~/ros2_ws/.venvs/sound/bin/python3 audio_preprocessing/tools/evaluate_front_ends.py \
    --wav-dir <dir with sound_angle.wav, sound_distance.wav, sound_noise.wav>
```

For a new recording, add it to a manifest like
`data/cssr4africa_sound_references.json` (file, channel order, and the text
of each segment) and pass `--manifest`.

## Tests

```bash
colcon test --packages-select audio_preprocessing
```

`test_dsp.py` checks the signal processing with exact signals: lossless
reconstruction with no beamforming, a distortionless beam toward the look
direction, the white-noise-gain bound, side rejection and directivity below
1 kHz, block-size independence, the decimator's bands, and that hum removal
finds and removes the lines, leaves the rest of the spectrum, does not notch a
moving voice or white noise, and switches notches at the same sample however
the input is split. `test_node.py` runs the node in-process on synthetic
`AudioBuffer` messages.

## Open items

- A recording on Pepper with scripted speech at several distances and angles,
  in DEC noise (chatter, air conditioning) and with Pepper moving: the
  numbers above use only the robot's own idle noise, added digitally.
- The beam assumes the talker is where the head points. When the head is not
  turned to the talker, `look_azimuth_deg` could follow `speech_event`'s
  sound localization instead.
- Muting during the robot's own speech (echo) is not handled here.

## Author

Yohannes Tadesse Haile, Carnegie Mellon University Africa
