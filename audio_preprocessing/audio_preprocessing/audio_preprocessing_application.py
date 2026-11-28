"""audio_preprocessing_application.py

Entry point for the audio_preprocessing node.

The node beamforms Pepper's four head microphones toward the head's look
direction, removes the fan and mains hum, and publishes one enhanced channel
at the rate speech recognition uses (see audio_preprocessing_implementation.py and
audio_preprocessing_dsp.py).

Subscribers:
    /audio (naoqi_bridge_msgs/AudioBuffer)
        Four interleaved microphone channels at 48 kHz, as naoqi_driver2
        publishes them (topic set by `microphone_topic`).

Publishers:
    /audio/enhanced (naoqi_bridge_msgs/AudioBuffer)
        One channel at 16 kHz, labelled `output_channel_label` (topic set by
        `output_topic`). About 18 ms behind the input.

Parameters (code defaults; overridden by audio_preprocessing_configuration.yaml):
    microphone_topic (string, default: "/audio")
    output_topic (string, default: "/audio/enhanced")
    beamformer (string, default: "superdirective")
    look_azimuth_deg (double, default: 0.0)
    min_white_noise_gain_db (double, default: -10.0)
    postfilter_enabled (bool, default: false)
    postfilter_gain_floor_db (double, default: -12.0)
    hum_removal_enabled (bool, default: true)
    hum_highpass_hz (double, default: 70.0)
    hum_max_frequency_hz (double, default: 7500.0)
    hum_min_prominence_db (double, default: 10.0)
    hum_notch_bandwidth_hz (double, default: 4.0)
    hum_max_lines (int, default: 20)
    hum_frequencies_hz (string, default: "": detect)
    output_channel_label (int, default: 0)
    verbose_mode (bool, default: false)

Usage:
    ros2 run audio_preprocessing audio_preprocessing
    ros2 launch audio_preprocessing audio_preprocessing.launch.py

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: November 29, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

from audio_preprocessing.audio_preprocessing_implementation import main as _main


def main(args=None):
    """Run the node."""
    _main(args)


if __name__ == '__main__':
    main()
