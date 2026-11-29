"""audio_preprocessing_implementation.py

AudioPreprocessingNode: subscribes to Pepper's four-microphone /audio stream,
beamforms it toward the head's look direction, removes the fan and mains hum,
and publishes one enhanced 16 kHz channel for speech recognition. The signal
processing lives in audio_preprocessing_dsp.py; this file is only the ROS
wiring.

The beam is fixed in the head frame. Pepper's microphones are on its head and
overt_attention turns the head toward the person it attends to, so the default
look direction, straight ahead (0 degrees), follows that person without any
direction estimate.

The output is an ordinary naoqi_bridge_msgs/AudioBuffer: frequency 16000,
one channel, labelled with `output_channel_label` (front left by default,
the channel speech_event reads), so an existing consumer only needs its
microphone topic pointed at /audio/enhanced. At 16 kHz speech_event also
skips its own per-message resampling.

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: November 29, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import time

import numpy as np
import rclpy
from naoqi_bridge_msgs.msg import AudioBuffer
from rclpy.node import Node

from audio_preprocessing import audio_preprocessing_dsp as dsp


class AudioPreprocessingNode(Node):
    """Beamform /audio into one enhanced 16 kHz channel on /audio/enhanced."""

    def __init__(self):
        """Declare the parameters and wire the topics; the DSP starts on the first message."""
        super().__init__('audio_preprocessing')
        self.declare_parameter('microphone_topic', '/audio')
        self.declare_parameter('output_topic', '/audio/enhanced')
        self.declare_parameter('beamformer', 'superdirective')
        self.declare_parameter('look_azimuth_deg', 0.0)
        self.declare_parameter('min_white_noise_gain_db', -10.0)
        self.declare_parameter('postfilter_enabled', False)
        self.declare_parameter('postfilter_gain_floor_db', -12.0)
        self.declare_parameter('hum_removal_enabled', True)
        self.declare_parameter('hum_highpass_hz', 70.0)
        self.declare_parameter('hum_max_frequency_hz', 7500.0)
        self.declare_parameter('hum_min_prominence_db', 10.0)
        self.declare_parameter('hum_notch_bandwidth_hz', 4.0)
        self.declare_parameter('hum_max_lines', 20)
        # Comma-separated Hz; empty = detect. A string, because an empty list
        # in a Humble parameter file has no type and fails to load.
        self.declare_parameter('hum_frequencies_hz', '')
        self.declare_parameter('output_channel_label', int(AudioBuffer.CHANNEL_FRONT_LEFT))
        self.declare_parameter('verbose_mode', False)

        p = self.get_parameter
        self.microphone_topic = p('microphone_topic').value
        self.output_topic = p('output_topic').value
        self.beamformer = p('beamformer').value
        self.look_azimuth_deg = float(p('look_azimuth_deg').value)
        self.min_wng_db = float(p('min_white_noise_gain_db').value)
        self.postfilter_enabled = bool(p('postfilter_enabled').value)
        self.postfilter_floor_db = float(p('postfilter_gain_floor_db').value)
        self.hum_enabled = bool(p('hum_removal_enabled').value)
        self.hum_args = dict(
            highpass_hz=float(p('hum_highpass_hz').value),
            max_frequency_hz=float(p('hum_max_frequency_hz').value),
            min_prominence_db=float(p('hum_min_prominence_db').value),
            bandwidth_hz=float(p('hum_notch_bandwidth_hz').value),
            max_lines=int(p('hum_max_lines').value))
        fixed = str(p('hum_frequencies_hz').value).strip()
        self.hum_fixed = [float(f) for f in fixed.split(',') if f.strip()] if fixed else None
        self.hum_lines = []
        self.output_label = int(p('output_channel_label').value)
        self.verbose_mode = bool(p('verbose_mode').value)

        if self.beamformer not in dsp.BEAMFORMERS:
            raise ValueError('beamformer must be one of %s, not %r' % (
                dsp.BEAMFORMERS, self.beamformer))

        self.pipeline = None
        self.channel_map = None
        self.messages = 0
        self.busy_s = 0.0
        self.last_report = time.monotonic()

        # 50 messages = 4.3 s of audio. With a depth of 10, a stall of under a
        # second dropped messages outright, i.e. words lost from a transcript.
        self.publisher = self.create_publisher(AudioBuffer, self.output_topic, 50)
        self.subscription = self.create_subscription(
            AudioBuffer, self.microphone_topic, self.audio_callback, 50)
        self.get_logger().info(
            'audio_preprocessing: %s -> %s | beamformer %s at %.0f deg, WNG >= %.1f dB, '
            'post-filter %s' % (
                self.microphone_topic, self.output_topic, self.beamformer,
                self.look_azimuth_deg, self.min_wng_db,
                'on (floor %.0f dB)' % self.postfilter_floor_db if self.postfilter_enabled
                else 'off'))
        self.get_logger().info('audio_preprocessing: hum removal %s' % (
            'off' if not self.hum_enabled else
            'at %s Hz' % self.hum_fixed if self.hum_fixed else
            'on (high-pass %.0f Hz, notches at detected lines)' % self.hum_args['highpass_hz']))

    def build_pipeline(self, channel_map):
        """(Re)build the DSP chain for this channel order; False if it cannot be built."""
        postfilter = (dsp.PostFilter(gain_floor_db=self.postfilter_floor_db)
                      if self.postfilter_enabled else None)
        hum = (dsp.HumRemover(fixed_frequencies=self.hum_fixed, **self.hum_args)
               if self.hum_enabled else None)
        try:
            self.pipeline = dsp.Pipeline(channel_map, self.beamformer, self.look_azimuth_deg,
                                         self.min_wng_db, postfilter, hum)
        except ValueError as exc:
            self.get_logger().error('audio_preprocessing: %s; dropping audio' % exc)
            self.pipeline = None
            return False
        self.channel_map = list(channel_map)
        self.get_logger().info('audio_preprocessing: input channel_map %s' % self.channel_map)
        return True

    def audio_callback(self, msg):
        """Process one AudioBuffer and publish whatever output it completes."""
        if msg.frequency != dsp.INPUT_RATE:
            self.get_logger().error(
                'audio_preprocessing: input at %d Hz, expected %d; dropping it' % (
                    msg.frequency, dsp.INPUT_RATE), throttle_duration_sec=10.0)
            return
        channel_map = list(msg.channel_map)
        if channel_map != self.channel_map:
            if self.channel_map is not None:
                self.get_logger().warn('audio_preprocessing: channel_map changed to %s; '
                                       'restarting the filters' % channel_map)
            self.channel_map = None
            if not self.build_pipeline(channel_map):
                self.channel_map = channel_map   # do not retry every message
                return
        if self.pipeline is None:
            return
        data = np.asarray(msg.data, dtype=np.int16)
        channels = len(channel_map)
        if channels == 0 or data.size % channels:
            self.get_logger().error('audio_preprocessing: %d samples do not split into %d '
                                    'channels; dropping it' % (data.size, channels),
                                    throttle_duration_sec=10.0)
            return

        t0 = time.monotonic()
        mono = self.pipeline.process(data.reshape(-1, channels))
        self.busy_s += time.monotonic() - t0
        self.messages += 1
        if mono.size:
            out = AudioBuffer()
            # The input's stamp; the output lags it by the filters' ~18 ms.
            out.header = msg.header
            out.frequency = dsp.OUTPUT_RATE
            out.channel_map = [self.output_label]
            out.data = np.clip(np.round(mono), -32768, 32767).astype(np.int16).tolist()
            self.publisher.publish(out)
        self.report()

    def report(self):
        """With verbose_mode: hum lines when they change; the load every 10 s."""
        if not self.verbose_mode:
            return
        hum = self.pipeline.hum_remover if self.pipeline is not None else None
        if hum is not None and hum.frequencies() != self.hum_lines:
            self.hum_lines = hum.frequencies()
            self.get_logger().info('audio_preprocessing: notching %d hum lines: %s Hz' % (
                len(self.hum_lines), ' '.join('%.0f' % f for f in self.hum_lines)))
        now = time.monotonic()
        if now - self.last_report < 10.0:
            return
        audio_s = self.messages * 4096.0 / dsp.INPUT_RATE
        self.get_logger().info('audio_preprocessing: %d messages, %.1f s of audio, '
                               'processing %.1f %% of real time' % (
                                   self.messages, audio_s,
                                   100.0 * self.busy_s / max(audio_s, 1e-9)))
        self.last_report = now


def main(args=None):
    """Spin AudioPreprocessingNode until shutdown."""
    rclpy.init(args=args)
    node = AudioPreprocessingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
