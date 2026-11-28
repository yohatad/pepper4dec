#!/usr/bin/env python3
"""convert_cssr4africa_audio_bags.py [--out OUT] [--src-dir DIR]

Maintainer script: build ROS2 copies of the CSSR4Africa sound detection test
bags, the four-microphone recordings of Pepper's head described in deliverable
D4.2.3 (Sound Detection and Localization). Users do not need it.

  Source (ROS1): https://github.com/cssr4africa/cssr4africa,
                 unit_tests/sound_detection_test/data/*.bag
  Target (ROS2): OUT/ros2/sound_detection_test/data/<name>/, mirroring the
                 layout of the face and person detection bags that
                 scripts/convert_cssr4africa_bags.sh writes.

The ROS1 bags carry /naoqi_driver/audio as naoqi_driver/AudioCustomMsg: one
int16 array per microphone (rearLeft, rearRight, frontLeft, frontRight), 4096
samples each at 48 kHz. rosbags-convert cannot turn that into the message
naoqi_driver2 publishes now, naoqi_bridge_msgs/msg/AudioBuffer (one interleaved
int16 array plus a channel_map), so this script does it explicitly:

  * topic /audio, the name the ROS2 driver publishes and speech_event and
    remote_dialogue subscribe to, so a bag replays straight into them;
  * frequency 48000;
  * channel_map [3, 5, 0, 2] = REAR_LEFT, REAR_RIGHT, FRONT_LEFT, FRONT_RIGHT,
    the order naoqi_driver2 (src/event/audio.cpp) reports for Pepper's
    four-microphone head, which is also the field order of the ROS1 message;
  * header.stamp = the time the ROS1 bag recorded the message (the ROS1
    message has no header), and the same time as the rosbag2 record time.

Every written message is read back and checked against the source arrays,
sample for sample; the script fails on any mismatch. Bags are written as
rosbag2 metadata version 8 with sqlite3 storage: Humble cannot parse
version 9.

Run it with the rosbags venv that convert_cssr4africa_bags.sh installs:

  ~/ros2_ws/.venv_rosbags/bin/python scripts/convert_cssr4africa_audio_bags.py

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Date: November 29, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
"""

import argparse
import os
import shutil
import sys
import time
import urllib.request
import wave

import numpy as np
from rosbags.rosbag1 import Reader as Reader1
from rosbags.rosbag2 import Reader as Reader2
from rosbags.rosbag2 import Writer as Writer2
from rosbags.typesys import get_typestore, get_types_from_msg, Stores

SRC = ('https://raw.githubusercontent.com/cssr4africa/cssr4africa/main/'
       'unit_tests/sound_detection_test/data')
NAMES = ['sound_angle', 'sound_distance', 'sound_noise']

SRC_TOPIC = '/naoqi_driver/audio'
DST_TOPIC = '/audio'
DST_TYPE = 'naoqi_bridge_msgs/msg/AudioBuffer'

# The ROS1 field order, and the AudioBuffer channel enum of each field.
FIELDS = ['rearLeft', 'rearRight', 'frontLeft', 'frontRight']
CHANNEL_MAP = [3, 5, 0, 2]

# naoqi_bridge_msgs2/msg/AudioBuffer.msg, the type naoqi_driver2 publishes.
AUDIO_BUFFER_MSG = """
std_msgs/Header header
uint16 frequency
uint8 CHANNEL_FRONT_LEFT=0
uint8 CHANNEL_FRONT_CENTER=1
uint8 CHANNEL_FRONT_RIGHT=2
uint8 CHANNEL_REAR_LEFT=3
uint8 CHANNEL_REAR_CENTER=4
uint8 CHANNEL_REAR_RIGHT=5
uint8 CHANNEL_SURROUND_LEFT=6
uint8 CHANNEL_SURROUND_RIGHT=7
uint8 CHANNEL_SUBWOOFER=8
uint8 CHANNEL_LFE=9
uint8[] channel_map
int16[] data
"""


def fetch(name, ros1_dir):
    """Download one ROS1 bag unless it is already there."""
    dst = os.path.join(ros1_dir, 'sound_detection_test_input_%s.bag' % name)
    if os.path.isfile(dst):
        return dst
    os.makedirs(ros1_dir, exist_ok=True)
    url = '%s/%s' % (SRC, os.path.basename(dst))
    print('fetch %s' % os.path.basename(dst))
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(url, dst + '.part')
            break
        except OSError as exc:
            if attempt == 4:
                sys.exit('download failed: %s (%s)' % (url, exc))
            time.sleep(5)
    with open(dst + '.part', 'rb') as fh:
        if fh.read(13) != b'#ROSBAG V2.0\n':
            sys.exit('%s is not a ROS1 bag' % url)
    os.replace(dst + '.part', dst)
    return dst


def source_messages(path):
    """Yield (record time ns, [4 int16 arrays in FIELDS order]) from a ROS1 bag."""
    with Reader1(path) as reader:
        conns = [c for c in reader.connections if c.topic == SRC_TOPIC]
        if len(conns) != 1:
            sys.exit('%s: expected one %s connection' % (path, SRC_TOPIC))
        ts1 = get_typestore(Stores.ROS1_NOETIC)
        ts1.register(get_types_from_msg(conns[0].msgdef.data, conns[0].msgtype))
        for conn, stamp, raw in reader.messages(connections=conns):
            msg = ts1.deserialize_ros1(raw, conn.msgtype)
            chans = [np.asarray(getattr(msg, f), dtype=np.int16) for f in FIELDS]
            if len({c.size for c in chans}) != 1:
                sys.exit('%s: channels of unequal length at %d' % (path, stamp))
            yield stamp, chans


def convert(src, dst, ts2):
    """Write one ROS2 bag; return (messages, seconds, samples per channel)."""
    audio_t = ts2.types[DST_TYPE]
    header_t = ts2.types['std_msgs/msg/Header']
    time_t = ts2.types['builtin_interfaces/msg/Time']
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    count, samples, first, last = 0, 0, None, None
    with Writer2(dst, version=8) as writer:
        conn = writer.add_connection(DST_TOPIC, DST_TYPE, typestore=ts2)
        for stamp, chans in source_messages(src):
            # Interleave: frame k holds sample k of each channel, in map order.
            data = np.stack(chans, axis=1).reshape(-1)
            msg = audio_t(
                header=header_t(
                    stamp=time_t(sec=stamp // 10**9, nanosec=stamp % 10**9),
                    frame_id=''),
                frequency=48000,
                channel_map=np.array(CHANNEL_MAP, dtype=np.uint8),
                data=data)
            writer.write(conn, stamp, ts2.serialize_cdr(msg, DST_TYPE))
            count += 1
            samples += chans[0].size
            first = stamp if first is None else first
            last = stamp
    return count, (last - first) / 1e9, samples


def verify(src, dst, ts2):
    """Read the ROS2 bag back and compare it with the source, sample for sample."""
    with Reader2(dst) as reader:
        conns = [c for c in reader.connections if c.topic == DST_TOPIC]
        out = ((s, ts2.deserialize_cdr(r, c.msgtype))
               for c, s, r in reader.messages(connections=conns))
        n = 0
        for (s_src, chans), (s_dst, msg) in zip(source_messages(src), out):
            n += 1
            cmap = list(msg.channel_map)
            frames = np.asarray(msg.data).reshape(-1, len(cmap))
            ok = (s_src == s_dst and msg.frequency == 48000 and cmap == CHANNEL_MAP
                  and all(np.array_equal(frames[:, i], chans[i]) for i in range(4)))
            if not ok:
                sys.exit('%s: message %d does not match its source' % (dst, n))
        if n != reader.message_count:
            sys.exit('%s: %d messages read back, %d in the bag' % (
                dst, n, reader.message_count))
    return n


def write_wav(src, path):
    """Write the ROS1 bag's microphones as a 4-channel 48 kHz int16 WAV.

    Channels in CHANNEL_MAP order (rear left, rear right, front left, front
    right), the order speech_event_recorder also writes, so
    audio_preprocessing/tools/evaluate_front_ends.py reads both alike.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, 'wb') as w:
        w.setnchannels(len(FIELDS))
        w.setsampwidth(2)
        w.setframerate(48000)
        for _, chans in source_messages(src):
            w.writeframes(np.stack(chans, axis=1).astype('<i2').tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=os.path.expanduser(
        '~/ros2_ws/bags/staging_cssr4africa_ros2'))
    ap.add_argument('--src-dir', default=None,
                    help='directory already holding the ROS1 .bag files')
    ap.add_argument('--wav-dir', default=None,
                    help='also write each recording as a 4-channel 48 kHz WAV here')
    args = ap.parse_args()

    ros1_dir = args.src_dir or os.path.join(args.out, 'ros1', 'sound_detection_test', 'data')
    ts2 = get_typestore(Stores.ROS2_HUMBLE)
    ts2.register(get_types_from_msg(AUDIO_BUFFER_MSG, DST_TYPE))

    print('%-48s %6s %8s %12s' % ('bag', 'msgs', 'seconds', 'samples/ch'))
    for name in NAMES:
        src = fetch(name, ros1_dir)
        stem = 'sound_detection_test_input_%s' % name
        dst = os.path.join(args.out, 'ros2', 'sound_detection_test', 'data', stem)
        count, seconds, samples = convert(src, dst, ts2)
        checked = verify(src, dst, ts2)
        assert checked == count
        print('%-48s %6d %8.1f %12d  verified' % (stem, count, seconds, samples))
        if args.wav_dir:
            write_wav(src, os.path.join(args.wav_dir, name + '.wav'))
    print('ROS2 audio bags ready in %s' % os.path.join(args.out, 'ros2', 'sound_detection_test'))


if __name__ == '__main__':
    main()
