"""
calibrate_voice_levels.py: make Pepper's three voices equally loud, measured on the robot.

Pepper says the same sentence with its own voice (ALTextToSpeech, at
naoqi_volume), with Kokoro and with ElevenLabs (both streamed to its speakers
exactly as text_to_speech streams them: stream_volume, the engine's gain, the
soft limiter), and listens to each through its own microphones (/audio). It
prints each voice's speech level and the gains that bring Kokoro and
ElevenLabs to the level of Pepper's own voice, at whatever master volume the
robot is set to (40 % for tests):

    ros2 run text_to_speech calibrate_voice_levels
    ros2 run text_to_speech calibrate_voice_levels --repeat 3 --sentence "..."

Run it in a quiet room with nobody talking: the microphones hear the room as
well. Nothing is recorded to disk, and no audio leaves the laptop.

Needs naoqi_driver running (the speech action, send_audio_buffer and /audio),
and text_to_speech NOT running (it would talk over the measurement).
ElevenLabs needs ELEVENLABS_API_KEY in the environment; without it, that
voice is skipped.

Settings come from text_to_speech's configuration file (the installed one,
or --config): stream_volume, kokoro_gain_db, elevenlabs_gain_db,
naoqi_volume, voice, and the ElevenLabs voice and model.

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: December 31, 2026
Version: v1.0

Copyright (C) 2026 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import argparse
import math
import os
import threading
import time

import numpy as np
import yaml

from text_to_speech.text_to_speech_implementation import (
    audio_to_wav_bytes,
    gain_from_db,
    iter_robot_chunks,
    naoqi_volume_tag,
    prepare_stream_audio,
    stream_elevenlabs,
    synthesize_kokoro,
)

SENTENCE = ("Welcome to the Robotics and AI Lab. Our first robot is the Roomba, "
            "a small robot that cleans the floor all by itself.")
FRAME_S = 0.02          # level frames
ACTIVE_ABOVE_DB = 10.0  # a frame is speech when this far above the room's level


def speech_level_db(samples: np.ndarray, rate: int, floor_db: float) -> float:
    """
    Active-speech level of *samples* (int16 mono) in dBFS.

    The RMS of the 20 ms frames more than ACTIVE_ABOVE_DB above the room's
    level *floor_db*, so pauses between words do not lower it. NaN without
    any such frame.
    """
    n = int(rate * FRAME_S)
    x = np.asarray(samples, dtype=np.float64) / 32768.0
    frames = x[:len(x) // n * n].reshape(-1, n)
    if frames.size == 0:
        return float('nan')
    rms = np.sqrt((frames ** 2).mean(axis=1))
    db = 20.0 * np.log10(rms + 1e-12)
    active = rms[db > floor_db + ACTIVE_ABOVE_DB]
    if active.size == 0:
        return float('nan')
    return float(20.0 * np.log10(np.sqrt((active ** 2).mean())))


def suggested_gains(levels: dict, gains: dict) -> dict:
    """
    New kokoro_gain_db / elevenlabs_gain_db that bring each engine's measured
    level to Pepper's own voice ('naoqi'), from the gains it was measured at.
    """
    out = {}
    reference = levels.get('naoqi', float('nan'))
    for engine in ('kokoro', 'elevenlabs'):
        level = levels.get(engine, float('nan'))
        if math.isnan(reference) or math.isnan(level):
            continue
        out[f'{engine}_gain_db'] = round(gains[engine] + reference - level, 1)
    return out


def default_config() -> str:
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory('text_to_speech'), 'config',
                        'text_to_speech_configuration.yaml')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--sentence', default=SENTENCE)
    parser.add_argument('--repeat', type=int, default=2, help='times each voice says it')
    parser.add_argument('--config', default='', help="text_to_speech's configuration file")
    args, _ = parser.parse_known_args()

    import rclpy
    from rclpy.action import ActionClient
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from naoqi_bridge_msgs.action import SpeechWithFeedback
    from naoqi_bridge_msgs.msg import AudioBuffer
    from naoqi_bridge_msgs.srv import SendAudioBuffer

    with open(args.config or default_config()) as f:
        p = yaml.safe_load(f)['text_to_speech']['ros__parameters']
    stream_volume = float(p.get('stream_volume', 2.0))
    gains = {'kokoro': float(p.get('kokoro_gain_db', 0.0)),
             'elevenlabs': float(p.get('elevenlabs_gain_db', 0.0))}
    naoqi_volume = float(p.get('naoqi_volume', 100.0))

    rclpy.init()
    node = Node('calibrate_voice_levels')
    lock = threading.Lock()
    mic = {'rate': 16000, 'chunks': [], 'on': False}

    def on_audio(msg):
        channels = len(msg.channel_map)
        if channels == 0 or not mic['on']:
            return
        data = np.asarray(msg.data, dtype=np.int16).reshape(-1, channels)
        front = [i for i, c in enumerate(msg.channel_map)
                 if c in (AudioBuffer.CHANNEL_FRONT_LEFT, AudioBuffer.CHANNEL_FRONT_CENTER,
                          AudioBuffer.CHANNEL_FRONT_RIGHT)] or [0]
        with lock:
            mic['rate'] = int(msg.frequency)
            mic['chunks'].append(data[:, front].mean(axis=1).astype(np.int16))

    node.create_subscription(AudioBuffer, '/audio', on_audio, 50)
    speech = ActionClient(node, SpeechWithFeedback, '/naoqi_driver/speech_with_feedback')
    send = node.create_client(SendAudioBuffer, '/naoqi_driver/send_audio_buffer')
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    def record(play, tail_s=1.0):
        """Run play() while listening; return the microphones' samples."""
        with lock:
            mic['chunks'] = []
            mic['on'] = True
        play()
        time.sleep(tail_s)
        with lock:
            mic['on'] = False
            chunks = mic['chunks']
        return np.concatenate(chunks) if chunks else np.zeros(0, np.int16)

    def say_naoqi():
        goal = SpeechWithFeedback.Goal()
        goal.say = naoqi_volume_tag(naoqi_volume / 100.0) + args.sentence
        goal.body_language_mode = 'disabled'
        done = threading.Event()

        def on_goal(future):
            handle = future.result()
            if not handle.accepted:
                done.set()
                return
            handle.get_result_async().add_done_callback(lambda _: done.set())

        speech.send_goal_async(goal).add_done_callback(on_goal)
        done.wait(timeout=60.0)

    def stream(chunks):
        for audio_list, wait in chunks:
            req = SendAudioBuffer.Request()
            req.audio_data = audio_list
            sent = threading.Event()
            send.call_async(req).add_done_callback(lambda _: sent.set())
            sent.wait(timeout=2.0)
            time.sleep(wait)
        time.sleep(0.8)     # Pepper's speaker lags what it is sent

    def say_kokoro():
        audio = synthesize_kokoro(args.sentence, p.get('voice', 'af_bella'), 24000)
        stream(prepare_stream_audio(audio_to_wav_bytes(audio, 24000),
                                    stream_volume * gain_from_db(gains['kokoro'])))

    def say_elevenlabs():
        gen, rate = stream_elevenlabs(
            args.sentence, p['elevenlabs_voice_id'], os.environ['ELEVENLABS_API_KEY'],
            model_id=p.get('elevenlabs_model', 'eleven_turbo_v2_5'),
            stability=float(p.get('elevenlabs_stability', 0.5)),
            similarity_boost=float(p.get('elevenlabs_similarity_boost', 0.75)),
            style=float(p.get('elevenlabs_style', 0.0)),
            speed=float(p.get('elevenlabs_speed', 1.0)))
        chunks = list(gen)     # all of it first: the network must not pace the measurement
        stream(iter_robot_chunks(iter(chunks), rate,
                                 stream_volume * gain_from_db(gains['elevenlabs'])))

    voices = [('naoqi', say_naoqi), ('kokoro', say_kokoro)]
    if os.environ.get('ELEVENLABS_API_KEY'):
        voices.append(('elevenlabs', say_elevenlabs))
    else:
        print('ELEVENLABS_API_KEY is not set: ElevenLabs skipped')

    if not speech.wait_for_server(timeout_sec=5.0) or not send.wait_for_service(timeout_sec=5.0):
        print('naoqi_driver is not running (speech action or send_audio_buffer missing)')
        rclpy.shutdown()
        return
    print('Listening to the room for 3 s: please keep quiet...')
    room = record(lambda: time.sleep(3.0), tail_s=0.0)
    if room.size == 0:
        print('No audio on /audio: is naoqi_driver publishing the microphones?')
        rclpy.shutdown()
        return
    floor = speech_level_db(room, mic['rate'], -200.0 - ACTIVE_ABOVE_DB)
    print(f'Room: {floor:.1f} dBFS')

    levels = {}
    for name, say in voices:
        measured = []
        for i in range(args.repeat):
            print(f'{name}: saying it ({i + 1}/{args.repeat})...')
            measured.append(speech_level_db(record(say), mic['rate'], floor))
        good = [m for m in measured if not math.isnan(m)]
        levels[name] = float(np.mean(good)) if good else float('nan')
        print(f'{name}: {", ".join(f"{m:.1f}" for m in measured)} dBFS -> {levels[name]:.1f}')

    print('\nSpeech level at the microphones (higher is louder):')
    for name, level in levels.items():
        diff = level - levels.get('naoqi', float('nan'))
        print(f'  {name:11s} {level:6.1f} dBFS   {diff:+5.1f} dB against Pepper\'s own voice')
    new = suggested_gains(levels, gains)
    if new:
        print(f'\nFor the same level as Pepper\'s own voice (naoqi_volume {naoqi_volume:.0f}), '
              'set in text_to_speech_configuration.yaml:')
        for key, value in new.items():
            print(f'    {key}: {value}')
        loud = [k for k, v in new.items() if v > 6.0]
        if loud:
            print('  Above +6 dB the soft limiter works hard on loud syllables; if it sounds '
                  'squashed, lower naoqi_volume instead and measure again.')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
