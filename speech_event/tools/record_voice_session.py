#!/usr/bin/env python3
r"""record_voice_session.py [--out DIR] [options]

A recording session on the robot for speech_event's voice activity detector
(someone other than Pepper speaking): Pepper reads texts through
text_to_speech, a tester speaks when told to, and everything the detector
needs goes into one bag for tools/evaluate_voice_activity.py.

Running beforehand:
    naoqi_driver2                 /audio
    text_to_speech                engine kokoro_pepper (or elevenlabs_pepper),
                                  playback_method "stream": it publishes
                                  /text_to_speech/reference_audio
    face_detection (optional)     mutual gaze, for /speech_event/addressed
    speech_event (optional)       its live decisions are recorded too

Each trial, the script shows where the tester stands and what to say, and
waits for Enter. Pepper starts reading; 4 to 9 s after its voice starts the
script shows SPEAK NOW (and rings the terminal bell), and the tester says the
line once. The tester has to see this terminal.

Trials (shuffled):
    quiet         x3  Pepper reads; the tester stays silent       false stops
    loud_1m       x4  "Excuse me, Pepper!" loudly, 1 m, facing Pepper
    normal_1_5m   x4  "Sorry, can I ask a question?", normal voice, 1.5 m
    look_away     x2  "Excuse me, Pepper!", 1 m, looking to the side
                      (someone is speaking, but not addressed)
    backchannel   x2  a short "mm-hmm", 1 m (better not a stop)
    pepper_silent x2  Pepper silent; normal speech at 1 m

About 12 minutes and 300 MB (the four microphones are 23 MB a minute).

--camera also records Pepper's head camera (/pepper/front/image_raw, or the
topic given), so face_detection can be replayed on the bag later; raw 640x480
frames at 30 Hz add about 1.6 GB a minute.

Run it with the system Python, ROS sourced:

    source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
    python3 ~/ros2_ws/src/pepper4dec/speech_event/tools/record_voice_session.py

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: December 22, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import argparse
from datetime import datetime
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time

from dec_interfaces.action import TTS
from naoqi_bridge_msgs.msg import AudioBuffer
from rcl_interfaces.srv import GetParameters
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String

PROMPT_TOPIC = '/voice_session/prompt'
REFERENCE_TOPIC = '/text_to_speech/reference_audio'
TOPICS = ['/audio', REFERENCE_TOPIC, '/face_detection/data', '/speech_event/voice_activity',
          '/speech_event/addressed', '/text_to_speech/speaking', PROMPT_TOPIC]
CAMERA_TOPIC = '/pepper/front/image_raw'
ENGINES = ('kokoro_pepper', 'elevenlabs_pepper')

# kind: (Pepper reads, line to say, where the tester stands, how), and how many
KINDS = {
    'quiet': (True, None, '1 m in front of Pepper, looking at its face',
              'Stay silent for the whole trial.'),
    'loud_1m': (True, 'Excuse me, Pepper!', '1 m in front of Pepper, looking at its face',
                'Loudly, to get its attention.'),
    'normal_1_5m': (True, 'Sorry, can I ask a question?',
                    '1.5 m in front of Pepper, looking at its face', 'Normal speaking voice.'),
    'look_away': (True, 'Excuse me, Pepper!', '1 m in front of Pepper, looking to the side '
                  '(not at Pepper) the whole time', 'Loudly.'),
    'backchannel': (True, 'Mm-hmm.', '1 m in front of Pepper, looking at its face',
                    'Short and quiet, as when listening.'),
    'pepper_silent': (False, 'Hello Pepper, what is this exhibit?',
                      '1 m in front of Pepper, looking at its face', 'Normal speaking voice.'),
}
PLAN = [('quiet', 3), ('loud_1m', 4), ('normal_1_5m', 4), ('look_away', 2),
        ('backchannel', 2), ('pepper_silent', 2)]

# About 25 s each at Kokoro's pace: long enough to speak over
TEXTS = [
    'Welcome to our robotics laboratory. In this room, students build and test robots '
    'that work alongside people. The machine on your left is a mobile base that maps the '
    'building with a laser scanner. It knows where the walls are to within a few '
    'centimetres, and it plans its path around people as they walk. Later today, it will '
    'guide visitors from the entrance to the exhibition hall.',
    'This exhibit shows how a robot recognises faces. A camera on my head sends pictures '
    'to a computer, which finds the faces in each picture and estimates where each person '
    'is looking. When you look at me, I can tell that you are paying attention, and I can '
    'turn towards you. None of these pictures are stored; they are processed and then '
    'thrown away.',
    'Here you can see a robotic arm that sorts objects by colour and shape. It uses a depth '
    'camera to measure how far away each object is, and then it plans a smooth movement to '
    'pick it up without knocking over its neighbours. The students who built it spent '
    'three months teaching it to handle soft objects, such as fruit, without squeezing '
    'them too hard.',
    'Africa has more than two thousand languages, and speech technology works well for only '
    'a few of them. Researchers in this lab collect recordings of local languages, with the '
    "speakers' permission, and train models that can understand them. One day, a robot "
    'like me might greet you in your own language and answer your questions in it as well.',
    'Before we move on, let me tell you about the history of this building. It was opened '
    'ten years ago as a centre for engineering and information technology. Since then, '
    'hundreds of students from across the continent have studied here, and many of them '
    'now lead technology companies, universities, and research groups in their home '
    'countries.',
]


class Session(Node):
    """Publishes the prompts, sends Pepper's texts, notices its voice and the microphones."""

    def __init__(self):
        """Create the publisher, the action client and the subscriptions."""
        super().__init__('voice_session')
        self.prompt_pub = self.create_publisher(String, PROMPT_TOPIC, 10)
        self.tts = ActionClient(self, TTS, '/text_to_speech')
        self.params = self.create_client(GetParameters, '/text_to_speech/get_parameters')
        self.first_chunk = None
        self.audio_time = None
        self.create_subscription(AudioBuffer, REFERENCE_TOPIC, self.reference_callback, 50)
        self.create_subscription(AudioBuffer, '/audio', self.audio_callback, 10)

    def reference_callback(self, _msg):
        """Note when Pepper's voice starts (the first chunk sent)."""
        if self.first_chunk is None:
            self.first_chunk = time.monotonic()

    def audio_callback(self, _msg):
        """Note that the microphones are publishing."""
        self.audio_time = time.monotonic()

    def publish(self, **fields):
        """Publish one prompt event: JSON on /voice_session/prompt."""
        self.prompt_pub.publish(String(data=json.dumps(fields)))

    def tts_parameters(self, names, timeout=5.0):
        """The text_to_speech node's string parameters *names*, or None if it does not answer."""
        if not self.params.wait_for_service(timeout_sec=timeout):
            return None
        future = self.params.call_async(GetParameters.Request(names=names))
        if not wait(future.done, timeout):
            return None
        return {n: v.string_value for n, v in zip(names, future.result().values)}


def wait(condition, timeout, step=0.05):
    """Wait until condition() or *timeout* s; return condition()."""
    end = time.monotonic() + timeout
    while not condition() and time.monotonic() < end:
        time.sleep(step)
    return condition()


def check(node, args):
    """Refuse to start without the microphones or Pepper's streamed voice; warn on the rest."""
    if not wait(lambda: node.audio_time is not None, 5.0):
        sys.exit('No /audio for 5 s: is naoqi_driver2 running?')
    values = node.tts_parameters(['engine', 'playback_method', 'reference_audio_topic'])
    if values is None:
        sys.exit('text_to_speech does not answer: is it running?')
    if values['engine'] not in ENGINES or values['playback_method'] != 'stream':
        sys.exit(f"text_to_speech runs engine {values['engine']!r}, playback "
                 f"{values['playback_method']!r}: Pepper's voice is only cancelled with "
                 f"{' or '.join(ENGINES)} and playback_method stream. Restart it, e.g.\n"
                 '  ros2 launch text_to_speech text_to_speech.launch.py '
                 'tts_engine:=kokoro_pepper')
    if values['reference_audio_topic'] != REFERENCE_TOPIC:
        sys.exit(f"text_to_speech publishes its audio on {values['reference_audio_topic']!r}, "
                 f'not {REFERENCE_TOPIC}')
    if not node.tts.wait_for_server(timeout_sec=5.0):
        sys.exit('No /text_to_speech action server: text_to_speech is not active. Run\n'
                 '  ros2 lifecycle set /text_to_speech configure && '
                 'ros2 lifecycle set /text_to_speech activate')
    if node.count_publishers('/face_detection/data') == 0:
        print('Note: face_detection is not running, so nothing will count as addressed '
              '(mutual gaze). The rest is evaluated.')
    if node.count_publishers('/speech_event/voice_activity') == 0:
        print('Note: speech_event is not running; only the replay will be evaluated.')


def show(text, colour='1;97;42'):
    """Print *text* in a coloured bar, with the terminal bell."""
    print(f'\a\n    \033[{colour}m   {text}   \033[0m\n', flush=True)


def run_trial(node, number, total, kind, text, args, rng):
    """One trial: setup, Pepper's text, the prompt. Returns False to stop the session."""
    pepper, say, place, how = KINDS[kind]
    print(f'\n── Trial {number}/{total}: {kind} ' + '─' * 40)
    print(f'  Stand: {place}')
    print(f'  Say:   {say!r}, once, when SPEAK NOW shows. {how}' if say else f'  {how}')
    if input('  Enter when ready (q + Enter: stop the session) ').strip().lower() == 'q':
        return False
    node.publish(event='start', trial=number, kind=kind, say=say,
                 text=TEXTS.index(text) if pepper else None)
    if not pepper:
        time.sleep(2.0)
        show(f'SPEAK NOW:  {say}')
        node.publish(event='speak', trial=number)
        time.sleep(6.0)
        node.publish(event='end', trial=number)
        return True
    node.first_chunk = None
    goal = node.tts.send_goal_async(TTS.Goal(text=text, volume_scale=args.volume))
    if not wait(goal.done, 10.0) or not goal.result().accepted:
        print('  text_to_speech refused the text; skipping this trial')
        node.publish(event='end', trial=number, error='goal refused')
        return True
    result = goal.result().get_result_async()
    if not wait(lambda: node.first_chunk is not None, 20.0):
        print(f'  No {REFERENCE_TOPIC} 20 s after the goal: is text_to_speech streaming?')
    elif say:
        prompt_at = node.first_chunk + rng.uniform(4.0, 9.0)
        wait(lambda: time.monotonic() >= prompt_at, 30.0)
        if result.done():
            print('  (Pepper had already finished: the texts are too short)')
        show(f'SPEAK NOW:  {say}')
        node.publish(event='speak', trial=number)
    if not wait(result.done, 120.0):
        print('  text_to_speech did not finish within 2 minutes')
    time.sleep(2.0)                  # the echo's tail, and a pause before the next trial
    node.publish(event='end', trial=number)
    return True


def main():
    """Check the robot, start the bag, run the trials, stop the bag."""
    ap = argparse.ArgumentParser(description=__doc__.split('Author:')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.expanduser(
        datetime.now().strftime('~/ros2_ws/bags/voice_session_%Y%m%d_%H%M%S')),
        help='bag folder to create')
    ap.add_argument('--repeat', type=int, default=1, help='run the plan this many times')
    ap.add_argument('--only', nargs='+', choices=sorted(KINDS), help='only these kinds')
    ap.add_argument('--seed', type=int, default=None, help='shuffle seed (printed)')
    ap.add_argument('--volume', type=float, default=0.0,
                    help="TTS volume_scale: 0 = text_to_speech's configured volume")
    ap.add_argument('--camera', nargs='?', const=CAMERA_TOPIC, default=None, metavar='TOPIC',
                    help=f'also record this camera (default {CAMERA_TOPIC}), to replay '
                         'face_detection on the bag')
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f'{args.out} exists')
    seed = args.seed if args.seed is not None else random.randrange(10000)
    rng = random.Random(seed)
    plan = [k for k, n in PLAN if not args.only or k in args.only for _ in range(n)]
    plan *= args.repeat
    rng.shuffle(plan)

    rclpy.init()
    node = Session()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    check(node, args)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    log = open(args.out + '.log', 'w')
    topics = TOPICS + ([args.camera] if args.camera else [])
    bag = subprocess.Popen(['ros2', 'bag', 'record', '-o', args.out] + topics,
                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                           start_new_session=True)
    time.sleep(3.0)
    if bag.poll() is not None:
        sys.exit(f'ros2 bag record stopped; see {args.out}.log')
    print(f'Recording {args.out}; {len(plan)} trials, seed {seed}.')
    node.publish(event='session', seed=seed, plan=plan, texts=TEXTS)
    done = 0
    try:
        for i, kind in enumerate(plan, 1):
            if not run_trial(node, i, len(plan), kind, TEXTS[(i - 1) % len(TEXTS)], args, rng):
                break
            done = i
    except KeyboardInterrupt:
        print('\nStopped.')
    finally:
        time.sleep(1.0)
        os.killpg(bag.pid, signal.SIGINT)
        try:
            bag.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            os.killpg(bag.pid, signal.SIGKILL)
        log.close()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    print(f'\n{done} trials recorded in {args.out}. Evaluate with:\n'
          '  ~/ros2_ws/.venvs/sound/bin/python3 '
          '~/ros2_ws/src/pepper4dec/speech_event/tools/evaluate_voice_activity.py \\\n'
          f'      {args.out} --sweep')


if __name__ == '__main__':
    main()
