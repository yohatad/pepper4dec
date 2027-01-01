"""text_to_speech_gesture.py

Co-speech gestures: Pepper moves its arms while it talks, whatever engine
produces the voice. NAOqi only gestures with its own ALAnimatedSpeech, which
cannot animate audio synthesised elsewhere (Kokoro, ElevenLabs) and cannot be
interrupted by a deliberate gesture, so this module drives the gestures
itself, from Pepper's built-in animation library.

While a sentence plays, the first keyword in it ("please", "you", "this",
"don't know" ...; data/co_speech_gestures.yaml) picks a matching gesture, and
body-talk gestures fill the rest. A sentence's keyword gesture takes over
from the running gesture as the sentence starts: at once from body-talk,
and from an earlier keyword gesture once that has run `keyword_min_s`, so a
long one does not hide the next sentence's. When speech ends
the running gesture is cancelled and the arms go back to the home pose.

"Yes" and "no" are head gestures instead: a nod or head_shake goal for
gesture_execution, which makes it around where the head is looking, while the
arms go on with body-talk. No animation moves the head.

Priority: deliberate gestures win. While any goal of a watched action
(/gesture_execution, /animate_behavior by default) is active, the running
co-speech gesture is cancelled at once (the animation stops within about
0.1 s) and no new one starts; the arms are not sent home, as that action
owns them. If Pepper is still talking when it ends, co-speech gestures
resume. They also stop while the base moves, and can be switched off.

Generated gestures (gesture_mode "generated"): instead of picking animations,
the arms follow a motion made for the sentence's own audio by a pretrained
co-speech gesture model (the gesture_generator service, GenerateGesture),
from when its audio starts. The same rules hold: deliberate gestures and a
moving base stop it, and it can be switched off. A sentence whose motion
cannot be had in time (no service, the ElevenLabs and NAOqi voices, whose
audio is not known before it plays) gets the keyword gestures instead.

CoSpeechGesturer holds the decisions and has no ROS dependency (tested with
a fake player), as has GeneratedMotion. RosGestureIo connects them to
naoqi_driver: the
/naoqi_driver/run_animation action, /gesture_execution for head gestures, the
/joint_angles topic for the home pose, the watched actions' status topics,
and /cmd_vel.

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: November 29, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

from array import array
from collections import deque
import random
import re
import threading
import time
import uuid

import numpy as np
import yaml

# GoalStatus values of a goal that has not finished (action_msgs/GoalStatus).
ACTIVE_GOAL_STATUSES = (1, 2, 3)   # ACCEPTED, EXECUTING, CANCELING

# gesture_execution gesture types a keyword group may ask for.
HEAD_GESTURES = ('nod', 'head_shake')


def load_gesture_config(path):
    """Read co_speech_gestures.yaml into full animation names.

    Returns:
        dict: keyword_groups [(name, [compiled regex], [animation])],
        head_gestures {group name: 'nod' or 'head_shake'},
        body_talk [animation], home_pose {joint: angle}.
    """
    with open(path) as f:
        raw = yaml.safe_load(f)
    prefix = raw.get('prefix', '')
    groups = []
    head_gestures = {}
    for g in raw.get('keyword_groups', []):
        patterns = [re.compile(r"(?<![\w'])" + re.escape(w.lower()) + r"(?![\w'])")
                    for w in g['words']]
        name = str(g['name'])
        animations = [prefix + a for a in g.get('animations', [])]
        head = g.get('head_gesture')
        if head is not None:
            if head not in HEAD_GESTURES:
                raise ValueError('%s: group %s: head_gesture %r is not one of %s'
                                 % (path, name, head, ', '.join(HEAD_GESTURES)))
            head_gestures[name] = head
        elif not animations:
            raise ValueError('%s: group %s has no animations or head_gesture' % (path, name))
        groups.append((name, patterns, animations))
    body_talk = [prefix + a for a in raw.get('body_talk', [])]
    if not body_talk:
        raise ValueError('%s: body_talk is empty' % path)
    home = {str(k): float(v) for k, v in raw.get('home_pose', {}).items()}
    return {'keyword_groups': groups, 'head_gestures': head_gestures,
            'body_talk': body_talk, 'home_pose': home}


def keyword_group(sentence, groups):
    """Return (group name, animations) of the first group with a word in sentence, or None."""
    text = sentence.lower().replace('’', "'")
    for name, patterns, animations in groups:
        if any(p.search(text) for p in patterns):
            return name, animations
    return None


class CoSpeechGesturer:
    """Decides when Pepper gestures while talking; step() is called about 20 times a second.

    Args:
        player: object with start(name), busy() -> bool and cancel(); one
            animation at a time.
        send_home: callable moving the arms to the home pose.
        config: from load_gesture_config.
        gap_s: (min, max) pause between gestures, seconds.
        end_grace_s: after speech ends, how long the running gesture may go
            on before it is cancelled and the arms go home; a sentence
            starting meanwhile (an LLM streaming its reply) continues.
        keyword_min_s: a keyword gesture runs at least this long before the
            next sentence's keyword gesture may take over from it.
        head_gesture: callable making a 'nod' or 'head_shake'.
        rng: random.Random, for tests.
        clock: monotonic seconds, for tests.
    """

    def __init__(self, player, send_home, config, gap_s=(0.2, 0.8), end_grace_s=0.6,
                 keyword_min_s=1.0, head_gesture=None, rng=None, clock=time.monotonic,
                 logger=None):
        """Start idle: not speaking, enabled, nothing to yield to."""
        self.player = player
        self.send_home = send_home
        self.groups = config['keyword_groups']
        self.head_gestures = config['head_gestures']
        self.head_gesture = head_gesture
        self.body_talk = config['body_talk']
        self.gap_s = gap_s
        self.end_grace_s = end_grace_s
        self.keyword_min_s = keyword_min_s
        self.ended_at = None
        self.rng = rng or random.Random()
        self.clock = clock
        self.logger = logger
        self.lock = threading.Lock()

        self.enabled = True
        self.speaking = False
        self.yielding = False        # a deliberate gesture holds the arms
        self.base_moving = False
        self.pending_keyword = None  # animations for the current sentence's keyword
        self.arms_out = False        # we moved the arms since they were last at home
        self.next_start = 0.0
        self.last = None
        self.was_busy = False
        self.current_is_keyword = False  # the running gesture is a keyword gesture
        self.current_started = 0.0
        self.taking_over = False      # cancelled the running gesture for a keyword one

    # ── inputs ──────────────────────────────────────────────────────────────

    def sentence_started(self, sentence):
        """Audio of a sentence starts playing now."""
        with self.lock:
            self.speaking = True
            group = keyword_group(sentence, self.groups)
            # A head gesture leaves the arms to body-talk.
            self.pending_keyword = (group[1] or None) if group else None
            head = self.head_gestures.get(group[0]) if group else None
            if group:
                self._log('keyword "%s" in "%s"' % (group[0], sentence[:60]))
            self.next_start = min(self.next_start, self.clock())
            allowed = self.enabled and not self.yielding and not self.base_moving
        if head and allowed and self.head_gesture is not None:
            self._log('head gesture %s' % head)
            self.head_gesture(head)

    def speech_ended(self):
        """Pepper stopped talking (no more queued sentences)."""
        with self.lock:
            self.speaking = False
            self.pending_keyword = None
            self.ended_at = self.clock()

    def set_enabled(self, enabled):
        """Switch co-speech gestures on or off (the arms go home when off)."""
        with self.lock:
            self.enabled = bool(enabled)

    def set_yielding(self, yielding):
        """True while a deliberate gesture (another action) owns the arms."""
        with self.lock:
            self.yielding = bool(yielding)

    def set_base_moving(self, moving):
        """True while the base is driven."""
        with self.lock:
            self.base_moving = bool(moving)

    # ── decisions ───────────────────────────────────────────────────────────

    def step(self):
        """Advance one tick: stop, start, or send the arms home as needed."""
        with self.lock:
            now = self.clock()
            busy = self.player.busy()
            if self.was_busy and not busy:
                # A gesture just ended: pause before the next, unless it was
                # cancelled to make way for a keyword gesture.
                self.next_start = now if self.taking_over else now + self.rng.uniform(*self.gap_s)
                self.taking_over = False
            self.was_busy = busy
            allowed = self.enabled and not self.yielding and not self.base_moving
            may_gesture = allowed and self.speaking
            in_grace = (not self.speaking and self.ended_at is not None
                        and now - self.ended_at < self.end_grace_s)

            if busy and not may_gesture and not (allowed and in_grace):
                self.player.cancel()
                if self.yielding and self.arms_out:
                    # The deliberate gesture takes the arms where they are.
                    self.arms_out = False
                    self._log('yielding to a deliberate gesture')
                return

            if busy:
                if (may_gesture and self.pending_keyword and not self.taking_over and
                        (not self.current_is_keyword or
                         now - self.current_started >= self.keyword_min_s)):
                    # The new sentence's keyword gesture takes over.
                    self.player.cancel()
                    self.taking_over = True
                    self._log('making way for the keyword gesture')
                return

            if may_gesture and now >= self.next_start:
                is_keyword = bool(self.pending_keyword)
                name = self._choose()
                self.player.start(name)
                self.was_busy = True
                self.arms_out = True
                self.last = name
                self.current_is_keyword = is_keyword
                self.current_started = now
                self._log('gesture %s' % name)
                return

            still_talking = (self.speaking or in_grace) and self.enabled and not self.base_moving
            if self.arms_out and not self.yielding and not still_talking:
                self.send_home()
                self.arms_out = False
                self._log('arms home')

    def _choose(self):
        if self.pending_keyword:
            options = self.pending_keyword
            self.pending_keyword = None
        else:
            options = [a for a in self.body_talk if a != self.last] or self.body_talk
        return self.rng.choice(options)

    def _log(self, msg):
        if self.logger is not None:
            self.logger(msg)


class GeneratedMotion:
    """A generated arm motion for one sentence, played from start (monotonic seconds).

    angles are frame-major, as GenerateGesture returns them: frame 0's
    joints in names' order, then frame 1's, fps frames a second.
    """

    def __init__(self, names, fps, angles, start):
        self.names = list(names)
        self.fps = float(fps)
        n = len(self.names)
        self.frames = [list(angles[i:i + n]) for i in range(0, len(angles) - n + 1, n)] \
            if n else []
        self.start = start

    @property
    def duration(self):
        """Seconds the motion lasts."""
        return len(self.frames) / self.fps if self.fps > 0 else 0.0

    def pose(self, now):
        """The joint angles for time now; None before the start and after the end."""
        t = now - self.start
        if t < 0 or self.fps <= 0:
            return None
        i = int(t * self.fps)
        return self.frames[i] if i < len(self.frames) else None

    def finished(self, now):
        """True once the motion has played to its end."""
        return now - self.start >= self.duration


class RosGestureIo:
    """Connects a CoSpeechGesturer to naoqi_driver and the watched actions.

    Implements the player interface (start/busy/cancel) on the
    /naoqi_driver/run_animation action, head gestures on gesture_execution's
    action, sends the home pose on /joint_angles, and runs the gesturer's
    step() on a timer.
    """

    def __init__(self, node, config, run_animation_action, joint_angles_topic, cmd_vel_topic,
                 yield_to_actions, home_speed, callback_group, logger,
                 head_gesture_action='/gesture_execution',
                 head_gestures=None, mode=lambda: 'keywords', generator_service='',
                 generated_speed=0.6, generator_timeout_s=1.5):
        """Create the action clients, publisher, subscriptions and the 20 Hz timer.

        mode: returns "keywords" or "generated" (read for each sentence).
        generator_service: the GenerateGesture service ("" = none).
        generated_speed: fraction of the joints' top speed the arms follow a
        generated motion with. generator_timeout_s: how long a sentence waits
        for its motion before it gets keyword gestures instead.
        """
        from action_msgs.msg import GoalStatusArray
        from dec_interfaces.action import Gesture
        from geometry_msgs.msg import Twist
        from naoqi_bridge_msgs.action import RunBehavior
        from naoqi_bridge_msgs.msg import JointAnglesWithSpeed
        from rclpy.action import ActionClient
        from unique_identifier_msgs.msg import UUID

        self.node = node
        self.logger = logger
        self.action_name = run_animation_action
        self.RunBehavior = RunBehavior
        self.JointAnglesWithSpeed = JointAnglesWithSpeed
        self.home_pose = config['home_pose']
        self.home_speed = float(home_speed)
        self.client = ActionClient(node, RunBehavior, run_animation_action,
                                   callback_group=callback_group)
        self.Gesture = Gesture
        self.UUID = UUID
        self.head_client = ActionClient(node, Gesture, head_gesture_action,
                                        callback_group=callback_group)
        # kind -> (angle in degrees, duration in ms)
        self.head_gestures = head_gestures or {'nod': (23, 2600), 'head_shake': (20, 2200)}
        # Our head gestures' goal ids: not deliberate gestures to yield to.
        self.own_goals = deque(maxlen=16)
        self.joint_pub = node.create_publisher(JointAnglesWithSpeed, joint_angles_topic, 10)
        self.lock = threading.Lock()
        self.goal_handle = None
        self.pending = False          # goal sent, not yet accepted/rejected/finished
        self.cancel_requested = False
        self.warned_unavailable = False

        self.active_goals = {}        # action name -> number of active goals
        self.status_subs = []
        for action in yield_to_actions:
            self.status_subs.append(node.create_subscription(
                GoalStatusArray, action.rstrip('/') + '/_action/status',
                lambda msg, a=action: self._on_status(a, msg), 10,
                callback_group=callback_group))
        self.last_motion = 0.0
        self.cmd_vel_sub = node.create_subscription(
            Twist, cmd_vel_topic, self._on_cmd_vel, 10, callback_group=callback_group)

        self.mode = mode
        self.generated_speed = float(generated_speed)
        self.generator_timeout_s = float(generator_timeout_s)
        self.generator = None
        if generator_service:
            from dec_interfaces.srv import GenerateGesture
            self.GenerateGesture = GenerateGesture
            self.generator = node.create_client(GenerateGesture, generator_service,
                                                callback_group=callback_group)
        self.generator_service = generator_service
        self.warned_generator = False
        self.next_motion = None       # (names, fps, angles) for the sentence about to play
        self.motion = None            # the GeneratedMotion playing

        self.gesturer = CoSpeechGesturer(
            self, self.send_home, config, head_gesture=self.head_gesture, logger=logger)
        self.timer = node.create_timer(0.05, self._tick, callback_group=callback_group)

    def destroy(self):
        """Stop the gesture and release the ROS interfaces."""
        self.cancel()
        self.motion = None
        if self.generator is not None:
            self.node.destroy_client(self.generator)
        self.node.destroy_timer(self.timer)
        for sub in self.status_subs + [self.cmd_vel_sub]:
            self.node.destroy_subscription(sub)
        self.node.destroy_publisher(self.joint_pub)
        self.client.destroy()
        self.head_client.destroy()

    # ── player interface ────────────────────────────────────────────────────

    def start(self, name):
        """Send a run_animation goal (does not wait)."""
        if not self.client.server_is_ready():
            if not self.warned_unavailable:
                self.node.get_logger().warning(
                    'co-speech gestures: %s is not available; is naoqi_driver running a '
                    'version with run_animation?' % self.action_name)
                self.warned_unavailable = True
            return
        self.warned_unavailable = False
        goal = self.RunBehavior.Goal()
        goal.behavior = name
        with self.lock:
            self.pending = True
            self.cancel_requested = False
        self.client.send_goal_async(goal).add_done_callback(self._on_goal_response)

    def busy(self):
        """True from sending a goal until its result arrives."""
        with self.lock:
            return self.pending

    def cancel(self):
        """Cancel the running gesture, once."""
        with self.lock:
            if not self.pending or self.cancel_requested:
                return
            self.cancel_requested = True
            handle = self.goal_handle
        if handle is not None:
            handle.cancel_goal_async()

    def _on_goal_response(self, future):
        try:
            handle = future.result()
        except Exception as exc:   # transport failure
            self.node.get_logger().warning('co-speech gestures: goal failed: %s' % exc)
            handle = None
        if handle is None or not handle.accepted:
            with self.lock:
                self.pending = False
            return
        with self.lock:
            self.goal_handle = handle
            cancel = self.cancel_requested
        if cancel:
            handle.cancel_goal_async()
        handle.get_result_async().add_done_callback(self._on_result)

    def _on_result(self, _future):
        with self.lock:
            self.pending = False
            self.goal_handle = None

    def head_gesture(self, kind):
        """Ask gesture_execution for a 'nod' or 'head_shake' (does not wait)."""
        if not self.head_client.server_is_ready():
            self.logger('head gesture %s skipped: gesture_execution is not running' % kind)
            return
        goal = self.Gesture.Goal()
        goal.gesture_type = kind
        angle, duration = self.head_gestures[kind]
        goal.bow_nod_angle, goal.gesture_duration = int(angle), int(duration)
        goal_id = uuid.uuid4().bytes
        with self.lock:
            self.own_goals.append(goal_id)   # before sending: its status may come first
        self.head_client.send_goal_async(goal, goal_uuid=self.UUID(uuid=list(goal_id)))

    # ── other inputs ────────────────────────────────────────────────────────

    def send_home(self):
        """Move the arms and hands to the home pose."""
        msg = self.JointAnglesWithSpeed()
        msg.joint_names = list(self.home_pose.keys())
        msg.joint_angles = [float(v) for v in self.home_pose.values()]
        msg.speed = self.home_speed
        msg.relative = 0
        self.joint_pub.publish(msg)

    def _on_status(self, action, msg):
        with self.lock:
            active = sum(1 for s in msg.status_list if s.status in ACTIVE_GOAL_STATUSES
                         and bytes(s.goal_info.goal_id.uuid) not in self.own_goals)
            self.active_goals[action] = active
            yielding = any(self.active_goals.values())
        self.gesturer.set_yielding(yielding)

    def _on_cmd_vel(self, msg):
        if abs(msg.linear.x) + abs(msg.linear.y) + abs(msg.angular.z) > 1e-3:
            self.last_motion = time.monotonic()

    # ── generated gestures ──────────────────────────────────────────────────

    def prepare(self, audio, rate):
        """
        Ask for the motion of a sentence whose audio is about to play; True if had.

        Called from the playback thread (it waits for the answer, at most
        generator_timeout_s). Does nothing in the "keywords" mode.
        """
        self.next_motion = None
        if self.mode() != 'generated' or self.generator is None:
            return False
        if not self.generator.service_is_ready():
            if not self.warned_generator:
                self.node.get_logger().warning(
                    'generated gestures: %s is not running; keyword gestures instead'
                    % self.generator_service)
                self.warned_generator = True
            return False
        self.warned_generator = False
        request = self.GenerateGesture.Request()
        request.audio = array('f', np.asarray(audio, dtype=np.float32).tobytes())
        request.sample_rate = int(rate)
        done = threading.Event()
        future = self.generator.call_async(request)
        future.add_done_callback(lambda _f: done.set())
        asked = time.monotonic()
        if not done.wait(self.generator_timeout_s):
            self.logger('generated gesture: no answer in %.1f s, keyword gestures instead'
                        % self.generator_timeout_s)
            return False
        result = future.result()
        if result is None or not result.success:
            self.logger('generated gesture failed (%s), keyword gestures instead'
                        % (result.message if result is not None else 'no answer'))
            return False
        self.next_motion = (list(result.joint_names), result.fps, list(result.angles))
        self.logger('generated gesture: %.1f s of motion in %.2f s'
                    % (len(result.angles) / max(len(result.joint_names), 1) / result.fps,
                       time.monotonic() - asked))
        return True

    def sentence_started(self, sentence, lead_s=0.0):
        """A sentence's audio starts now, heard lead_s later: its generated motion, or keywords."""
        prepared, self.next_motion = self.next_motion, None
        if prepared is None:
            with self.lock:
                self.motion = None
            self.gesturer.sentence_started(sentence)
            return
        self.cancel()              # a keyword gesture of an earlier sentence
        with self.lock:
            self.motion = GeneratedMotion(*prepared, start=time.monotonic() + lead_s)

    def _tick_generated(self):
        """Play the generated motion; False when there is none (the gesturer's turn)."""
        with self.lock:
            motion = self.motion
        if motion is None:
            return False
        g = self.gesturer
        now = time.monotonic()
        if not g.enabled or g.yielding or g.base_moving:
            with self.lock:
                self.motion = None
            if not g.yielding:
                self.send_home()   # a deliberate gesture takes the arms where they are
            self.logger('generated gesture stopped')
            return True
        if motion.finished(now):
            with self.lock:
                self.motion = None   # it ends at the home pose
            return True
        pose = motion.pose(now)
        if pose is not None:
            msg = self.JointAnglesWithSpeed()
            msg.joint_names = motion.names
            msg.joint_angles = [float(v) for v in pose]
            msg.speed = self.generated_speed
            msg.relative = 0
            self.joint_pub.publish(msg)
        return True

    def _tick(self):
        self.gesturer.set_base_moving(time.monotonic() - self.last_motion < 1.0)
        if not self._tick_generated():
            self.gesturer.step()
