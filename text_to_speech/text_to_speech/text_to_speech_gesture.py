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

Hybrid gestures (gesture_mode "hybrid"): the generated motion gives the
rhythm, and the sentence's keyword gesture (the same groups, plus "bow")
plays at the time its word is heard, not at the sentence's start: the
stream pauses while the library animation or gesture_execution's bow runs
(those take the joints from where they are), and then goes on at the
current time, slowly at first so the arms blend back into it. The word's
time comes from Kokoro's word timestamps, or else from its character
position in the sentence. A bow we ask for is our own goal: not a deliberate
gesture to stop for, but a pause in the stream (with the arms home) until it
ends, so the two never command the hips at once.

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
from collections import deque, namedtuple
import random
import re
import threading
import time
from typing import Dict, List, Optional, Tuple
import uuid

import numpy as np
import yaml

# GoalStatus values of a goal that has not finished (action_msgs/GoalStatus).
ACTIVE_GOAL_STATUSES = (1, 2, 3)   # ACCEPTED, EXECUTING, CANCELING

# gesture_execution gesture types a keyword group may ask for (head_gesture;
# the bow moves the hips, not the head, but is asked for the same way).
HEAD_GESTURES = ('nod', 'head_shake', 'bow')

# A nod or shake starts moving about this long after its goal: gesture_execution
# first waits for the head to settle (150 ms at least).
HEAD_GESTURE_LEAD_S = 0.2

# After a bow's expected end, how long it still counts as running if its
# result never arrives (gesture_execution stopped meanwhile).
BOW_MARGIN_S = 2.0


def load_gesture_config(path):
    """Read co_speech_gestures.yaml into full animation names.

    Returns:
        dict: keyword_groups [(name, [compiled regex], [animation])],
        head_gestures {group name: 'nod' or 'head_shake'},
        body_talk [animation], home_pose {joint: angle}, prefix (of the animations).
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
            'body_talk': body_talk, 'home_pose': home, 'prefix': prefix}


def plan_key(sentence: str) -> str:
    """Return how a sentence is looked up in the plans: spacing, case and apostrophes ignored."""
    return ' '.join(sentence.replace('\u2019', "'").lower().split())


def load_gesture_plans(plans_path: str, inventory_path: str,
                       prefix: str = '') -> Dict[str, Optional[Tuple[str, str, List[str], str]]]:
    """
    Read plan_co_speech_gestures' plans with the inventory they refer to.

    Returns {plan_key(sentence): None, or (intent, trigger, animations, kind)}:
    None is a sentence planned to have no meaningful gesture. kind is
    'animation' or the inventory's head_gesture (nod, head_shake, bow);
    animations get prefix. A plan whose intent is not in the inventory is left
    out, so that sentence falls back to the keyword groups.
    """
    with open(inventory_path) as f:
        intents = yaml.safe_load(f)['intents']
    with open(plans_path) as f:
        raw = (yaml.safe_load(f) or {}).get('plans') or {}
    plans = {}
    for sentence, plan in raw.items():
        intent = (plan or {}).get('intent')
        if intent is None:
            plans[plan_key(sentence)] = None
        elif intent in intents and plan.get('trigger'):
            entry = intents[intent]
            kind = entry.get('head_gesture') or 'animation'
            plans[plan_key(sentence)] = (intent, str(plan['trigger']),
                                         [prefix + a for a in entry.get('animations', [])],
                                         kind)
    return plans


def keyword_match(sentence, groups):
    """
    Find the sentence's keyword: (group name, animations, word, character index), or None.

    Groups are tried in their order; within one, its words in their order, so
    the first listed word the sentence has wins (e.g. "me" before "i"), at
    its first occurrence. The index is into sentence itself.
    """
    text = sentence.lower().replace('’', "'")    # same length: indices hold
    for name, patterns, animations in groups:
        for p in patterns:
            m = p.search(text)
            if m:
                return name, animations, sentence[m.start():m.end()], m.start()
    return None


def keyword_group(sentence, groups):
    """Return (group name, animations) of the first group with a word in sentence, or None."""
    match = keyword_match(sentence, groups)
    return match[:2] if match else None


def voiced_span(audio, rate, threshold=0.05):
    """
    (start, end) seconds of the part of audio above silence.

    Kokoro leaves silence before and after a sentence; words spread over the
    voiced part only. threshold is a fraction of the audio's peak.
    """
    a = np.abs(np.asarray(audio, dtype=np.float32))
    if rate <= 0 or a.size == 0:
        return 0.0, 0.0
    loud = np.nonzero(a > threshold * a.max())[0] if a.max() > 0 else []
    if len(loud) == 0:
        return 0.0, a.size / rate
    return loud[0] / rate, (loud[-1] + 1) / rate


def word_time(sentence, index, duration_s, words=None, voiced=None):
    """
    Seconds into the sentence's audio at which the word at character index is heard.

    words: the voice's word timestamps [(text, start_s, end_s)] in order, as
    Kokoro gives them; the one at index is found by locating each word in
    the sentence. Without them, or when that fails: the index's share of the
    sentence's characters, spread over voiced = (start_s, end_s), the voiced
    part of the audio (default: all of duration_s).
    """
    if words:
        cursor, best = 0, None
        text = sentence.lower()
        for w, start, _end in words:
            w = str(w).lower().strip()
            at = text.find(w, cursor) if w else -1
            if at < 0:
                continue          # not in the text as written (normalised): skip it
            if at > index:
                break
            best, cursor = start, at + len(w)
        if best is not None:
            return float(best)
    start, end = voiced if voiced is not None else (0.0, duration_s)
    share = index / max(len(sentence), 1)
    return start + share * max(end - start, 0.0)


# A keyword gesture placed in a generated motion (hybrid mode): offset_s after
# the motion's start (when its audio is heard) it starts; kind is "animation"
# (options: library animations) or a gesture_execution gesture ("nod",
# "head_shake", "bow").
Cue = namedtuple('Cue', 'offset_s group word kind options')


def plan_cue(sentence, groups, head_gestures, duration_s, leads, words=None, voiced=None,
             plans=None):
    """
    The sentence's meaningful gesture, placed to lead its word; None without one.

    plans (load_gesture_plans): a sentence planned offline gets its planned
    gesture at its trigger, or none when it was planned to have none; only
    sentences not in the plans use the keyword groups.

    head_gestures: {group name: gesture_execution type}. leads: {kind: seconds
    the gesture starts before its word}, e.g. a library animation makes its
    point (the hand at the chest for "me") 1.1-1.7 s after it starts, and
    gesture_execution's bow holds still for its first third.
    """
    key = plan_key(sentence)
    if plans is not None and key in plans:
        if plans[key] is None:
            return None
        name, word, animations, kind = plans[key]
        index = sentence.replace('\u2019', "'").lower().find(word.replace('\u2019', "'").lower())
        if index < 0:
            return None
    else:
        match = keyword_match(sentence, groups)
        if match is None:
            return None
        name, animations, word, index = match
        kind = head_gestures.get(name, 'animation')
    if kind == 'animation' and not animations:
        return None
    t = word_time(sentence, index, duration_s, words, voiced)
    return Cue(max(0.0, t - leads.get(kind, 0.0)), name, word, kind, list(animations))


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


class MotionStreamer:
    """
    Plays generated motions, pausing one for its keyword gesture (modes generated, hybrid).

    step() is called about 20 times a second. A sentence's motion plays from
    its start; its cue (plan_cue), if any, fires once when due: a library
    animation or gesture_execution's bow holds the stream (nothing is
    streamed, so the two never command a joint at once) until it ends, and
    the stream then goes on at the current time, for resume_s at only
    resume_speed: the gesture ends up to ~1.2 rad from the motion's pose,
    and at the full speed the arms would jump there (~4 rad/s); at ~1.1 rad/s
    they are back with it in 1.5 s.
    A nod or head shake only moves the head: the stream goes on.

    Args:
        io: publish(names, pose, speed); start(name), busy(), cancel() (the
            animation player); bow(), bowing(); head_gesture(kind);
            send_home(); hips_upright(names).
        speed: fraction of the joints' top speed the motion is streamed at.
        late_s: a cue that cannot fire within this of its time is dropped.
        rng: random.Random choosing among a cue's animations.
    """

    HIPS = ('HipPitch', 'HipRoll')

    def __init__(self, io, speed, resume_s=1.5, resume_speed=0.15, late_s=1.0, rng=None,
                 logger=None):
        """Start with nothing to play."""
        self.io = io
        self.speed = float(speed)
        self.resume_s = float(resume_s)
        self.resume_speed = float(resume_speed)
        self.late_s = float(late_s)
        self.rng = rng or random.Random()
        self.logger = logger
        self.lock = threading.Lock()
        self.motion = None        # the GeneratedMotion playing
        self.cue = None           # its Cue, until it fires
        self.holding = None       # 'animation' or 'bow' while that owns the joints
        self.resumed_at = None    # when the stream last came back from a hold

    def play(self, motion, cue=None):
        """Play motion from its start (replacing the last one), with its keyword gesture."""
        with self.lock:
            self.motion, self.cue = motion, cue

    def clear(self):
        """Forget the motion and its cue (a running keyword gesture goes on)."""
        with self.lock:
            self.motion, self.cue = None, None

    def holding_animation(self):
        """True while a keyword animation of ours holds the stream."""
        with self.lock:
            return self.holding == 'animation'

    def step(self, now, allowed, yielding):
        """
        Advance one tick; False when there is nothing to play (the keyword gesturer's turn).

        allowed: gestures are on, no deliberate gesture of another node runs
        (yielding) and the base stands still.
        """
        with self.lock:
            motion, cue, holding = self.motion, self.cue, self.holding
        if motion is None and holding is None:
            return False
        io = self.io
        names = motion.names if motion is not None else list(self.HIPS)
        if not allowed:
            with self.lock:
                self.motion = self.cue = self.holding = None
            if holding == 'animation':
                io.cancel()
            if not yielding:     # a deliberate gesture takes the body where it is
                io.send_home()
                io.hips_upright(names)
            self._log('generated gesture stopped')
            return True

        due = cue is not None and motion is not None and now >= motion.start + cue.offset_s
        if holding is not None:
            if io.busy() if holding == 'animation' else io.bowing():
                if due and holding == 'animation':
                    io.cancel()      # an earlier sentence's gesture makes way for this one
                if due and now - (motion.start + cue.offset_s) > self.late_s:
                    with self.lock:
                        self.cue = None
                return True
            with self.lock:
                self.holding = None
                self.resumed_at = now
            if motion is None or motion.finished(now):
                # Nothing to blend back into: the arms go home from the gesture's end pose.
                with self.lock:
                    self.motion = self.cue = None
                io.send_home()
                io.hips_upright(names)
                return True
            if holding == 'animation':
                # The animation also moved joints the stream does not command (hands,
                # wrists, knee): home for them; the stream's own joints follow it below.
                io.send_home()
                io.hips_upright(['KneePitch'])

        if due:
            with self.lock:
                self.cue = None
            if now - (motion.start + cue.offset_s) <= self.late_s and self._fire(cue):
                return True

        if motion.finished(now):
            with self.lock:
                self.motion = self.cue = None   # it ends at the home pose
            return True
        pose = motion.pose(now)
        if pose is not None:
            speed = self.speed
            if self.resumed_at is not None and now - self.resumed_at < self.resume_s:
                speed = self.resume_speed        # catching up with the motion, gently
            io.publish(motion.names, pose, speed)
        return True

    def _fire(self, cue):
        """Start the cue's gesture; True if it now holds the stream."""
        if cue.kind == 'animation':
            name = self.rng.choice(cue.options)
            self._log('hybrid: "%s" -> %s' % (cue.word, name))
            self.io.start(name)
            hold = 'animation'
        elif cue.kind == 'bow':
            self._log('hybrid: "%s" -> bow' % cue.word)
            self.io.bow()
            hold = 'bow'
        else:
            self._log('hybrid: "%s" -> %s' % (cue.word, cue.kind))
            self.io.head_gesture(cue.kind)
            return False
        with self.lock:
            self.holding = hold
        return True

    def _log(self, msg):
        if self.logger is not None:
            self.logger(msg)


class RosGestureIo:
    """Connects a CoSpeechGesturer to naoqi_driver and the watched actions.

    Implements the player interface (start/busy/cancel) on the
    /naoqi_driver/run_animation action, head gestures and the bow on
    gesture_execution's action, sends the home pose and generated motions on
    /joint_angles, and runs the streamer's or else the gesturer's step() on a
    timer.
    """

    def __init__(self, node, config, run_animation_action, joint_angles_topic, cmd_vel_topic,
                 yield_to_actions, home_speed, callback_group, logger,
                 head_gesture_action='/gesture_execution',
                 head_gestures=None, mode=lambda: 'keywords', generator_service='',
                 generated_speed=0.6, generator_timeout_s=1.5, keyword_lead_s=1.2,
                 resume_s=1.5):
        """Create the action clients, publisher, subscriptions and the 20 Hz timer.

        mode: returns "keywords", "generated" or "hybrid" (read for each sentence).
        head_gestures: {kind: (angle in degrees, duration in ms)} for 'nod',
        'head_shake' and 'bow'.
        generator_service: the GenerateGesture service ("" = none).
        generated_speed: fraction of the joints' top speed the arms follow a
        generated motion with. generator_timeout_s: how long a sentence waits
        for its motion before it gets keyword gestures instead.
        keyword_lead_s: (hybrid) how long before its word a library animation
        starts. resume_s: (hybrid) how long after a keyword gesture the stream
        goes at home_speed, so the arms catch up with it gently.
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
        self.head_gestures = {'nod': (23, 2600), 'head_shake': (20, 2200), 'bow': (10, 2000)}
        self.head_gestures.update(head_gestures or {})
        # Our head gestures' and bows' goal ids: not deliberate gestures to yield to.
        self.own_goals = deque(maxlen=16)
        self.bow_until = 0.0          # our bow runs until then (monotonic), or its result
        self.foreign_active = False   # another node's deliberate gesture runs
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
        self.next_timing = None       # (duration_s, words, voiced span) of its audio
        self.config = config
        # A library animation starts keyword_lead_s before its word; gesture_execution's bow
        # holds still for its first third, a nod or shake waits for the head to settle.
        self.leads = {'animation': float(keyword_lead_s),
                      'bow': self.head_gestures['bow'][1] / 3000.0,
                      'nod': HEAD_GESTURE_LEAD_S, 'head_shake': HEAD_GESTURE_LEAD_S}

        self.gesturer = CoSpeechGesturer(
            self, self.send_home, config, head_gesture=self.head_gesture, logger=logger)
        self.streamer = MotionStreamer(self, generated_speed, resume_s=resume_s,
                                       resume_speed=self.home_speed, logger=logger)
        self.timer = node.create_timer(0.05, self._tick, callback_group=callback_group)

    def destroy(self):
        """Stop the gesture and release the ROS interfaces."""
        self.cancel()
        self.streamer.clear()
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
        """Ask gesture_execution for a 'nod', 'head_shake' or 'bow' (does not wait)."""
        if not self.head_client.server_is_ready():
            self.logger('head gesture %s skipped: gesture_execution is not running' % kind)
            return
        if kind == 'bow':
            # The bow moves the hips: a library animation or generated motion would fight
            # it. Stop the one running and bring the arms to the sides; bowing() then
            # holds both off (the keyword gesturer yields, the streamer pauses).
            self.cancel()
            self.send_home()
        goal = self.Gesture.Goal()
        goal.gesture_type = kind
        angle, duration = self.head_gestures[kind]
        goal.bow_nod_angle, goal.gesture_duration = int(angle), int(duration)
        goal_id = uuid.uuid4().bytes
        with self.lock:
            self.own_goals.append(goal_id)   # before sending: its status may come first
            if kind == 'bow':
                self.bow_until = time.monotonic() + duration / 1000.0 + BOW_MARGIN_S
        future = self.head_client.send_goal_async(goal, goal_uuid=self.UUID(uuid=list(goal_id)))
        if kind == 'bow':
            future.add_done_callback(self._on_bow_response)

    def bow(self):
        """Ask gesture_execution to bow, without waiting for it."""
        self.head_gesture('bow')

    def bowing(self):
        """True while our bow runs."""
        with self.lock:
            return time.monotonic() < self.bow_until

    def _on_bow_response(self, future):
        try:
            handle = future.result()
        except Exception:     # transport failure
            handle = None
        if handle is None or not handle.accepted:
            self._bow_ended(None)
            return
        handle.get_result_async().add_done_callback(self._bow_ended)

    def _bow_ended(self, _future):
        with self.lock:
            self.bow_until = 0.0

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
            self.foreign_active = any(self.active_goals.values())
        # Our own bow also keeps the keyword gestures off the joints while it runs.
        self.gesturer.set_yielding(self.foreign_active or self.bowing())

    def _on_cmd_vel(self, msg):
        if abs(msg.linear.x) + abs(msg.linear.y) + abs(msg.angular.z) > 1e-3:
            self.last_motion = time.monotonic()

    # ── generated gestures ──────────────────────────────────────────────────

    def prepare(self, audio, rate, words=None):
        """
        Ask for the motion of a sentence whose audio is about to play; True if had.

        Called from the playback thread (it waits for the answer, at most
        generator_timeout_s). Does nothing in the "keywords" mode. words:
        the voice's word timestamps [(text, start_s, end_s)], if it gives
        them (Kokoro), to place the hybrid mode's keyword gesture.
        """
        self.next_motion = None
        self.next_timing = None
        if self.mode() not in ('generated', 'hybrid') or self.generator is None:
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
        self.next_timing = (len(audio) / float(rate), list(words or []),
                            voiced_span(audio, rate))
        self.logger('generated gesture: %.1f s of motion in %.2f s'
                    % (len(result.angles) / max(len(result.joint_names), 1) / result.fps,
                       time.monotonic() - asked))
        return True

    def sentence_started(self, sentence, lead_s=0.0):
        """A sentence's audio starts now, heard lead_s later: its generated motion, or keywords.

        In the hybrid mode the motion carries the sentence's keyword gesture,
        placed at its word.
        """
        prepared, self.next_motion = self.next_motion, None
        timing, self.next_timing = self.next_timing, None
        if prepared is None:
            self.streamer.clear()
            self.gesturer.sentence_started(sentence)
            return
        if not self.streamer.holding_animation():
            self.cancel()          # body talk of an earlier sentence without a motion
        cue = None
        if self.mode() == 'hybrid' and timing is not None:
            duration, words, voiced = timing
            cue = plan_cue(sentence, self.config['keyword_groups'],
                           self.config['head_gestures'], duration, self.leads, words, voiced,
                           self.config.get('plans'))
            if cue is not None:
                self.logger('hybrid: "%s" (%s) at %.2f s into "%s"'
                            % (cue.word, cue.group, cue.offset_s, sentence[:60]))
        self.streamer.play(GeneratedMotion(*prepared, start=time.monotonic() + lead_s), cue)

    def publish(self, names, pose, speed):
        """Stream one pose of a generated motion on /joint_angles."""
        msg = self.JointAnglesWithSpeed()
        msg.joint_names = list(names)
        msg.joint_angles = [float(v) for v in pose]
        msg.speed = float(speed)
        msg.relative = 0
        self.joint_pub.publish(msg)

    def hips_upright(self, names):
        """Bring the hips (and knee) among names back upright (before driving)."""
        hips = [n for n in names if n in MotionStreamer.HIPS + ('KneePitch',)]
        if hips:
            msg = self.JointAnglesWithSpeed()
            msg.joint_names = hips
            msg.joint_angles = [0.0] * len(hips)
            msg.speed = self.home_speed
            msg.relative = 0
            self.joint_pub.publish(msg)

    def _tick(self):
        now = time.monotonic()
        g = self.gesturer
        g.set_base_moving(now - self.last_motion < 1.0)
        g.set_yielding(self.foreign_active or self.bowing())
        allowed = g.enabled and not self.foreign_active and not g.base_moving
        if not self.streamer.step(now, allowed, self.foreign_active):
            g.step()
