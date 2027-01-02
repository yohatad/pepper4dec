"""Unit tests for co-speech gestures (text_to_speech_gesture.py), without ROS.

CoSpeechGesturer is driven tick by tick with a fake animation player and a
fake clock: keyword gestures, body talk, the arms going home when speech
ends, and deliberate gestures (gesture_execution) taking priority.
"""

import os
import random
import threading
from types import SimpleNamespace

import pytest

from text_to_speech.text_to_speech_gesture import (
    CoSpeechGesturer, RosGestureIo, keyword_group, load_gesture_config)

CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'co_speech_gestures.yaml')
CONFIG = load_gesture_config(CONFIG_PATH)
GROUPS = CONFIG['keyword_groups']


class FakePlayer:
    """One animation at a time; finish() ends it, cancel() records and ends it."""

    def __init__(self):
        self.playing = None
        self.started = []
        self.cancels = 0

    def start(self, name):
        assert self.playing is None, 'started while another gesture plays'
        self.playing = name
        self.started.append(name)

    def busy(self):
        return self.playing is not None

    def cancel(self):
        self.cancels += 1
        self.playing = None

    def finish(self):
        self.playing = None


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture
def rig():
    player, clock, homes = FakePlayer(), Clock(), []
    g = CoSpeechGesturer(player, lambda: homes.append(clock.t), CONFIG,
                         rng=random.Random(0), clock=clock)
    return g, player, clock, homes


@pytest.fixture
def head_rig():
    player, clock, heads = FakePlayer(), Clock(), []
    g = CoSpeechGesturer(player, lambda: None, CONFIG, head_gesture=heads.append,
                         rng=random.Random(0), clock=clock)
    return g, player, clock, heads


def name(group):
    return next(n for n, _, _ in GROUPS if n == group)


# ── keyword matching ────────────────────────────────────────────────────────

@pytest.mark.parametrize('sentence,group', [
    ("I don't know the answer to that.", 'dont_know'),
    ('I don’t know.', 'dont_know'),
    ('Yes, the café is open.', 'yes'),
    ('You can find it on the second floor.', 'you'),
    ('This robot was built in France.', 'this'),
    ('Thank you for visiting.', 'please'),
])
def test_keyword_groups(sentence, group):
    assert keyword_group(sentence, GROUPS)[0] == name(group)


def test_greetings_are_left_to_gesture_execution():
    for sentence in ('Hello, and welcome!', 'Goodbye'):   # the tours wave themselves
        assert keyword_group(sentence, GROUPS) is None


def test_keywords_match_whole_words_only():
    assert keyword_group('A notable farmer.', GROUPS) is None   # "no", "far"
    assert keyword_group('The exhibition opens at nine.', GROUPS) is None


def test_every_animation_is_in_the_animation_library():
    names = CONFIG['body_talk'] + [a for _, _, anims in GROUPS for a in anims]
    assert all(n.startswith('animations/Stand/') for n in names)
    assert len(CONFIG['home_pose']) == 12


# ── decisions ───────────────────────────────────────────────────────────────

def test_a_keyword_sentence_starts_with_its_gesture(rig):
    g, player, clock, _ = rig
    g.sentence_started('Please come in!')
    g.step()
    assert player.started[0].split('/')[-1].startswith('Please_')


def test_body_talk_fills_the_rest_of_the_speech(rig):
    g, player, clock, _ = rig
    g.sentence_started('The exhibition opens at nine.')
    for _ in range(8):             # a tick notices each end, then pauses
        g.step()
        player.finish()
        clock.t += 1.0
    assert len(player.started) >= 3
    assert all('/BodyTalk/' in a for a in player.started)
    assert all(a != b for a, b in zip(player.started, player.started[1:])), 'repeated'


def test_gestures_pause_between_each_other(rig):
    g, player, clock, _ = rig
    g.sentence_started('The exhibition opens at nine.')
    g.step()
    player.finish()
    g.step()                       # just noticed the end: pause
    assert len(player.started) == 1
    clock.t += 1.0
    g.step()
    assert len(player.started) == 2


def test_the_arms_go_home_when_speech_ends(rig):
    g, player, clock, homes = rig
    g.sentence_started('The exhibition opens at nine.')
    g.step()
    g.speech_ended()
    g.step()                       # grace: the gesture may finish
    assert player.cancels == 0 and homes == []
    clock.t += 1.0
    g.step()                       # then it is cancelled
    assert player.cancels == 1
    g.step()                       # and the arms go home
    assert homes == [clock.t]
    g.step()
    assert len(homes) == 1, 'home sent twice'


def test_a_sentence_in_the_grace_period_keeps_the_arms_moving(rig):
    g, player, clock, homes = rig
    g.sentence_started('The exhibition opens at nine.')
    g.step()
    g.speech_ended()               # the LLM's next sentence is on its way
    clock.t += 0.3
    g.step()
    g.sentence_started('It closes at six.')
    clock.t += 1.0
    g.step()
    assert player.cancels == 0 and homes == []


def test_no_home_without_a_gesture(rig):
    g, player, clock, homes = rig
    g.step()
    g.speech_ended()
    g.step()
    assert homes == []


def test_a_deliberate_gesture_interrupts_at_once_and_owns_the_arms(rig):
    g, player, clock, homes = rig
    g.sentence_started('The exhibition opens at nine.')
    g.step()
    g.set_yielding(True)           # gesture_execution starts a deictic gesture
    g.step()
    assert player.cancels == 1
    clock.t += 5.0
    g.step()
    assert len(player.started) == 1, 'gestured during the deliberate gesture'
    assert homes == [], 'pulled the arms away from the deliberate gesture'


def test_co_speech_gestures_resume_after_the_deliberate_one(rig):
    g, player, clock, _ = rig
    g.sentence_started('The exhibition opens at nine.')
    g.step()
    g.set_yielding(True)
    g.step()
    g.set_yielding(False)          # still talking
    g.step()                       # pause after the interrupted gesture
    clock.t += 1.0
    g.step()
    assert len(player.started) == 2


def test_after_a_deliberate_gesture_the_arms_are_left_to_it(rig):
    g, player, clock, homes = rig
    g.sentence_started('The exhibition opens at nine.')
    g.step()
    g.set_yielding(True)
    g.step()
    g.speech_ended()
    g.set_yielding(False)
    clock.t += 1.0
    g.step()
    assert homes == []


def test_no_gestures_while_the_base_moves(rig):
    g, player, clock, homes = rig
    g.sentence_started('The exhibition opens at nine.')
    g.step()
    g.set_base_moving(True)
    g.step()                       # cancel
    g.step()                       # home: arms in while driving
    assert player.cancels == 1 and len(homes) == 1
    clock.t += 5.0
    g.step()
    assert len(player.started) == 1


def test_switching_off_stops_and_homes(rig):
    g, player, clock, homes = rig
    g.sentence_started('The exhibition opens at nine.')
    g.step()
    g.set_enabled(False)
    g.step()
    g.step()
    assert player.cancels == 1 and len(homes) == 1
    clock.t += 5.0
    g.step()
    assert len(player.started) == 1


def test_one_keyword_gesture_per_sentence(rig):
    g, player, clock, _ = rig
    g.sentence_started('You and you and you.')
    for _ in range(3):
        g.step()
        player.finish()
        clock.t += 1.0
    assert sum('/You_' in a for a in player.started) == 1


def test_a_keyword_gesture_takes_over_from_body_talk_at_once(rig):
    g, player, clock, _ = rig
    g.sentence_started('The exhibition opens at nine.')
    g.step()                                   # body-talk
    assert '/BodyTalk/' in player.started[-1]
    clock.t += 0.3
    g.sentence_started('You can find it upstairs.')
    g.step()                                   # cancel the body-talk
    assert player.cancels == 1
    g.step()                                   # and start at once, no pause
    assert '/You_' in player.started[-1]


def test_a_long_keyword_gesture_runs_its_minimum_before_giving_way(rig):
    g, player, clock, _ = rig
    g.sentence_started('Please come in!')
    g.step()
    assert '/Please_' in player.started[-1]
    clock.t += 0.5
    g.sentence_started('I do not know the answer.')
    g.step()
    assert player.cancels == 0                 # Please has run only 0.5 s
    clock.t += 0.6                             # now 1.1 s
    g.step()
    assert player.cancels == 1
    g.step()
    assert '/IDontKnow_' in player.started[-1]


def test_no_takeover_without_a_keyword(rig):
    g, player, clock, _ = rig
    g.sentence_started('Please come in!')
    g.step()
    clock.t += 2.0
    g.sentence_started('The exhibition opens at nine.')
    g.step()
    assert player.cancels == 0 and len(player.started) == 1


def test_no_takeover_while_a_deliberate_gesture_holds_the_arms(rig):
    g, player, clock, _ = rig
    g.sentence_started('The exhibition opens at nine.')
    g.step()
    g.set_yielding(True)
    g.step()                                   # co-speech gesture cancelled
    g.sentence_started('You can find it upstairs.')
    clock.t += 1.0
    g.step()
    g.step()
    assert len(player.started) == 1


# ── head gestures ───────────────────────────────────────────────────────────

# Animations measured to move the head on the robot (2026-12-09).
HEAD_MOVERS = {
    'Enthusiastic_4', 'Enthusiastic_5', 'Great_1', 'No_3', 'No_8', 'No_9', 'Yes_1', 'Yes_2',
    'Yes_3', 'IDontKnow_1', 'IDontKnow_2', 'Maybe_1', 'BodyTalk_1', 'BodyTalk_2'}


def test_no_animation_moves_the_head():
    names = CONFIG['body_talk'] + [a for _, _, anims in GROUPS for a in anims]
    assert not HEAD_MOVERS & {n.split('/')[-1] for n in names}


@pytest.mark.parametrize('sentence,kind', [
    ('Yes, it is open.', 'nod'), ('No, it is closed.', 'head_shake')])
def test_yes_and_no_move_the_head_and_the_arms_body_talk(head_rig, sentence, kind):
    g, player, clock, heads = head_rig
    g.sentence_started(sentence)
    g.step()
    assert heads == [kind]
    assert '/BodyTalk/' in player.started[-1]


def test_a_head_gesture_does_not_interrupt_the_arms(head_rig):
    g, player, clock, heads = head_rig
    g.sentence_started('The exhibition opens at nine.')
    g.step()
    g.sentence_started('Yes, every day.')
    g.step()
    assert heads == ['nod'] and player.cancels == 0


@pytest.mark.parametrize('block', [
    lambda g: g.set_enabled(False),
    lambda g: g.set_yielding(True),
    lambda g: g.set_base_moving(True)])
def test_no_head_gesture_when_gestures_are_not_allowed(head_rig, block):
    g, player, clock, heads = head_rig
    block(g)
    g.sentence_started('Yes, it is open.')
    assert heads == []


def _status(goal_id, status):
    info = SimpleNamespace(goal_id=SimpleNamespace(uuid=list(goal_id)))
    return SimpleNamespace(goal_info=info, status=status)


def test_our_own_head_gesture_is_not_yielded_to_but_another_goal_is():
    io = RosGestureIo.__new__(RosGestureIo)
    yielding = []
    io.lock, io.active_goals = threading.Lock(), {}
    io.own_goals = [bytes(range(16))]
    io.bow_until = 0.0
    io.gesturer = SimpleNamespace(set_yielding=yielding.append)
    ours, other = _status(range(16), 2), _status([7] * 16, 2)
    io._on_status('/gesture_execution', SimpleNamespace(status_list=[ours]))
    io._on_status('/gesture_execution', SimpleNamespace(status_list=[ours, other]))
    assert yielding == [False, True]


@pytest.mark.parametrize('group', [
    'head_gesture: wave', 'animations: []'])
def test_a_bad_keyword_group_is_refused(tmp_path, group):
    p = tmp_path / 'g.yaml'
    p.write_text('body_talk: [a]\nkeyword_groups:\n  - name: x\n    words: [x]\n    %s\n'
                 % group)
    with pytest.raises(ValueError):
        load_gesture_config(str(p))


def test_a_bad_config_is_refused(tmp_path):
    p = tmp_path / 'g.yaml'
    p.write_text('prefix: "animations/Stand/"\nbody_talk: []\n')
    with pytest.raises(ValueError):
        load_gesture_config(str(p))


# ── generated gestures ───────────────────────────────────────────────────────

def test_generated_motion_plays_its_frames_from_the_start():
    from text_to_speech.text_to_speech_gesture import GeneratedMotion
    # Two joints, three frames at 10 fps, frame-major as GenerateGesture sends them
    motion = GeneratedMotion(['A', 'B'], 10.0, [0.0, 1.0, 0.1, 1.1, 0.2, 1.2], start=5.0)
    assert motion.duration == pytest.approx(0.3)
    assert motion.pose(4.9) is None                        # before its audio is heard
    assert motion.pose(5.0) == pytest.approx([0.0, 1.0])
    assert motion.pose(5.15) == pytest.approx([0.1, 1.1])
    assert motion.pose(5.29) == pytest.approx([0.2, 1.2])
    assert motion.pose(5.31) is None and motion.finished(5.31)
    assert not motion.finished(5.29)


def test_generated_motion_drops_an_incomplete_frame():
    from text_to_speech.text_to_speech_gesture import GeneratedMotion
    motion = GeneratedMotion(['A', 'B'], 30.0, [0.0, 1.0, 0.5], start=0.0)
    assert len(motion.frames) == 1 and motion.pose(0.0) == pytest.approx([0.0, 1.0])
    assert GeneratedMotion([], 30.0, [], start=0.0).pose(0.0) is None
