"""Unit tests for the hybrid co-speech gestures (text_to_speech_gesture.py), without ROS.

The keyword's word and its time in the sentence's audio, the cue placed
from them, and MotionStreamer driven tick by tick with a fake io: the
generated motion pauses for the keyword animation or the bow and goes on at
the current time, and everything stops for deliberate gestures and the base.
"""

import os
import random
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from text_to_speech import text_to_speech_implementation as impl
from text_to_speech.text_to_speech_gesture import (
    Cue, GeneratedMotion, MotionStreamer, RosGestureIo, keyword_match, load_gesture_config,
    plan_cue, voiced_span, word_time)

CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'co_speech_gestures.yaml')
CONFIG = load_gesture_config(CONFIG_PATH)
GROUPS = CONFIG['keyword_groups']
LEADS = {'animation': 0.8, 'bow': 2.0 / 3, 'nod': 0.2, 'head_shake': 0.2}


# ── the keyword's word ──────────────────────────────────────────────────────

@pytest.mark.parametrize('sentence,group,word', [
    ('Some of what I am doing with you, like the bow when I greeted you, comes from it.',
     'bow', 'bow'),
    ('She bowed to the visitors.', 'bow', 'bowed'),
    ('I will show you three robots, one that looks a lot like me.', 'me', 'me'),
    ('Thank you for spending time with me!', 'me', 'me'),
    ('I hope you enjoyed it.', 'me', 'I'),
    ('As you can see, we are the same model!', 'you', 'you'),
    ('Thank you for visiting.', 'please', 'Thank you'),
])
def test_the_keyword_word_is_the_groups_first_listed_one(sentence, group, word):
    name, _, found, index = keyword_match(sentence, GROUPS)
    assert (name, found) == (group, word)
    assert sentence[index:index + len(word)] == word


def test_no_keyword_no_match():
    assert keyword_match('The exhibition opens at nine.', GROUPS) is None
    assert keyword_match('A rainbow and an elbow.', GROUPS) is None   # not "bow"


def test_the_bow_group_asks_gesture_execution_for_a_bow():
    assert CONFIG['head_gestures']['bow'] == 'bow'
    assert [n for n, _, _ in GROUPS][0] == 'bow'


# ── the word's time ─────────────────────────────────────────────────────────

def test_word_time_by_character_share_of_the_voiced_audio():
    sentence = 'abcdefghij'                 # 10 characters
    assert word_time(sentence, 5, 3.0) == pytest.approx(1.5)
    assert word_time(sentence, 5, 3.0, voiced=(0.5, 2.5)) == pytest.approx(1.5)
    assert word_time(sentence, 0, 3.0, voiced=(0.5, 2.5)) == pytest.approx(0.5)


def test_word_time_from_the_voices_word_timestamps():
    sentence = 'Thank you for spending time with me!'
    words = [('Thank', 0.1, 0.3), ('you', 0.3, 0.5), ('for', 0.5, 0.6), ('spending', 0.6, 1.0),
             ('time', 1.0, 1.2), ('with', 1.2, 1.4), ('me', 1.4, 1.6), ('!', 1.6, 1.7)]
    assert word_time(sentence, sentence.index('me!'), 2.0, words) == pytest.approx(1.4)
    assert word_time(sentence, 0, 2.0, words) == pytest.approx(0.1)


def test_word_time_skips_timestamps_not_found_in_the_text():
    sentence = 'It has 3 joints, like me.'
    words = [('It', 0.0, 0.1), ('has', 0.1, 0.3), ('three', 0.3, 0.6), ('joints', 0.6, 1.0),
             (',', 1.0, 1.1), ('like', 1.1, 1.3), ('me', 1.3, 1.5)]
    assert word_time(sentence, sentence.index('me.'), 2.0, words) == pytest.approx(1.3)


def test_word_time_falls_back_to_characters_when_no_timestamp_fits():
    assert word_time('hello there', 6, 2.2, [('xyz', 0.0, 1.0)]) == pytest.approx(1.2)


def test_voiced_span_trims_the_silence():
    rate = 100
    audio = np.zeros(300, dtype=np.float32)
    audio[50:250] = 0.5
    assert voiced_span(audio, rate) == pytest.approx((0.5, 2.5))
    assert voiced_span(np.zeros(100), rate) == (0.0, 1.0)


# ── the cue ─────────────────────────────────────────────────────────────────

def test_a_cue_leads_its_word():
    sentence = 'abcde me'                    # "me" at 6 of 8 characters
    cue = plan_cue(sentence, GROUPS, CONFIG['head_gestures'], 4.0, LEADS)
    assert cue.kind == 'animation' and cue.group == 'me' and cue.word == 'me'
    assert cue.offset_s == pytest.approx(3.0 - 0.8)
    assert cue.options == next(a for n, _, a in GROUPS if n == 'me')


def test_a_bow_cue_starts_a_third_of_the_bow_early_never_before_the_sentence():
    cue = plan_cue('Bow, please.', GROUPS, CONFIG['head_gestures'], 3.0, LEADS)
    assert cue.kind == 'bow' and cue.offset_s == 0.0
    sentence = 'Then came the bow.'
    cue = plan_cue(sentence, GROUPS, CONFIG['head_gestures'], 3.6, LEADS)
    share = sentence.index('bow') / len(sentence)
    assert cue.offset_s == pytest.approx(share * 3.6 - 2.0 / 3)


def test_a_nod_cue_and_no_cue():
    cue = plan_cue('It is open, yes.', GROUPS, CONFIG['head_gestures'], 2.0, LEADS)
    assert cue.kind == 'nod' and cue.options == []
    assert plan_cue('Nothing to see.', GROUPS, CONFIG['head_gestures'], 2.0, LEADS) is None


# ── the stream ──────────────────────────────────────────────────────────────

class FakeIo:
    """Records what the streamer asks for; animations and bows end when told."""

    def __init__(self):
        self.published, self.started, self.heads, self.calls = [], [], [], []
        self.playing = False
        self.bow_running = False
        self.cancels = 0

    def publish(self, names, pose, speed):
        self.published.append((list(pose), speed))

    def start(self, name):
        self.started.append(name)
        self.playing = True

    def busy(self):
        return self.playing

    def cancel(self):
        if self.playing:
            self.cancels += 1
        self.playing = False

    def bow(self):
        self.calls.append('bow')
        self.bow_running = True

    def bowing(self):
        return self.bow_running

    def head_gesture(self, kind):
        self.heads.append(kind)

    def send_home(self):
        self.calls.append('home')

    def hips_upright(self, names):
        self.calls.append('hips')


def motion(seconds=3.0, start=10.0):
    """One joint whose angle is the time since the start, at 10 fps."""
    n = int(seconds * 10)
    return GeneratedMotion(['HipPitch'], 10.0, [i / 10 for i in range(n)], start=start)


def cue(offset, kind='animation', options=('anim/A',)):
    return Cue(offset, 'g', 'w', kind, list(options))


@pytest.fixture
def rig():
    io = FakeIo()
    return io, MotionStreamer(io, 0.6, resume_s=1.0, resume_speed=0.15,
                              rng=random.Random(0))


def run(streamer, t0, t1, allowed=True, yielding=False):
    t = t0
    while t < t1 - 1e-9:
        streamer.step(t, allowed, yielding)
        t += 0.05


def test_without_a_cue_the_motion_streams_and_ends(rig):
    io, s = rig
    assert not s.step(9.0, True, False)            # nothing to play: the gesturer's turn
    s.play(motion())
    assert s.step(9.9, True, False) and io.published == []     # its audio not heard yet
    s.step(11.0, True, False)
    assert io.published[-1] == ([pytest.approx(1.0)], 0.6)
    s.step(13.1, True, False)                       # ended at the home pose
    assert not s.step(13.2, True, False) and io.calls == []


def test_the_keyword_animation_plays_at_its_word_and_the_stream_goes_on_after(rig):
    io, s = rig
    s.play(motion(4.0), cue(1.0))
    run(s, 10.0, 10.95)
    assert io.started == []
    sent = len(io.published)
    run(s, 11.0, 12.0)                              # the animation holds the stream
    assert io.started == ['anim/A'] and len(io.published) == sent
    io.playing = False                              # it ends at 12.0
    s.step(12.0, True, False)
    assert io.calls == ['home', 'hips']             # hands, wrists, knee it moved
    pose, speed = io.published[-1]
    assert pose == [pytest.approx(2.0)]             # at the current time, not where it paused
    assert speed == pytest.approx(0.15)             # catching up gently
    s.step(12.9, True, False)
    assert io.published[-1][1] == pytest.approx(0.15)
    s.step(13.05, True, False)                      # resume_s later: the motion's own speed
    assert io.published[-1][1] == pytest.approx(0.6)


def test_one_keyword_gesture_per_sentence(rig):
    io, s = rig
    s.play(motion(), cue(0.5))
    run(s, 10.0, 11.0)
    io.playing = False
    run(s, 11.0, 13.0)
    assert io.started == ['anim/A']


def test_a_bow_pauses_the_stream_with_the_arms_home_until_it_ends(rig):
    io, s = rig
    s.play(motion(), cue(0.5, 'bow', ()))
    run(s, 10.0, 11.5)
    assert io.calls == ['bow']
    sent = len(io.published)
    run(s, 11.5, 12.0)
    assert len(io.published) == sent                # nothing sent to the hips meanwhile
    io.bow_running = False
    s.step(12.0, True, False)
    assert io.published[-1][0] == [pytest.approx(2.0)]


def test_a_nod_leaves_the_stream_running(rig):
    io, s = rig
    s.play(motion(), cue(0.5, 'nod', ()))
    run(s, 10.0, 11.0)
    assert io.heads == ['nod'] and io.published[-1][0] == [pytest.approx(0.9)]


def test_a_gesture_outlasting_the_motion_ends_with_the_arms_home(rig):
    io, s = rig
    s.play(motion(1.0), cue(0.8))
    run(s, 10.0, 12.0)
    assert io.calls == []
    io.playing = False
    s.step(12.0, True, False)
    assert io.calls == ['home', 'hips']
    assert not s.step(12.1, True, False)


@pytest.mark.parametrize('yielding', [False, True])
def test_stopping_cancels_our_animation_and_homes_unless_yielding(rig, yielding):
    io, s = rig
    s.play(motion(), cue(0.2))
    run(s, 10.0, 10.5)
    s.step(10.5, False, yielding)
    assert io.cancels == 1 and not io.playing
    assert io.calls == ([] if yielding else ['home', 'hips'])
    assert not s.step(10.6, True, False)            # the motion is dropped


def test_the_next_sentences_gesture_takes_over_from_a_running_one(rig):
    io, s = rig
    s.play(motion(1.0), cue(0.5))
    run(s, 10.0, 11.0)
    s.play(motion(2.0, start=11.0), cue(0.3, options=('anim/B',)))
    run(s, 11.0, 11.3)
    assert io.cancels == 0
    s.step(11.3, True, False)                       # due: the earlier one makes way
    assert io.cancels == 1
    s.step(11.35, True, False)
    assert io.started == ['anim/A', 'anim/B']


def test_a_cue_that_cannot_fire_in_time_is_dropped(rig):
    io, s = rig
    s.play(motion(1.0), cue(0.5))
    io.bow_running = True
    s.holding = 'bow'                               # an earlier bow still runs
    run(s, 10.0, 11.6)
    io.bow_running = False
    run(s, 11.6, 12.0)
    assert io.started == []


# ── our own bow is not a deliberate gesture to stop for ──────────────────────

def _status(goal_id, status):
    info = SimpleNamespace(goal_id=SimpleNamespace(uuid=list(goal_id)))
    return SimpleNamespace(goal_info=info, status=status)


def test_our_own_bow_holds_the_keyword_gestures_but_does_not_stop_the_stream():
    io = RosGestureIo.__new__(RosGestureIo)
    yielding = []
    io.lock, io.active_goals = threading.Lock(), {}
    io.own_goals = [bytes(range(16))]
    io.bow_until = time.monotonic() + 5.0            # our bow runs
    io.gesturer = SimpleNamespace(set_yielding=yielding.append)
    io._on_status('/gesture_execution', SimpleNamespace(status_list=[_status(range(16), 2)]))
    assert yielding == [True] and not io.foreign_active
    io._bow_ended(None)
    assert not io.bowing()
    io._on_status('/gesture_execution', SimpleNamespace(status_list=[_status([7] * 16, 2)]))
    assert yielding == [True, True] and io.foreign_active


# ── Kokoro's word timestamps ─────────────────────────────────────────────────

def test_kokoro_word_timestamps_follow_the_audio_chunks(monkeypatch):
    class Result:
        def __init__(self, n, tokens):
            self.audio, self.tokens = np.zeros(n, dtype=np.float32), tokens

        def __iter__(self):
            return iter(('g', 'p', self.audio))

    tok = SimpleNamespace
    chunks = [Result(24000, [tok(text='Hello', start_ts=0.1, end_ts=0.5),
                             tok(text='.', start_ts=None, end_ts=None)]),
              Result(12000, [tok(text='me', start_ts=0.2, end_ts=0.4)])]
    monkeypatch.setattr(impl, 'kokoro_pipeline', lambda text, voice, speed: iter(chunks))
    words = []
    audio = impl.synthesize_kokoro('Hello. me', 'af_bella', 24000, words=words)
    assert len(audio) == 36000
    assert words == [('Hello', 0.1, 0.5), ('me', pytest.approx(1.2), pytest.approx(1.4))]
