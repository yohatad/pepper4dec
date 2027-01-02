"""Offline gesture plans in hybrid mode: plan first, keyword groups for unplanned sentences."""

import os
import tempfile

import pytest

from text_to_speech.text_to_speech_gesture import (load_gesture_config, load_gesture_plans,
                                                   plan_cue, plan_key)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
LEADS = {'animation': 1.2, 'bow': 0.66, 'nod': 0.2, 'head_shake': 0.2}

PLANS = """plans:
  "This robot can't walk, but it can grab things.":
    intent: contrast
    trigger: but
  "Students write programs that use these sensors.":
    intent: null
  "When I bowed to you at the start, that was something they taught me.":
    intent: bow
    trigger: bowed
  "It cleans the floor.":
    intent: teleport
    trigger: floor
"""


@pytest.fixture
def plans() -> dict:
    with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as f:
        f.write(PLANS)
    yield load_gesture_plans(f.name, os.path.join(DATA, 'gesture_inventory.yaml'),
                             'animations/Stand/')
    os.remove(f.name)


@pytest.fixture
def config() -> dict:
    return load_gesture_config(os.path.join(DATA, 'co_speech_gestures.yaml'))


def cue(sentence: str, config: dict, plans: dict, seconds: float = 4.0):
    return plan_cue(sentence, config['keyword_groups'], config['head_gestures'], seconds,
                    LEADS, plans=plans)


def test_a_planned_gesture_replaces_the_keyword_one(config: dict, plans: dict) -> None:
    c = cue("This robot can't walk, but it can grab things.", config, plans)
    assert c.group == 'contrast' and c.word == 'but' and c.kind == 'animation'
    assert c.options == ['animations/Stand/Gestures/But_1']      # keywords would say "this"


def test_planned_none_means_no_gesture_not_the_keyword(config: dict, plans: dict) -> None:
    assert cue('Students write programs that use these sensors.', config, plans) is None
    # Without plans the keyword group "this" would fire on "these"
    assert cue('Students write programs that use these sensors.', config, None).group == 'this'


def test_a_planned_bow_is_a_head_gesture_led_by_its_lead(config: dict, plans: dict) -> None:
    c = cue('When I bowed to you at the start, that was something they taught me.', config,
            plans)
    assert c.kind == 'bow' and c.word == 'bowed' and c.options == []


def test_unplanned_and_unknown_intents_use_the_keywords(config: dict, plans: dict) -> None:
    assert cue('Thank you for coming.', config, plans).group == 'please'
    assert 'it cleans the floor.' not in plans                     # unknown intent left out
    assert cue('It cleans the floor.', config, plans) is None       # and no keyword there


def test_lookup_ignores_case_spacing_and_apostrophes(plans: dict) -> None:
    assert plan_key("This  robot can\u2019t walk, BUT it can grab things.") == \
        plan_key("This robot can't walk, but it can grab things.")
    assert plan_key("This robot can\u2019t walk, but it can grab things.") in plans


def test_the_shipped_plans_load_against_the_shipped_inventory() -> None:
    shipped = load_gesture_plans(os.path.join(DATA, 'gesture_plans.yaml'),
                                 os.path.join(DATA, 'gesture_inventory.yaml'))
    assert len(shipped) > 0
    assert any(v is not None and v[3] == 'bow' for v in shipped.values())
