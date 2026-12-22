"""
test_prompt.py: the system prompt's sentence limit, cultural section and
group note (conversation_manager_prompt), and the shipped prompt's
placeholders.

Run via: colcon test --packages-select conversation_manager

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Date: December 22, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
"""

from pathlib import Path

from conversation_manager import conversation_manager_prompt as prompt

BASE = ('2. @SENTENCE_RULE_2@\n3. @SENTENCE_RULE_3@\n'
        '"answer": "<@ANSWER_SIZE@>"\n@CULTURE_SECTION@\nNatural rules')
SHIPPED = Path(__file__).parent.parent / 'data' / 'system_prompt.txt'


def test_sentence_limit():
    text = prompt.compose_system_prompt(BASE, 1, None)
    assert 'maximum of one sentence.' in text
    assert 'Never exceed one sentence ' in text
    assert '"<maximum one sentence>"' in text
    assert 'two sentences' in prompt.compose_system_prompt(BASE, 2, None)
    unlimited = prompt.compose_system_prompt(BASE, 0, None)
    assert 'maximum' not in unlimited and 'Keep responses concise.' in unlimited
    assert '@' not in text


def test_cultural_section_from_the_knowledge_base():
    text = prompt.compose_system_prompt(
        BASE, 1, {'phrase_social_english': 'I hope you are well'})
    assert 'Cultural Rules' in text
    assert 'greet them back first' in text
    assert '"I hope you are well."' in text
    # Without the knowledge base's values: the rules, without the example
    assert 'such as' not in prompt.compose_system_prompt(BASE, 1, {})
    # Off: no section
    assert 'Cultural Rules' not in prompt.compose_system_prompt(BASE, 1, None)


def test_culture_values(tmp_path):
    kb = tmp_path / 'culture.yaml'
    kb.write_text('pause_duration: 2\nphrase_social_english: "Be well"\n'
                  'utility_phrases:\n  english:\n    a: b\n')
    values = prompt.load_culture_values(str(kb))
    assert values == {'pause_duration': '2', 'phrase_social_english': 'Be well'}
    assert prompt.load_culture_values(str(tmp_path / 'missing.yaml')) == {}


def test_group_note():
    assert prompt.visitor_note(0) == ''
    assert prompt.visitor_note(1) == ''
    assert 'group of 3 visitors' in prompt.visitor_note(3)


def test_shipped_prompt_has_every_placeholder():
    text = SHIPPED.read_text(encoding='utf-8')
    for placeholder in (prompt.SENTENCE_RULE_2, prompt.SENTENCE_RULE_3,
                        prompt.ANSWER_SIZE, prompt.CULTURE_SECTION):
        assert text.count(placeholder) == 1, placeholder
    composed = prompt.compose_system_prompt(text, 1, {})
    assert '@' not in composed
