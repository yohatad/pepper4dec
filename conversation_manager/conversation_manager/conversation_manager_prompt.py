"""
conversation_manager_prompt.py: the system prompt's adjustable parts.

The sentence limit (answer_sentences) and a cultural section generated from
the culture knowledge base (behavior_controller's cultureKnowledgeBase.yaml)
go into data/system_prompt.txt, and the number of visitors into the question.
Pure functions, no ROS and no LLM, so they are unit-tested on their own.

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Date: December 22, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
"""

from typing import Dict, Optional

import yaml

SENTENCE_RULE_2 = '@SENTENCE_RULE_2@'
SENTENCE_RULE_3 = '@SENTENCE_RULE_3@'
ANSWER_SIZE = '@ANSWER_SIZE@'
CULTURE_SECTION = '@CULTURE_SECTION@'


def sentences(count: int) -> str:
    """'one sentence', 'two sentences', ..., for the prompt."""
    words = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five'}
    word = words.get(count, str(count))
    return f'{word} sentence' + ('' if count == 1 else 's')


def load_culture_values(path: str) -> Dict[str, str]:
    """The culture knowledge base's top-level values, as text; {} when unreadable."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return {}
    return {str(k): str(v) for k, v in data.items() if not isinstance(v, (dict, list))}


def cultural_section(culture: Dict[str, str]) -> str:
    """
    Rules for answering Rwandan visitors (CSSR4Africa D1.2), with the culture
    knowledge base's own phrases as examples where it has them.
    """
    social = culture.get('phrase_social_english', '').strip().rstrip('.')
    opening = f' such as "{social}."' if social else ''
    return '\n'.join([
        'Cultural Rules (visitors in Rwanda; from the culture knowledge base):',
        '    1. If the visitor greets you (e.g. "hello", "good morning", "Muraho", '
        '"Mwaramutse", "Mwiriwe"), greet them back first in the same words, then answer.',
        '    2. If the visitor thanks you (e.g. "thank you", "Murakoze"), acknowledge it '
        'kindly, e.g. "You are welcome."',
        '    3. Be respectful and modest: polite words, no slang, never blunt or dismissive. '
        'Address the visitor formally, never by first name.',
        '    4. Do not be too direct in social talk: a short courteous opening'
        f'{opening} is welcome, within the sentence limit.',
        '    5. Aim for a friendly connection, not a purely functional exchange.',
    ])


def compose_system_prompt(
        base: str, answer_sentences: int, culture: Optional[Dict[str, str]]) -> str:
    """
    data/system_prompt.txt with its placeholders filled.

    answer_sentences: the limit on an answer's length (0: none, only "keep it
    short"). culture: the culture knowledge base's values for the cultural
    section, or None for no section.
    """
    if answer_sentences > 0:
        limit = sentences(answer_sentences)
        rule_2 = f'Keep responses concise and limited to a maximum of {limit}.'
        rule_3 = f'Never exceed {limit} under any circumstance.'
        size = f'maximum {limit}'
    else:
        rule_2 = 'Keep responses concise.'
        rule_3 = 'Use more than two sentences only when the question needs them.'
        size = 'a short answer'
    section = cultural_section(culture) if culture is not None else ''
    return (base.replace(SENTENCE_RULE_2, rule_2)
            .replace(SENTENCE_RULE_3, rule_3)
            .replace(ANSWER_SIZE, size)
            .replace(CULTURE_SECTION, section)).strip()


def visitor_note(visitor_count: int) -> str:
    """Added to the question when Pepper speaks to a group ('' for one or unknown)."""
    if visitor_count <= 1:
        return ''
    return (f'(Pepper is speaking with a group of {visitor_count} visitors: '
            'address them all, e.g. "everyone".)')
