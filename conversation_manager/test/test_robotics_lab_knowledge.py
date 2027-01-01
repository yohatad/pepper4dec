"""The Robotics and AI Lab's knowledge (knowledge:=robotics_lab): its prompt, data and settings."""

import json
from pathlib import Path

import yaml

from conversation_manager import conversation_manager_prompt as prompt

PACKAGE = Path(__file__).parent.parent
LAB_PROMPT = PACKAGE / 'data' / 'system_prompt_robotics_lab.txt'
UPANZI_PROMPT = PACKAGE / 'data' / 'system_prompt.txt'


def test_the_lab_prompt_has_every_placeholder_of_the_upanzi_one():
    lab, upanzi = LAB_PROMPT.read_text(), UPANZI_PROMPT.read_text()
    for placeholder in ('@SENTENCE_RULE_2@', '@SENTENCE_RULE_3@', '@ANSWER_SIZE@',
                        '@CULTURE_SECTION@'):
        assert lab.count(placeholder) == upanzi.count(placeholder), placeholder
    composed = prompt.compose_system_prompt(lab, 1, {})
    assert '@SENTENCE_RULE' not in composed and '@ANSWER_SIZE@' not in composed
    assert 'Roomba' in composed and 'Lynxmotion' in composed
    assert 'DPI' not in composed and 'MOSIP' not in composed


def test_the_lab_data_holds_the_three_robots():
    docs = json.loads((PACKAGE / 'data' / 'robotics_lab_data.json').read_text())
    assert [d['doc_id'] for d in docs] == ['roomba', 'lynxmotion_arm', 'pepper_robot']
    for doc in docs:
        assert doc['title'] and doc['text'] and doc['keywords']


def test_the_lab_settings_point_at_files_that_exist():
    params = yaml.safe_load(
        (PACKAGE / 'config' / 'conversation_manager_robotics_lab.yaml').read_text()
    )['conversation_manager']['ros__parameters']
    assert params['collection_name'] != 'upanzi_knowledge'
    for key in ('data_default_path', 'system_prompt_path'):
        assert (PACKAGE / params[key]).is_file(), key
