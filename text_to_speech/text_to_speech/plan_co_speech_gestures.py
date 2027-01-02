"""plan_co_speech_gestures.py

Offline planning of meaningful co-speech gestures for the tour's texts.

An LLM (the OpenAI-compatible API conversation_manager uses, DeepSeek by
default) reads every sentence a knowledge base makes Pepper say and picks, for
each, at most one meaningful gesture from data/gesture_inventory.yaml (point
to itself, to the listener, present this, a bow, ...), with the words it goes
with. The plans are checked (a known intent, words really in the sentence) and
written to a YAML file, to review and edit before use. Sentences already in
that file keep their plan unless --replan is given, so a re-run only asks about
new or changed texts. Nothing about visitors is sent: only the knowledge
bases' texts.

Usage (ROS sourced; the key in LLM_API_KEY, as for conversation_manager), one
command with the plans file kept in the package source:
    ros2 run text_to_speech plan_co_speech_gestures --kb labEnvironmentKnowledgeBase.yaml
        --out ~/ros2_ws/src/pepper4dec/text_to_speech/data/gesture_plans.yaml

Author:      Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email:       dec-pepper-tour@andrew.cmu.edu
Date:        January 2, 2027
Version:     v1.0

Copyright (C) 2027 Carnegie Mellon University Africa
This software is provided 'as-is' for research and
educational purposes within the DEC project.
"""

# Standard library
import argparse
import datetime
import json
import os
import re
import sys
from typing import Any, Dict, Iterator, List, Optional, Tuple

# Third-party
import yaml

# ROS2
from ament_index_python.packages import get_package_share_directory

# Local (relative)
from .text_to_speech_gesture import keyword_match, load_gesture_config
from .text_to_speech_implementation import split_into_sentences

DEFAULT_BASE_URL = 'https://api.deepseek.com/v1'    # conversation_manager's llm_base_url
DEFAULT_MODEL = 'deepseek-chat'                     # and llm_model
TEXT_FIELDS = re.compile(r'^(gesture|closing|bridge|second)_message_english(_child|_older)?$')

SYSTEM_PROMPT = """You plan co-speech gestures for Pepper, a humanoid robot tour guide.
Pepper's arms already move with the rhythm of its speech; you add a meaningful gesture only
where a word or short phrase clearly carries one of the meanings below. Be sparing: about one
sentence in two or three, at most, gets one; a passage of one or two sentences often needs none.
At most one gesture per sentence. Pepper's head stays on the visitor; you control it only
through the agree (nod), negate (head shake) and bow intents.

Rules:
- self: only when Pepper speaks about itself (I, me, my, "a robot like me"); never for other
  robots or for "a robot" in general.
- listener: only when Pepper addresses the visitor directly; not for a generic "you".
- this_here: only when presenting something actually there (this is, here is, meet).
- up_big and down_low: only real direction, height or size (underneath, the floor, above);
  never figurative ("great for learning", "a big idea").
- report and explain: only for the sentence's main point, not for every mention of students.
- Do not give the same intent to two consecutive sentences unless both clearly need it.
- bow: a sentence that mentions bowing (bow, bowed, bowing) gets bow, with confidence 3,
  even when Pepper also speaks about itself in it.

Intents (name: when it fits):
{intents}

For each numbered sentence return: the intent name or null; the trigger, the exact words
(1 to 4, copied from that sentence, same spelling) the gesture goes with; a confidence from
1 (weak) to 3 (clear); a reason of at most 12 words. Answer with JSON only:
{{"plans": [{{"sentence": 1, "intent": "self", "trigger": "me", "confidence": 3,
"reason": "..."}}, ...]}}"""


def load_inventory(path: str) -> Dict[str, Dict[str, Any]]:
    """Return the intents of gesture_inventory.yaml (name -> meaning and gesture)."""
    with open(path) as f:
        intents = yaml.safe_load(f)['intents']
    for name, intent in intents.items():
        if not intent.get('meaning') or not (intent.get('animations') or
                                             intent.get('head_gesture')):
            raise ValueError(f'{path}: intent {name} needs a meaning and animations '
                             'or a head_gesture')
    return intents


def knowledge_base_texts(path: str) -> Iterator[Tuple[str, str]]:
    """Yield (where, text) for every English text a knowledge base makes Pepper say."""
    with open(path) as f:
        kb = yaml.safe_load(f)
    name = os.path.basename(path)
    for key, value in (kb.get('utility_phrases', {}) or {}).get('english', {}).items():
        if isinstance(value, str) and value.strip():
            yield f'{name}:utility_phrases:{key}', value
    for number, location in (kb.get('locations') or {}).items():
        for key, value in location.items():
            if TEXT_FIELDS.match(key) and isinstance(value, str) and value.strip():
                yield f'{name}:{number}:{key}', value


def find_knowledge_base(name: str) -> str:
    """Return the path of a knowledge base: as given, or in behavior_controller's data."""
    if os.path.exists(name):
        return name
    return os.path.join(get_package_share_directory('behavior_controller'), 'data', name)


def normalise(text: str) -> str:
    """Return text compared without case and with straight apostrophes."""
    return text.lower().replace('\u2019', "'")


def check_plan(sentence: str, plan: Dict[str, Any],
               intents: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, str]]:
    """Return a clean plan for sentence, or None when it names no usable gesture.

    The intent must be in the inventory and the trigger must occur in the sentence.
    """
    intent = plan.get('intent')
    trigger = str(plan.get('trigger') or '').strip()
    if intent in (None, '', 'null') or intent not in intents or not trigger:
        return None
    if normalise(trigger) not in normalise(sentence):
        return None
    try:
        confidence = max(1, min(3, int(plan.get('confidence', 2))))
    except (TypeError, ValueError):
        confidence = 2
    return {'intent': str(intent), 'trigger': trigger, 'confidence': confidence,
            'reason': str(plan.get('reason') or '')[:120]}


def keep_sparse(plans: List[Optional[Dict[str, Any]]],
                share: float = 0.5) -> List[Optional[Dict[str, Any]]]:
    """Keep at most share of a passage's sentences with a gesture, the most confident first.

    The prompt asks the model to be sparing; this holds even when it is not. Ties keep
    the earlier sentence.
    """
    limit = max(1, int(len(plans) * share + 0.5)) if len(plans) > 1 else 1
    ranked = sorted((i for i, p in enumerate(plans) if p),
                    key=lambda i: (-plans[i]['confidence'], i))
    kept = set(ranked[:limit])
    return [p if i in kept else None for i, p in enumerate(plans)]


def ask(client: Any, model: str, system: str,
        sentences: List[str]) -> List[Dict[str, Any]]:
    """Ask the LLM to plan the numbered sentences; return its plans (possibly empty)."""
    numbered = '\n'.join(f'{i + 1}. {s}' for i, s in enumerate(sentences))
    reply = client.chat.completions.create(
        model=model, temperature=0.0, response_format={'type': 'json_object'},
        messages=[{'role': 'system', 'content': system},
                  {'role': 'user', 'content': f'Sentences:\n{numbered}'}])
    try:
        data = json.loads(reply.choices[0].message.content or '{}')
    except json.JSONDecodeError:
        return []
    plans = data.get('plans', []) if isinstance(data, dict) else []
    return [p for p in plans if isinstance(p, dict)]


def read_plans(path: str) -> Dict[str, Dict[str, Any]]:
    """Return the plans already in path (sentence -> plan), or none."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return dict(data.get('plans') or {})


def write_plans(path: str, plans: Dict[str, Dict[str, Any]], model: str) -> None:
    """Write the plans with a header saying how they were made."""
    header = (
        '# gesture_plans.yaml\n#\n'
        '# Meaningful co-speech gestures planned offline for the knowledge bases\' texts by\n'
        f'# plan_co_speech_gestures ({model}, {datetime.date.today().isoformat()}).\n'
        '# Sentence -> intent (data/gesture_inventory.yaml) and the words it goes with;\n'
        '# intent null = no meaningful gesture. Review and edit freely: a re-run keeps\n'
        '# these entries unless --replan is given.\n\n')
    with open(path, 'w') as f:
        f.write(header)
        yaml.safe_dump({'plans': plans}, f, sort_keys=False, allow_unicode=True, width=100)


def main(argv: Optional[List[str]] = None) -> int:
    """Plan the gestures of the given knowledge bases' texts; return an exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[2])
    parser.add_argument('--kb', action='append', required=True,
                        help='knowledge base (name in behavior_controller/data, or a path)')
    parser.add_argument('--out', required=True, help='plans YAML to write (and keep)')
    parser.add_argument('--replan', action='store_true', help='ask again for every sentence')
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--base-url', default=DEFAULT_BASE_URL)
    parser.add_argument('--dry-run', action='store_true',
                        help='print the texts and the prompt, call nothing')
    parser.add_argument('--inventory', help="default: this package's data/gesture_inventory.yaml")
    parser.add_argument('--gesture-config',
                        help="default: this package's data/co_speech_gestures.yaml (to compare)")
    args = parser.parse_args(argv)

    def data(name: str) -> str:
        return os.path.join(get_package_share_directory('text_to_speech'), 'data', name)

    intents = load_inventory(args.inventory or data('gesture_inventory.yaml'))
    groups = load_gesture_config(
        args.gesture_config or data('co_speech_gestures.yaml'))['keyword_groups']
    system = SYSTEM_PROMPT.format(intents='\n'.join(
        f'- {name}: {intent["meaning"]}' for name, intent in intents.items()))

    texts = [(where, text) for kb in args.kb
             for where, text in knowledge_base_texts(find_knowledge_base(kb))]
    plans = {} if args.replan else read_plans(args.out)
    todo = [(w, t, split_into_sentences(t)) for w, t in texts]
    todo = [(w, t, s) for w, t, s in todo if any(x not in plans for x in s)]
    print(f'{len(texts)} texts, {len(todo)} to plan', file=sys.stderr)
    if args.dry_run:
        print(system)
        for where, _, sentences in todo:
            print(f'\n[{where}]\n' + '\n'.join(sentences))
        return 0

    key = os.environ.get('LLM_API_KEY')
    if not key:
        print('LLM_API_KEY is not set', file=sys.stderr)
        return 1
    import openai
    client = openai.OpenAI(api_key=key, base_url=args.base_url)
    for where, _, sentences in todo:
        replies = ask(client, args.model, system, sentences)
        answered = {int(p['sentence']): p for p in replies
                    if str(p.get('sentence', '')).isdigit()}
        checked = keep_sparse([check_plan(s, answered.get(i + 1, {}), intents)
                               for i, s in enumerate(sentences)])
        for sentence, plan in zip(sentences, checked):
            if sentence in plans and not args.replan:
                continue
            plans[sentence] = dict(plan or {'intent': None}, source=where)
        print(f'planned {where}', file=sys.stderr)
    write_plans(args.out, plans, args.model)

    # What changes against the keyword lists
    rows = []
    for sentence, plan in plans.items():
        match = keyword_match(sentence, groups)
        rows.append((match[0] if match else '-', plan.get('intent') or '-',
                     plan.get('trigger', ''), sentence))
    same = sum(1 for k, p, _, _ in rows if (k == '-') == (p == '-'))
    print(f'{len(rows)} sentences: keywords gesture on '
          f'{sum(1 for r in rows if r[0] != "-")}, planner on '
          f'{sum(1 for r in rows if r[1] != "-")}; agree on gesture/no gesture for {same}')
    for keyword, intent, trigger, sentence in rows:
        print(f'{keyword:>10} | {intent:<13} | {trigger:<18} | {sentence[:90]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
