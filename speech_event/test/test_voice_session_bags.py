#!/usr/bin/env python3
"""
Bag-replay test for speech_event's voice activity detector on robot recordings.

Replays the two voice activity sessions recorded on Pepper with
tools/record_voice_session.py through tools/evaluate_voice_activity.py, which
runs the node's own code (front end, echo canceller, Silero, VoiceTracker) with
the settings in config/speech_event_configuration.yaml. In each session Pepper
reads tour texts while a person interrupts at 1 m and 1.5 m, looks away,
answers with a backchannel ("Mm-hmm.") or stays quiet. Per session:

  interruptions  loud_1m, normal_1_5m and look_away trials heard while Pepper
                 was still speaking, at least as many as listed below
  false stops    onsets while Pepper speaks that no trial explains, at most
  backchannels   "Mm-hmm." trials that would stop Pepper, at most

The limits are what the configuration achieved when the test was written, so a
change that hears fewer interruptions or stops Pepper more often fails here.

The bags are in https://huggingface.co/cssr4africa/dec_unit_test_data_files
(speech_event_test/), which scripts/fetch_test_bags.sh downloads into
~/ros2_ws/bags/cssr4africa/speech_event (override with PEPPER4DEC_TEST_BAGS).
The test skips when the bags, the git-ignored Silero model
(scripts/fetch_models.sh) or onnxruntime are missing; onnxruntime is in the
sound venv, not the system Python, so run it there (about a minute a bag):

    source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
    ~/ros2_ws/.venvs/sound/bin/python3 -m pytest -p no:launch_testing -p no:launch_ros \
        ~/ros2_ws/src/pepper4dec/speech_event/test/test_voice_session_bags.py

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Date: December 27, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
"""

import contextlib
import importlib.util
import io
import os
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.dirname(HERE)
TOOL = os.path.join(PACKAGE, 'tools', 'evaluate_voice_activity.py')
BAG_ROOT = os.path.join(
    os.environ.get('PEPPER4DEC_TEST_BAGS',
                   os.path.expanduser('~/ros2_ws/bags/cssr4africa')),
    'speech_event')
INTERRUPTIONS = ('loud_1m', 'normal_1_5m', 'look_away')

# bag: (interruptions heard over Pepper at least, of; false stops at most;
#       backchannels that stop Pepper at most)
SESSIONS = {
    'voice_activity_1': (9, 10, 0, 0),
    'voice_activity_2': (10, 10, 1, 1),
}


def load_tool():
    """Import evaluate_voice_activity.py, or skip when its runtimes are missing."""
    ort = pytest.importorskip('onnxruntime', reason='onnxruntime is in the sound venv')
    if not hasattr(ort, 'SessionOptions'):
        # other tests of this session put a stand-in onnxruntime in sys.modules
        pytest.skip('onnxruntime is a stand-in here; run in the sound venv')
    pytest.importorskip('rosbag2_py', reason='source ROS 2')
    spec = importlib.util.spec_from_file_location('evaluate_voice_activity', TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    if not os.path.isfile(tool.SILERO):
        pytest.skip(f'{tool.SILERO} missing: run scripts/fetch_models.sh')
    return tool


@pytest.mark.parametrize('name', sorted(SESSIONS))
def test_voice_session(name):
    bag = os.path.join(BAG_ROOT, name)
    if not os.path.isfile(os.path.join(bag, 'metadata.yaml')):
        pytest.skip(f'{bag} missing: run scripts/fetch_test_bags.sh')
    tool = load_tool()
    params = tool.load_parameters(tool.CONFIG, [])
    vad = tool.voice_vad(lambda: tool.OnnxWrapper(tool.SILERO, force_onnx_cpu=True),
                         float(params['voice_vad_reset_s']))
    rep = tool.replay(bag, params, vad)
    args = types.SimpleNamespace(bag=bag, labels=None, window_s=4.0, sweep=False)
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        out = tool.report(rep, params, args)

    trials = out['trials']
    asked = [t for t in trials if t['kind'] in INTERRUPTIONS]
    heard = [t for t in asked if t.get('caught') and t.get('pepper_heard')]
    backchannels = [t for t in trials if t['kind'] == 'backchannel' and t.get('caught')]
    least, total, false_stops, stopped = SESSIONS[name]
    report = printed.getvalue()

    assert len(asked) == total, report
    assert len(heard) >= least, report
    assert len(out['false_stops']) <= false_stops, report
    assert len(backchannels) <= stopped, report
