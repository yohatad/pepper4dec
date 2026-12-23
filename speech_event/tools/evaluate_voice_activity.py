#!/usr/bin/env python3
r"""evaluate_voice_activity.py BAG [options]

Replay a recording from the robot through speech_event's voice activity
detector (someone other than Pepper speaking, Pepper's own voice cancelled)
and report how well it heard people while Pepper spoke.

The bag needs
    /audio                           Pepper's four microphones (AudioBuffer)
    /text_to_speech/reference_audio  what text_to_speech streamed to Pepper
and may have
    /face_detection/data             mutual gaze, for "addressed"
    /voice_session/prompt            record_voice_session.py's trials and prompts
    /speech_event/voice_activity     what speech_event decided live (compared)

It runs the node's own code (VoiceTracker, the front end, Silero) with the
node's settings from the configuration file (--set to change one). Chunks
of Pepper's speech are placed by their header stamps as in the node, or,
without stamps, by when the bag received them.

Report:
    echo         the delay found, and how much of Pepper's voice the
                 canceller removed (median and 10th percentile, per minute)
    trials       with prompts, one line per trial: whether the speech was
                 caught, how long after the prompt, whether Pepper was still
                 speaking, addressed or not, and false stops in the trial
    totals       caught per kind of trial; false stops (onsets while Pepper
                 speaks that no prompt or label explains) per minute of
                 Pepper's speech
    --labels     the same against hand-marked speech (any bag, e.g. a tour)
    --sweep      caught and false stops for other echo_speech_threshold,
                 echo_margin_db and echo_min_reduction_db, by replaying the
                 decisions on this run's frames. Approximate: the canceller
                 only learns while nobody speaks, so its output depends a
                 little on the decisions.

Run it in the sound venv (numpy, scipy, onnxruntime, faster_whisper), ROS
sourced:

    source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
    ~/ros2_ws/.venvs/sound/bin/python3 \
        ~/ros2_ws/src/pepper4dec/speech_event/tools/evaluate_voice_activity.py \
        ~/ros2_ws/bags/voice_session_<date> --sweep

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: December 22, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import argparse
import json
import math
import os
import sys

import numpy as np
from scipy.signal import resample_poly
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.dirname(HERE)
sys.path.insert(0, PACKAGE)
from speech_event.speech_event_echo import SpeakingState, SpeechRule  # noqa: E402
from speech_event.speech_event_front_end import FrontEnd  # noqa: E402
from speech_event.speech_event_voice import (  # noqa: E402
    ACTIVITY_PARAMETERS, activity_settings, first_channel, stamp_seconds, VoiceTracker)

CONFIG = os.path.join(PACKAGE, 'config', 'speech_event_configuration.yaml')
SILERO = os.path.join(PACKAGE, 'models', 'silero_vad.onnx')
PROMPT_TOPIC = '/voice_session/prompt'
LIVE_TOPIC = '/speech_event/voice_activity'

# The node's defaults for what the tool reads from the configuration
NODE_DEFAULTS = dict(
    microphone_topic='/audio', front_end_enabled=True, beamformer='superdirective',
    look_azimuth_deg=0.0, min_white_noise_gain_db=-10.0, postfilter_enabled=False,
    postfilter_gain_floor_db=-12.0, hum_removal_enabled=True, hum_highpass_hz=70.0,
    hum_max_frequency_hz=7500.0, hum_min_prominence_db=10.0, hum_notch_bandwidth_hz=4.0,
    hum_max_lines=20, hum_frequencies_hz='', audio_gap_timeout_s=1.0,
    reference_audio_topic='/text_to_speech/reference_audio',
    gaze_topic='/face_detection/data', gaze_window_s=1.5, gaze_required=True,
    **ACTIVITY_PARAMETERS)

# Trials of record_voice_session.py: what a good detector does with them
SHOULD_STOP = {'loud_1m': True, 'normal_1_5m': True, 'look_away': True,
               'pepper_silent': True, 'backchannel': False, 'quiet': None}


# ── Input ────────────────────────────────────────────────────────────────────

def load_parameters(path, overrides):
    """The speech_recognition parameters from *path*, then --set NAME=VALUE overrides."""
    params = dict(NODE_DEFAULTS)
    with open(path) as f:
        params.update(yaml.safe_load(f)['speech_recognition']['ros__parameters'])
    for item in overrides:
        name, _, value = item.partition('=')
        if name not in params:
            raise SystemExit(f'--set {item}: no parameter {name!r}')
        params[name] = yaml.safe_load(value)
    return params


def build_front_end(params):
    """The node's front end from its parameters, or None when it is off."""
    if not params['front_end_enabled']:
        return None
    hum = None
    if params['hum_removal_enabled']:
        fixed = str(params['hum_frequencies_hz']).strip()
        hum = dict(highpass_hz=float(params['hum_highpass_hz']),
                   max_frequency_hz=float(params['hum_max_frequency_hz']),
                   min_prominence_db=float(params['hum_min_prominence_db']),
                   bandwidth_hz=float(params['hum_notch_bandwidth_hz']),
                   max_lines=int(params['hum_max_lines']),
                   fixed_frequencies=([float(f) for f in fixed.split(',') if f.strip()]
                                      if fixed else None))
    floor = (float(params['postfilter_gain_floor_db']) if params['postfilter_enabled']
             else None)
    return FrontEnd(params['beamformer'], float(params['look_azimuth_deg']),
                    float(params['min_white_noise_gain_db']), floor, hum)


def read_bag(path, topics):
    """Yield (topic, message, receive time in s) for *topics*, in recording order."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    with open(os.path.join(folder, 'metadata.yaml')) as f:
        storage = yaml.safe_load(f)['rosbag2_bagfile_information']['storage_identifier']
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=folder, storage_id=storage),
                rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    wanted = [t for t in topics if t in types]
    reader.set_filter(rosbag2_py.StorageFilter(topics=wanted))
    classes = {t: get_message(types[t]) for t in wanted}
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        yield topic, deserialize_message(data, classes[topic]), stamp * 1e-9


def front_left(msg):
    """The front-left microphone at 16 kHz, as the node uses it without the front end."""
    from naoqi_bridge_msgs.msg import AudioBuffer
    channel_map = list(msg.channel_map)
    data = np.asarray(msg.data, dtype=np.int16)
    if not channel_map or data.size < len(channel_map):
        return None
    frames = data[:data.size - data.size % len(channel_map)].reshape(-1, len(channel_map))
    front = AudioBuffer.CHANNEL_FRONT_LEFT
    column = channel_map.index(front) if front in channel_map else 0
    rate = int(msg.frequency)
    g = math.gcd(rate, 16000)
    return resample_poly(frames[:, column] / 32767.0, 16000 // g, rate // g).astype(np.float32)


# ── Replay ───────────────────────────────────────────────────────────────────

class Replay:
    """Everything the detector did over one bag."""

    def __init__(self):
        """Start empty."""
        self.mic = []           # (receive time, samples so far, speaking, addressed, heard)
        self.delays = []        # (time, delay s) whenever it changes
        self.prompts = []       # (time, dict)
        self.live = []          # (time, bool)
        self.gazes = []         # receive times with mutual gaze
        self.chunks = 0
        self.frames = []
        self.start = None
        self.gaps = 0


def replay(bag, params, vad):
    """Run the detector over *bag* as speech_recognition would; return a Replay."""
    front_end = build_front_end(params)
    tracker = VoiceTracker(vad, activity_settings(params), float(params['gaze_window_s']),
                           bool(params['gaze_required']),
                           hum=front_end.hum if front_end is not None else None, record=True)
    mic_topic = params['microphone_topic']
    ref_topic = params['reference_audio_topic']
    gaze_topic = params['gaze_topic']
    gap = float(params['audio_gap_timeout_s'])
    out = Replay()
    last_mic = None
    for topic, msg, t in read_bag(bag, [mic_topic, ref_topic, gaze_topic, PROMPT_TOPIC,
                                        LIVE_TOPIC]):
        if out.start is None:
            out.start = t
        if topic == mic_topic:
            if last_mic is not None and gap > 0 and t - last_mic > gap:
                tracker.reset()         # the node's audio-gap watchdog
                out.gaps += 1
            last_mic = t
            beam, lines = None, []
            if front_end is not None and front_end.process(
                    msg.data, msg.channel_map, int(msg.frequency)) is not None:
                beam, lines = front_end.beam(), front_end.hum_frequencies()
            if beam is None:
                beam = front_left(msg)
                if beam is None:
                    continue
            state, addressed = tracker.microphone(beam, lines, t, stamp_seconds(msg.header))
            out.mic.append((t, tracker.activity.count, state.speaking, addressed,
                            state.pepper_heard))
            if not out.delays or out.delays[-1][1] != state.delay_s:
                out.delays.append((t, state.delay_s))
        elif topic == ref_topic:
            chunk = first_channel(msg)
            if chunk is not None:
                tracker.reference(chunk[0], chunk[1], t, stamp_seconds(msg.header))
                out.chunks += 1
        elif topic == gaze_topic:
            if any(msg.mutual_gaze):
                tracker.gaze(t)
                out.gazes.append(t)
        elif topic == PROMPT_TOPIC:
            try:
                out.prompts.append((t, json.loads(msg.data)))
            except ValueError:
                pass
        elif topic == LIVE_TOPIC:
            out.live.append((t, bool(msg.data)))
    out.frames = tracker.activity.frames
    return out


# ── Scoring ──────────────────────────────────────────────────────────────────

def frame_times(rep):
    """Receive time of each frame's start, interpolated between microphone messages."""
    counts = np.array([m[1] for m in rep.mic], float)
    times = np.array([m[0] for m in rep.mic], float)
    starts = np.array([f.start for f in rep.frames], float)
    return np.interp(starts, counts, times)


def decide(frames, rule, min_frames, hangover_frames):
    """The speaking decision on recorded frames with another rule (for the sweep)."""
    state = SpeakingState(min_frames, hangover_frames)
    out = np.zeros(len(frames), bool)
    for i, f in enumerate(frames):
        out[i] = state.update(rule(f, state.speaking))
    return out


def onsets(speaking):
    """Indices where speaking turns on."""
    s = np.asarray(speaking, bool)
    return np.flatnonzero(s & ~np.concatenate([[False], s[:-1]]))


def trials_from_prompts(prompts, window_s):
    """Trials from the session's prompts: dicts with start, end, kind and the speech window."""
    trials = {}
    for t, p in prompts:
        k = p.get('trial')
        if k is None:
            continue
        trial = trials.setdefault(k, dict(trial=k, kind=p.get('kind', '?'), start=t, end=None,
                                          prompt=None, say=p.get('say')))
        if p.get('event') == 'start':
            trial.update(start=t, kind=p.get('kind', trial['kind']), say=p.get('say'))
        elif p.get('event') == 'speak':
            trial['prompt'] = t
        elif p.get('event') == 'end':
            trial['end'] = t
    out = []
    for trial in sorted(trials.values(), key=lambda x: x['start']):
        if trial['end'] is None:
            trial['end'] = trial['start'] + 60.0
        if trial['prompt'] is not None:
            trial['window'] = (trial['prompt'] - 0.5, trial['prompt'] + window_s)
        out.append(trial)
    return out


def read_labels(path, start):
    """Hand-marked speech: lines 'start_s end_s [note]', seconds from the bag's start."""
    out = []
    with open(path) as f:
        for line in f:
            parts = line.split('#')[0].split()
            if len(parts) >= 2:
                a, b = float(parts[0]) + start, float(parts[1]) + start
                out.append(dict(kind='label', note=' '.join(parts[2:]), start=a, end=b,
                                window=(a - 0.3, b)))
    return out


def score(t, heard, speaking, windows, frame_s):
    """Caught windows and unexplained onsets.

    windows: dicts with 'window' (t0, t1) where speech is expected.
    Returns dict: per window the first onset in it (or None); false stops
    (onsets while Pepper is heard, outside every window) and other onsets
    (Pepper silent, outside every window); Pepper's speaking time.
    """
    on = onsets(speaking)
    explained = set()
    caught = []
    for w in windows:
        if 'window' not in w:
            caught.append(None)
            continue
        a, b = w['window']
        hits = [i for i in on if a <= t[i] <= b]
        explained.update(hits)
        caught.append(hits[0] if hits else None)
    false = [i for i in on if i not in explained and heard[i]]
    other = [i for i in on if i not in explained and not heard[i]]
    return dict(caught=caught, false=false, other=other,
                pepper_s=float(np.sum(heard)) * frame_s)


def echo_summary(rep, t, frame_s, min_reduction_db):
    """Delay and how much of Pepper's voice was removed, from the frames."""
    f = rep.frames
    heard = np.array([x.pepper_heard for x in f], bool)
    allowed = np.array([x.allowed and x.reduction_db >= min_reduction_db for x in f], bool)
    speech = np.array([x.speech for x in f], bool)
    mic = np.array([x.mic_db for x in f])
    res = np.array([x.residual_db for x in f])
    echo = np.array([x.echo_db for x in f])
    floor = np.percentile(mic[~heard], 20) if np.any(~heard) else -90.0
    # Pepper alone, its echo clearly above the floor
    use = heard & ~speech & (echo > floor + 6.0)
    reduction = mic[use] - res[use]
    minutes = []
    if np.any(use):
        for m in range(int((t[use][-1] - rep.start) // 60.0) + 1):
            sel = use & (t >= rep.start + 60.0 * m) & (t < rep.start + 60.0 * (m + 1))
            if np.sum(sel) >= 20:
                minutes.append((m, float(np.median(mic[sel] - res[sel])), int(np.sum(sel))))
    return dict(
        delays=[(round(a - rep.start, 2), round(d, 4)) for a, d in rep.delays],
        pepper_s=float(np.sum(heard)) * frame_s,
        allowed_fraction=float(np.mean(allowed[heard])) if np.any(heard) else float('nan'),
        reduction_median_db=float(np.median(reduction)) if reduction.size else float('nan'),
        reduction_p10_db=(float(np.percentile(reduction, 10)) if reduction.size
                          else float('nan')),
        reduction_by_minute=minutes, floor_db=float(floor))


def addressed_during(rep, a, b):
    """Whether /speech_event/addressed was true at some point in [a, b]."""
    return any(m[3] for m in rep.mic if a <= m[0] <= b)


def live_agreement(rep):
    """Fraction of live /speech_event/voice_activity messages the replay agrees with."""
    if not rep.live or not rep.mic:
        return None
    times = np.array([m[0] for m in rep.mic])
    speaking = np.array([m[2] for m in rep.mic], bool)
    # The state after the last microphone message before each live one
    idx = np.clip(np.searchsorted(times, [t for t, _ in rep.live], side='right') - 1,
                  0, len(times) - 1)
    agree = np.mean([speaking[i] == v for i, (_, v) in zip(idx, rep.live)])
    live_on = int(np.sum(np.diff(np.array([v for _, v in rep.live], int)) == 1))
    return float(agree), live_on


# ── Report ───────────────────────────────────────────────────────────────────

def report(rep, params, args):
    """Print the report; return everything as a dict."""
    frame_s = 512 / 16000.0
    t = frame_times(rep)
    heard = np.array([f.pepper_heard for f in rep.frames], bool)
    speaking = np.array([f.speaking for f in rep.frames], bool)
    out = dict(bag=args.bag, settings={k: params[k] for k in ACTIVITY_PARAMETERS},
               minutes=(rep.mic[-1][0] - rep.start) / 60.0, reference_chunks=rep.chunks,
               gaze_messages=len(rep.gazes), audio_gaps=rep.gaps)
    print(f"\n{args.bag}: {out['minutes']:.1f} min of microphone audio, "
          f"{rep.chunks} chunks of Pepper's speech, {len(rep.gazes)} mutual-gaze messages"
          + (f", {rep.gaps} audio gaps" if rep.gaps else ''))
    if not rep.chunks:
        print("  No /text_to_speech/reference_audio: Pepper's voice is not cancelled "
              "(text_to_speech engine kokoro_pepper or elevenlabs_pepper, stream).")

    e = echo_summary(rep, t, frame_s, float(params['echo_min_reduction_db']))
    out['echo'] = e
    print('\n== Echo')
    print('  delay (s from bag start -> s): ' + ', '.join(
        f'{a:.1f} -> {d:.3f}' for a, d in e['delays'][:12])
        + (' ...' if len(e['delays']) > 12 else ''))
    print(f"  Pepper heard {e['pepper_s']:.0f} s; decisions allowed in "
          f"{100 * e['allowed_fraction']:.0f} % of it")
    if rep.chunks and len(e['delays']) <= 1:
        print("  Pepper's voice was never found in the microphones (no delay measured): was "
              "it audible? Nothing is decided while Pepper speaks.")
    else:
        print(f"  Pepper's voice removed: median {e['reduction_median_db']:.1f} dB, "
              f"10th percentile {e['reduction_p10_db']:.1f} dB")
    if e['reduction_by_minute']:
        print('  by minute: ' + ', '.join(f'{m}: {r:.1f}' for m, r, _ in
                                          e['reduction_by_minute']))

    windows = []
    trials = trials_from_prompts(rep.prompts, args.window_s)
    if trials:
        windows += trials
    if args.labels:
        windows += read_labels(args.labels, rep.start)
    s = score(t, heard, speaking, windows, frame_s)
    out['false_stops'] = [round(float(t[i] - rep.start), 2) for i in s['false']]
    out['other_onsets'] = [round(float(t[i] - rep.start), 2) for i in s['other']]

    if trials:
        print('\n== Trials (times from the prompt to "someone is speaking")')
        rows = []
        for w, hit in zip(windows, s['caught']):
            if w['kind'] == 'label':
                continue
            row = dict(trial=w['trial'], kind=w['kind'], start=round(w['start'] - rep.start, 1))
            in_trial = [i for i in s['false'] if w['start'] <= t[i] <= w['end']]
            row['false_stops'] = len(in_trial)
            if 'window' in w:
                row['caught'] = hit is not None
                if hit is not None:
                    row['latency_s'] = round(float(t[hit] - w['prompt']), 2)
                    row['pepper_heard'] = bool(heard[hit])
                    row['addressed'] = addressed_during(rep, t[hit], t[hit] + 3.0)
            rows.append(row)
            what = ('-' if 'window' not in w else
                    'caught %.2f s%s%s' % (row['latency_s'],
                                           ' over Pepper' if row['pepper_heard'] else
                                           ' (Pepper done)',
                                           ', addressed' if row['addressed'] else '')
                    if row['caught'] else 'missed')
            print(f"  {row['trial']:>3} {row['kind']:<14} at {row['start']:7.1f} s  "
                  f"{what:<38} false stops {row['false_stops']}")
        out['trials'] = rows
        print('\n== Totals by kind')
        for kind in sorted({r['kind'] for r in rows}):
            rs = [r for r in rows if r['kind'] == kind]
            prompted = [r for r in rs if 'caught' in r]
            line = f'  {kind:<14} {len(rs)} trials'
            if prompted:
                c = [r for r in prompted if r['caught']]
                over = [r for r in c if r.get('pepper_heard')]
                line += (f', stopped {len(c)}/{len(prompted)}'
                         f' ({len(over)} over Pepper)')
                if c:
                    line += f", median {np.median([r['latency_s'] for r in c]):.2f} s"
                    line += f", addressed {sum(r['addressed'] for r in c)}/{len(c)}"
                want = SHOULD_STOP.get(kind)
                if want is False:
                    line += '  (should not stop)'
            line += f", false stops {sum(r['false_stops'] for r in rs)}"
            print(line)
    if args.labels:
        lab = [(w, h) for w, h in zip(windows, s['caught']) if w['kind'] == 'label']
        c = [h for _, h in lab if h is not None]
        print(f'\n== Labels: caught {len(c)}/{len(lab)}, '
              f'{sum(bool(heard[h]) for h in c)} of them over Pepper')
        out['labels_caught'] = [h is not None for _, h in lab]
    per_min = len(s['false']) / max(s['pepper_s'] / 60.0, 1e-9)
    print(f"\n== False stops: {len(s['false'])} onsets while Pepper spoke that no "
          f"{'prompt or label' if windows else 'prompt'} explains, "
          f"{per_min:.2f} per minute of Pepper's speech")
    if s['false']:
        print('   at (s from bag start): ' + ', '.join(
            f'{x:.1f}' for x in out['false_stops'][:20]))
    if s['other']:
        print(f"   {len(s['other'])} other onsets with Pepper silent, unexplained: "
              + ', '.join(f'{x:.1f}' for x in out['other_onsets'][:20]))
    agreement = live_agreement(rep)
    if agreement is not None:
        out['live_agreement'] = agreement[0]
        print(f'   live /speech_event/voice_activity: replay agrees on '
              f'{100 * agreement[0]:.1f} % of messages; {agreement[1]} live onsets, '
              f'{len(onsets(speaking))} replayed')

    if args.sweep:
        out['sweep'] = sweep(rep, params, t, heard, windows, frame_s)
    return out


def sweep(rep, params, t, heard, windows, frame_s):
    """Caught and false stops for other thresholds, replayed on the recorded frames."""
    a = activity_settings(params)
    min_frames = int(round(a['min_speech_s'] * 16000 / 512))
    hangover = int(round(a['hangover_s'] * 16000 / 512))
    expected = [w for w in windows if 'window' in w and SHOULD_STOP.get(w['kind'], True)]
    print('\n== Sweep (approximate, see --help): stopped / expected, false stops per minute'
          ' (a stop on a backchannel counts as false)')
    rows = []
    margins = (-3.0, 0.0, 3.0, 6.0)
    heard_s = max(float(np.sum(heard)) * frame_s, 1e-9)
    print('  echo_speech_threshold  ' + ''.join(f'margin {m:+.0f} dB    ' for m in margins))
    for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
        line = f'  {thr:<22.1f}'
        for margin in margins:
            rule = SpeechRule(a['speech_threshold'], a['neg_threshold'], thr, margin,
                              min_reduction_db=a['min_reduction_db'])
            sp = decide(rep.frames, rule, min_frames, hangover)
            s = score(t, heard, sp, expected, frame_s)
            caught = sum(h is not None for h in s['caught'])
            per_min = len(s['false']) / max(s['pepper_s'] / 60.0, 1e-9)
            rows.append(dict(echo_speech_threshold=thr, echo_margin_db=margin,
                             caught=caught, expected=len(expected), false=len(s['false']),
                             false_per_min=per_min))
            line += f'{caught:>3}/{len(expected):<3} {per_min:5.2f}/min  '
        print(line)
    print(f"\n  echo_min_reduction_db (echo_speech_threshold {a['echo_speech_threshold']}, "
          f"margin {a['echo_margin_db']:+.0f} dB): stopped / expected, false stops per minute, "
          "share of Pepper's speech with decisions")
    for floor in (0.0, 6.0, 9.0, 12.0, 15.0, 18.0):
        rule = SpeechRule(a['speech_threshold'], a['neg_threshold'], a['echo_speech_threshold'],
                          a['echo_margin_db'], min_reduction_db=floor)
        sp = decide(rep.frames, rule, min_frames, hangover)
        s = score(t, heard, sp, expected, frame_s)
        caught = sum(h is not None for h in s['caught'])
        share = sum(f.pepper_heard and f.allowed and f.reduction_db >= floor
                    for f in rep.frames) * frame_s / heard_s
        rows.append(dict(echo_min_reduction_db=floor, caught=caught, expected=len(expected),
                         false=len(s['false']), share=share))
        print(f'  {floor:4.0f} dB  {caught:>3}/{len(expected):<3} '
              f"{len(s['false']) / (s['pepper_s'] / 60.0 + 1e-9):5.2f}/min  "
              f'{100 * share:3.0f} %')
    return rows


def main():
    """Parse the arguments, replay the bag, report."""
    ap = argparse.ArgumentParser(description=__doc__.split('Author:')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag', help='rosbag2 folder (or a file in it)')
    ap.add_argument('--config', default=CONFIG, help='speech_event configuration (YAML)')
    ap.add_argument('--set', action='append', default=[], metavar='NAME=VALUE',
                    help='override a speech_recognition parameter, e.g. echo_margin_db=3')
    ap.add_argument('--labels', help="hand-marked speech: lines 'start_s end_s [note]'")
    ap.add_argument('--window-s', type=float, default=4.0,
                    help='speech counts as caught up to this long after its prompt')
    ap.add_argument('--sweep', action='store_true', help='also try other thresholds')
    ap.add_argument('--json', help='write all numbers here')
    args = ap.parse_args()

    params = load_parameters(args.config, args.set)
    from speech_event.speech_event_implementation import OnnxWrapper
    rep = replay(args.bag, params, OnnxWrapper(SILERO, force_onnx_cpu=True))
    if not rep.mic:
        raise SystemExit(f"No {params['microphone_topic']} in {args.bag}")
    out = report(rep, params, args)
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(out, f, indent=1, default=float)
        print(f'\nWrote {args.json}')


if __name__ == '__main__':
    main()
