#!/usr/bin/env python3
r"""evaluate_front_ends.py --wav-dir DIR [--manifest FILE] [options]

Measure whether a front end actually improves Pepper's microphone audio, by
signal measures and by speech recognition, on four-channel 48 kHz WAVs (as
speech_event_recorder writes them, or convert_cssr4africa_audio_bags.py
--wav-dir).

Two kinds of measurement:

  Recordings as they are (no reference exists, so blind measures):
    pause dB        level of the quietest 30 % of 100 ms frames (noise floor)
    speech dB       level of the loudest 20 % (speech)
    est. SNR        speech minus pause level, 300-3400 Hz (telephone band)
    hum dB          power within 2 Hz of the tonal lines of the input pauses

  With Pepper's own noise added (pauses of all the recordings, all four
  channels, joined with cross-fades), where the added noise is known:
    SNR gain        exact, speech-active frames, per band (below 300 Hz,
                    300-1000, 1000-3400, 3400-7800) and over 40-7800 Hz: the recording
                    and the added noise are pushed through the front end
                    separately with identical filters (the beamformer, the
                    high-pass and the notches are linear; notch frequencies
                    follow the mixture; the post-filter's gains are computed
                    on the mixture and applied to both parts, "shadow
                    filtering"), so the output's speech and noise parts are
                    known exactly. The recording's own noise counts as
                    "speech" here, which slightly under-credits hum removal.
    speech change   level change of the recording's part in speech frames,
                    300-3400 Hz: how much the front end cuts the talker
    WER             word error rate of faster-whisper (if installed) on the
                    manifest's segments, errors capped at each segment's
                    length so a hallucination counts as 100 %, not more

Run it in the sound venv (numpy, scipy, faster_whisper):

  ~/ros2_ws/.venvs/sound/bin/python3 speech_event/tools/evaluate_front_ends.py \
      --wav-dir ~/ros2_ws/bags/audio_eval/raw4ch

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: November 29, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import argparse
import json
import os
import re
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, welch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from speech_event import speech_event_front_end as dsp  # noqa: E402

FS = dsp.OUTPUT_RATE
BAND = (300.0, 3400.0)
# Pepper's noise is 64 % below 300 Hz and 34 % in 300-1000 Hz (the hum);
# consonants live in 1000-3400 Hz. One wide-band figure hides both.
BANDS = [('<300', 40.0, 300.0), ('300-1k', 300.0, 1000.0),
         ('1k-3.4k', 1000.0, 3400.0), ('3.4k-8k', 3400.0, 7800.0), ('all', 40.0, 7800.0)]

# name: (beamformer, hum removal, post-filter); None = speech_event today
FRONT_ENDS = {
    'today': None,
    'front_left': ('none', False, False),
    'hum_only': ('none', True, False),
    'delay_and_sum': ('delay_and_sum', False, False),
    'das+hum': ('delay_and_sum', True, False),
    'superdirective': ('superdirective', False, False),
    'superdir+hum': ('superdirective', True, False),
    'superdir+hum+postfilter': ('superdirective', True, True),
}

WORDS = {w: str(i) for i, w in enumerate(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen '
    'fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}


def normalise(text):
    """Lower-case words with numbers as digits; articles and unit spellings dropped."""
    t = text.lower()
    t = re.sub(r'(\d)\s*m\b', r'\1 meters', t)
    t = re.sub(r"[^a-z0-9.' ]", ' ', t)
    out = []
    for w in t.split():
        w = w.strip('.')
        w = WORDS.get(w, w)
        if w in ('a', 'the', ''):
            continue
        out.append('meters' if w in ('meter', 'm') else w)
    return out


def word_errors(ref, hyp):
    """Word-level edit distance, capped at the reference length."""
    r, h = normalise(ref), normalise(hyp)
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d.copy(), i
        for j in range(1, len(h) + 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
    return min(int(d[-1]), len(r)), len(r)


def level_db(x):
    return 10.0 * np.log10(np.mean(np.asarray(x, float) ** 2) + 1e-12)


def band_power(x):
    """Mean power of x in BAND, from a Welch spectrum."""
    if len(x) < 2048:
        return 1e-12
    f, p = welch(x, FS, nperseg=2048)
    return float(np.sum(p[(f >= BAND[0]) & (f <= BAND[1])])) + 1e-12


def bands_power(x):
    """Power of x in each of BANDS."""
    f, p = welch(x, FS, nperseg=2048)
    return np.array([p[(f >= lo) & (f < hi)].sum() + 1e-12 for _, lo, hi in BANDS])


def frames(x, size=1600):
    return x[:len(x) // size * size].reshape(-1, size)


class ComponentFrontEnd:
    """One front end, run on a recording's part and an added noise's part at once.

    process(s, n) returns (s_out, n_out). s_out + n_out is what the front end
    gives for the mixture s + n (checked in run()), so output SNR is exact.
    """

    def __init__(self, cfg, channel_map):
        self.cfg = cfg
        self.cm = list(channel_map)
        if cfg is None:
            return
        bf, hum, pf = cfg
        m = len(self.cm)
        self.dec = [dsp.Decimator(m), dsp.Decimator(m)]
        self.w_conj = np.conj(dsp.beamformer_weights(bf, self.cm))
        self.win = np.sqrt(np.hanning(dsp.N_FFT + 1)[:dsp.N_FFT])
        self.frame = [np.zeros((dsp.N_FFT, m)), np.zeros((dsp.N_FFT, m))]
        self.pend = [np.zeros((0, m)), np.zeros((0, m))]
        self.ola = [np.zeros(dsp.N_FFT), np.zeros(dsp.N_FFT)]
        self.pf = dsp.PostFilter() if pf else None
        if hum:
            self.hum_mix = dsp.HumRemover()
            self.hum = [dsp.HumRemover(fixed_frequencies=[]), dsp.HumRemover(fixed_frequencies=[])]
        else:
            self.hum_mix = None

    def _enhance(self, xs, xn):
        for k, x in enumerate((xs, xn)):
            self.pend[k] = np.concatenate([self.pend[k], x])
        hops = self.pend[0].shape[0] // dsp.HOP
        out = [np.empty(hops * dsp.HOP), np.empty(hops * dsp.HOP)]
        for i in range(hops):
            mono = []
            for k in range(2):
                self.frame[k] = np.concatenate(
                    [self.frame[k][dsp.HOP:], self.pend[k][i * dsp.HOP:(i + 1) * dsp.HOP]])
                spec = np.fft.rfft(self.frame[k] * self.win[:, None], axis=0)
                mono.append(np.sum(self.w_conj * spec, axis=1))
            if self.pf is not None:
                g = self.pf.gain(mono[0] + mono[1])
                mono = [g * mono[0], g * mono[1]]
            for k in range(2):
                self.ola[k] += np.fft.irfft(mono[k], dsp.N_FFT) * self.win
                out[k][i * dsp.HOP:(i + 1) * dsp.HOP] = self.ola[k][:dsp.HOP]
                self.ola[k] = np.concatenate([self.ola[k][dsp.HOP:], np.zeros(dsp.HOP)])
        for k in range(2):
            self.pend[k] = self.pend[k][hops * dsp.HOP:]
        return out

    def process(self, s, n):
        fl = self.cm.index(dsp.CHANNEL_FRONT_LEFT)
        if self.cfg is None:   # speech_event: front left, resample_poly per message
            return [resample_poly(b[:, fl], 1, 3) for b in (s, n)]
        ys, yn = self._enhance(self.dec[0].process(s), self.dec[1].process(n))
        if self.hum_mix is not None and ys.size:
            # Detection follows the mixture; both parts are filtered with the
            # mixture's notch set, switched at the same samples HumRemover
            # switches them.
            out, i = [[], []], 0
            while i < len(ys):
                n = min(len(ys) - i, self.hum_mix.samples_to_segment())
                for k, part in enumerate((ys, yn)):
                    out[k].append(self.hum[k].filter(part[i:i + n]))
                self.hum_mix.observe(ys[i:i + n] + yn[i:i + n])
                for h in self.hum:
                    if h.frequencies() != self.hum_mix.frequencies():
                        h.set_frequencies(self.hum_mix.frequencies())
                i += n
            ys, yn = np.concatenate(out[0]), np.concatenate(out[1])
        return [ys, yn]


def run(cfg, channel_map, s48, n48):
    """Front end over 4096-sample messages; returns (s_out, n_out), check included."""
    fe = ComponentFrontEnd(cfg, channel_map)
    outs = [[], []]
    for i in range(0, len(s48) - 4095, 4096):
        a, b = fe.process(s48[i:i + 4096], n48[i:i + 4096])
        outs[0].append(a)
        outs[1].append(b)
    s_out, n_out = np.concatenate(outs[0]), np.concatenate(outs[1])
    if cfg is not None and cfg[2] is False:
        # Linear front end: the parts must add up to the mixture's output.
        ref = dsp.FrontEnd(cfg[0], hum={} if cfg[1] else None)
        mix = np.concatenate([
            ref.process((s48[i:i + 4096] + n48[i:i + 4096]) / 32768.0, dsp.INPUT_RATE,
                        channel_map).astype(np.float64) * 32768.0
            for i in range(0, len(s48) - 4095, 4096)])
        err = np.max(np.abs(s_out + n_out - mix)) / (np.max(np.abs(mix)) + 1e-9)
        assert err < 1e-6, 'component split does not add up (%.2g)' % err
    lag = 0 if cfg is None else dsp.StreamingEnhancer.LATENCY + (dsp.Decimator.NUMTAPS - 1) // 6
    return s_out[lag:], n_out[lag:]


def noise_bed(recs, fl):
    """Quiet 100 ms frames of every recording, all channels, joined with 5 ms fades."""
    pieces = []
    for x in recs.values():
        fr = frames(x[:, fl], 4800)
        e = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)
        pieces += [x[i * 4800:(i + 1) * 4800] for i in np.where(e <= np.percentile(e, 30))[0]]
    fade = np.linspace(0, 1, 240)[:, None]
    bed = pieces[0]
    for p in pieces[1:]:
        bed = np.concatenate([bed[:-240], bed[-240:] * (1 - fade) + p[:240] * fade, p[240:]])
    return bed


def tonal_lines(x):
    """Tonal lines of a 16 kHz signal's quiet frames (as HumRemover finds them)."""
    h = dsp.HumRemover()
    for b in np.array_split(x, max(1, len(x) // 4096)):
        h.process(b)
    return h.frequencies()


def hum_power_db(x, lines):
    if not lines or len(x) < FS:
        return float('nan')
    f, p = welch(x, FS, nperseg=FS)
    return 10 * np.log10(sum(p[(f >= ln - 2) & (f <= ln + 2)].sum() for ln in lines) + 1e-12)


def transcribe_errors(model, y, segments, lag_s=0.0):
    errs = words = 0
    for seg in segments:
        a = y[int((seg['start']) * FS):int((seg['end']) * FS)].astype(np.float32) / 32768.0
        if a.size == 0:
            continue
        out, _ = model.transcribe(a, language='en', beam_size=5,
                                  condition_on_previous_text=False, vad_filter=False)
        e, n = word_errors(seg['text'], ' '.join(t.text for t in out))
        errs, words = errs + e, words + n
    return errs, words


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--wav-dir', required=True)
    ap.add_argument('--manifest', default=os.path.join(
        os.path.dirname(HERE), 'data', 'cssr4africa_sound_references.json'))
    ap.add_argument('--noise-gains', type=float, nargs='+', default=[0.0, 5.0, 10.0])
    ap.add_argument('--draws', type=int, default=6)
    ap.add_argument('--no-asr', action='store_true')
    ap.add_argument('--whisper-model', default='deepdml/faster-whisper-large-v3-turbo-ct2')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--json', default=None, help='write all numbers here')
    args = ap.parse_args()

    man = json.load(open(args.manifest))
    cm = man['channel_map']
    fl = cm.index(dsp.CHANNEL_FRONT_LEFT)
    recs, segs = {}, {}
    for r in man['recordings']:
        rate, x = wavfile.read(os.path.join(os.path.expanduser(args.wav_dir), r['wav']))
        assert rate == 48000 and x.ndim == 2 and x.shape[1] == len(cm), r['wav']
        recs[r['name']] = x.astype(np.float64)
        segs[r['name']] = r['segments']
    model = None
    if not args.no_asr:
        try:
            from faster_whisper import WhisperModel
            model = WhisperModel(args.whisper_model, device=args.device,
                                 compute_type='float16' if args.device == 'cuda' else 'int8')
        except ImportError:
            print('faster_whisper not installed: no word error rates')
    results = {'blind': {}, 'added_noise': {}}

    # 1. The recordings as they are.
    print('\n== Recordings as they are (blind measures; dB re 1 LSB)')
    print('%-15s %-24s %8s %9s %9s %8s %6s' % (
        'recording', 'front end', 'pause', 'speech', 'est. SNR', 'hum', 'WER'))
    for name, x in recs.items():
        zero = np.zeros_like(x)
        base = run(FRONT_ENDS['front_left'], cm, x, zero)[0]
        e = 10 * np.log10(np.mean(frames(base) ** 2, axis=1) + 1e-12)
        quiet, loud = e <= np.percentile(e, 30), e >= np.percentile(e, 80)
        lines = tonal_lines(np.concatenate(frames(base)[quiet]))
        for fe, cfg in FRONT_ENDS.items():
            y = run(cfg, cm, x, zero)[0]
            fy = frames(y)[:len(e)]
            pz, sp = np.concatenate(fy[quiet[:len(fy)]]), np.concatenate(fy[loud[:len(fy)]])
            snr = 10 * np.log10(band_power(sp) / band_power(pz))
            wer = float('nan')
            if model is not None:
                err, nw = transcribe_errors(model, y, segs[name])
                wer = 100.0 * err / nw
            row = dict(pause_db=level_db(pz), speech_db=level_db(sp), est_snr_db=snr,
                       hum_db=hum_power_db(pz, lines), wer=wer)
            results['blind'].setdefault(name, {})[fe] = row
            print('%-15s %-24s %8.1f %9.1f %9.1f %8.1f %6.1f' % (
                name, fe, row['pause_db'], row['speech_db'], snr, row['hum_db'], wer))

    # 2. With the robot's own noise added at each gain.
    bed = noise_bed(recs, fl)
    print('\n== With Pepper\'s own noise added (%.1f s of four-channel pauses), %d draws' % (
        len(bed) / 48000, args.draws))
    acc = {fe: {g: dict(si=[], so=[], sc=[], err=0, words=0) for g in args.noise_gains}
           for fe in FRONT_ENDS}
    for d in range(args.draws):
        rng = np.random.default_rng(100 + d)
        for name, x in recs.items():
            nz = bed[(rng.integers(0, len(bed)) + np.arange(len(x))) % len(bed)]
            ref_s = run(FRONT_ENDS['front_left'], cm, x, np.zeros_like(x))[0]
            act = 10 * np.log10(np.mean(frames(ref_s) ** 2, axis=1) + 1e-12)
            act = act >= np.percentile(act, 60)
            for g in args.noise_gains:
                n = nz * 10 ** (g / 20.0)
                s_in_all, n_in_all = run(None, cm, x, n)   # front-left, as today
                for fe, cfg in FRONT_ENDS.items():
                    s_out, n_out = run(cfg, cm, x, n)
                    k = min(len(s_out), len(ref_s), len(s_in_all)) // 1600 * 1600
                    a = act[:k // 1600]
                    s_f, n_f = frames(s_out[:k])[a], frames(n_out[:k])[a]
                    s_in, n_in = frames(s_in_all[:k])[a], frames(n_in_all[:k])[a]
                    b = acc[fe][g]
                    ps_i = bands_power(np.concatenate(s_in))
                    pn_i = bands_power(np.concatenate(n_in))
                    ps_o, pn_o = bands_power(np.concatenate(s_f)), bands_power(np.concatenate(n_f))
                    b['si'].append(10 * np.log10(ps_i / pn_i))
                    b['so'].append(10 * np.log10(ps_o / pn_o))
                    b['sc'].append(10 * np.log10(band_power(np.concatenate(s_f))
                                                 / band_power(np.concatenate(s_in))))
                    if model is not None:
                        err, nw = transcribe_errors(model, s_out + n_out, segs[name])
                        b['err'] += err
                        b['words'] += nw
    gains = args.noise_gains
    print('word error rate, %:')
    print('   %-24s %s' % ('front end', ''.join('%12s' % ('+%g dB' % g) for g in gains)))
    for fe in FRONT_ENDS:
        print('   %-24s %s' % (fe, ''.join(
            '%12.1f' % (100.0 * acc[fe][g]['err'] / acc[fe][g]['words']
                        if acc[fe][g]['words'] else float('nan')) for g in gains)))
    print('input SNR by band, speech frames (dB):')
    for g in gains:
        si = np.mean(acc['today'][g]['si'], axis=0)
        print('   +%-4g %s' % (g, '  '.join('%s %+5.1f' % (b[0], v) for b, v in zip(BANDS, si))))
    for g in gains:
        print('exact SNR gain by band at +%g dB (dB), and speech change 300-3400 Hz:' % g)
        print('   %-24s %s %9s' % ('', ''.join('%9s' % b[0] for b in BANDS), 'speech'))
        for fe in FRONT_ENDS:
            b = acc[fe][g]
            gain = np.mean(np.array(b['so']) - np.array(b['si']), axis=0)
            wer = 100.0 * b['err'] / b['words'] if b['words'] else float('nan')
            cells = ''.join('%+9.1f' % v for v in gain)
            print('   %-24s %s %+8.1f' % (fe, cells, np.mean(b['sc'])))
            results['added_noise'].setdefault(fe, {})['%g' % g] = dict(
                snr_in_db=dict(zip([x[0] for x in BANDS], np.mean(b['si'], axis=0).tolist())),
                snr_gain_db=dict(zip([x[0] for x in BANDS], gain.tolist())),
                speech_change_db=float(np.mean(b['sc'])), wer=wer)
    if args.json:
        json.dump(results, open(args.json, 'w'), indent=1)
        print('numbers written to', args.json)


if __name__ == '__main__':
    main()
