"""speech_event_front_end.py

Streaming signal processing for Pepper's four head microphones, the front end
of the speech_recognition node (FrontEnd, at the end of this file), and the
reading of naoqi_bridge_msgs/AudioBuffer messages (microphones, channel,
first_channel) for every node and tool of the package. No ROS dependency, so
it is unit-tested with synthetic signals and reused offline
(tools/evaluate_front_ends.py):

  1. Decimator: 48 kHz -> 16 kHz (the rate Silero VAD and Whisper use) with
     the FIR state carried across messages, so message boundaries leave no
     trace. Resampling each 4096-sample message on its own, as resample_poly
     does, treats every message as if it were surrounded by silence.
  2. StreamingEnhancer: a weighted-overlap-add STFT (512-point frames, 50 %
     overlap, square-root Hann) around a fixed beamformer, optionally followed
     by a single-channel post-filter.
  3. HumRemover: a 70 Hz high-pass and narrow notches at the stationary tonal
     lines (fans, mains) it finds in the beamformer output.

Beamformers (all fixed, so none of them needs a speech/noise decision):

  none            the front-left microphone alone, for A/B comparisons.
  delay_and_sum   align the four microphones on the look direction and average
                  (the default: uncorrelated noise at each microphone, most of
                  the robot's own noise, is averaged down by up to 6 dB).
  superdirective  MVDR against a diffuse (spherically isotropic) noise field,
                  distortionless toward the look direction, with the diagonal
                  loading chosen per frequency so the white-noise gain never
                  drops below `min_wng_db`. Pepper's microphones are 5.8-6.9 cm
                  apart, so without that bound the low frequencies would trade
                  a little directivity for a large amplification of microphone
                  self-noise. Even with the bound it amplified the robot's
                  low-frequency noise recorded on 2026-12-23, which is
                  uncorrelated between the microphones, and did worse than no
                  beam on it (deliverable D4.1).

Both delay_and_sum and superdirective pass a plane wave from the look
direction unchanged, so they cannot distort the talker the way a spectral
denoiser can; the post-filter can, which is why it ships disabled.

Fan and mains hum: in the CSSR4Africa recordings 70-82 % of the noise power
in speech pauses sits in narrow lines (50, 100, 150, 171, 250, 343, 448 Hz
and others, the same to 1 Hz in all three recordings). They are coherent
across the microphones but with inter-microphone lags no plane wave can
produce (2.1 ms across 6.9 cm), i.e. pickup inside the head, so no beam can
steer away from them; they need notches.

Post-filter: noise power tracked with the speech-presence-probability
estimator of Gerkmann and Hendriks (IEEE TASLP 20(4), 2012), and a
decision-directed Wiener gain (Ephraim and Malah, 1984) bounded below by a
gain floor.

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: November 29, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

from collections import deque

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, firwin, iirnotch, lfilter, sosfilt

SPEED_OF_SOUND = 343.0   # m/s
INPUT_RATE = 48000       # Hz, what naoqi_driver2 publishes
OUTPUT_RATE = 16000      # Hz, what Silero VAD and Whisper take
DECIMATION = INPUT_RATE // OUTPUT_RATE
N_FFT = 512              # 32 ms frames at 16 kHz
HOP = N_FFT // 2

# naoqi_bridge_msgs/AudioBuffer channel enums.
CHANNEL_FRONT_LEFT = 0
CHANNEL_FRONT_RIGHT = 2
CHANNEL_REAR_LEFT = 3
CHANNEL_REAR_RIGHT = 5

# Microphone positions in metres, in Pepper's head frame (x forward, y left,
# z up), keyed by AudioBuffer channel enum. Same values as
# speech_event_localization; the 5.8 cm front-rear spacing matches the
# 100-164 us front-rear lag measured in the CSSR4Africa sound_angle bag.
MIC_POSITIONS = {
    CHANNEL_FRONT_LEFT: (0.0313, 0.0343, 0.2066),
    CHANNEL_FRONT_RIGHT: (0.0313, -0.0343, 0.2066),
    CHANNEL_REAR_LEFT: (-0.0267, 0.0343, 0.2066),
    CHANNEL_REAR_RIGHT: (-0.0267, -0.0343, 0.2066),
}

BEAMFORMERS = ('none', 'delay_and_sum', 'superdirective')


def microphones(msg):
    """Return an AudioBuffer's channels: (float32 (n, channels) in +-1, rate, channel_map), or None.

    The one place a naoqi_bridge_msgs/AudioBuffer is unpacked: the int16
    samples are interleaved per frame, in channel_map order.
    """
    rate = int(msg.frequency)
    channel_map = list(msg.channel_map)
    data = np.asarray(msg.data, dtype=np.int16)
    if rate <= 0 or not channel_map or data.size < len(channel_map):
        return None
    frames = data[:data.size - data.size % len(channel_map)].reshape(-1, len(channel_map))
    return frames.astype(np.float32) / 32768.0, rate, channel_map


def channel(samples, channel_map, which, fallback=None):
    """Return the column of *samples* for AudioBuffer channel *which*.

    A channel the message lacks gives a copy of *fallback*, or zeros.
    """
    channel_map = list(channel_map)
    if which in channel_map:
        return samples[:, channel_map.index(which)]
    if fallback is not None:
        return np.copy(fallback)
    return np.zeros(len(samples), dtype=np.float32)


def first_channel(msg):
    """Return an AudioBuffer's first channel as (float32 samples, +-1, rate), or None if empty.

    For mono audio such as Pepper's speech on /text_to_speech/reference_audio,
    whose channel_map may be empty.
    """
    rate = int(msg.frequency)
    channels = max(1, len(msg.channel_map))
    data = np.asarray(msg.data, dtype=np.int16)
    if rate <= 0 or data.size < channels:
        return None
    samples = data[:data.size - data.size % channels].reshape(-1, channels)[:, 0]
    return samples.astype(np.float32) / 32768.0, rate


def stft_frequencies():
    """Return the centre frequency (Hz) of each of the N_FFT // 2 + 1 bins."""
    return np.fft.rfftfreq(N_FFT, d=1.0 / OUTPUT_RATE)


def array_positions(channel_map):
    """Return the (M, 3) microphone positions for an AudioBuffer channel_map.

    Args:
        channel_map (sequence of int): AudioBuffer channel enums, in order.

    Returns:
        np.ndarray: positions in metres, one row per channel.

    Raises:
        ValueError: a channel has no known position.
    """
    unknown = [c for c in channel_map if c not in MIC_POSITIONS]
    if unknown:
        raise ValueError('no microphone position for channel(s) %s' % unknown)
    return np.array([MIC_POSITIONS[c] for c in channel_map], dtype=np.float64)


def steering_vectors(positions, azimuth, freqs, elevation=0.0):
    """Return the (F, M) far-field steering vectors for one direction.

    A plane wave arriving from unit direction u reaches microphone m
    (p_m . u) / c earlier than the array origin, so its phase there, relative
    to the origin, is exp(+j 2 pi f (p_m . u) / c).

    Args:
        positions (np.ndarray): (M, 3) microphone positions, metres.
        azimuth (float): radians in the head frame, 0 = forward, positive =
            to the robot's left (REP 103).
        freqs (np.ndarray): (F,) frequencies, Hz.
        elevation (float): radians above the horizontal plane.

    Returns:
        np.ndarray: complex (F, M).
    """
    u = np.array([np.cos(elevation) * np.cos(azimuth),
                  np.cos(elevation) * np.sin(azimuth),
                  np.sin(elevation)])
    lead = positions @ u / SPEED_OF_SOUND
    return np.exp(2j * np.pi * freqs[:, None] * lead[None, :])


def diffuse_coherence(positions, freqs):
    """Return the (F, M, M) coherence of a spherically isotropic noise field.

    Gamma_mn(f) = sin(k d_mn) / (k d_mn), with k = 2 pi f / c.
    """
    d = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
    # np.sinc(x) = sin(pi x) / (pi x), so x = 2 f d / c.
    return np.sinc(2.0 * freqs[:, None, None] * d[None, :, :] / SPEED_OF_SOUND)


def white_noise_gain(weights, steering):
    """Return the per-bin white-noise gain |w^H d|^2 / (w^H w), linear."""
    num = np.abs(np.sum(np.conj(weights) * steering, axis=1)) ** 2
    den = np.sum(np.abs(weights) ** 2, axis=1)
    return num / np.maximum(den, 1e-20)


def _mvdr(gamma, d):
    """MVDR weights for one bin: Gamma^-1 d / (d^H Gamma^-1 d)."""
    g = np.linalg.solve(gamma, d)
    return g / np.vdot(d, g)


def superdirective_weights(positions, azimuth, freqs, min_wng_db):
    """Return (F, M) superdirective weights under a white-noise-gain bound.

    For each bin the diagonal loading mu is the smallest that keeps
    WNG >= min_wng_db; WNG rises monotonically with mu toward the
    delay-and-sum value of M, so a bisection over log10(mu) finds it.

    Args:
        positions (np.ndarray): (M, 3) microphone positions, metres.
        azimuth (float): look direction, radians (0 = forward).
        freqs (np.ndarray): (F,) frequencies, Hz.
        min_wng_db (float): lower bound on the white-noise gain, dB.
            0 dB = one microphone's self-noise; 10 log10(M) dB =
            delay-and-sum, the upper limit.

    Returns:
        np.ndarray: complex (F, M).
    """
    steer = steering_vectors(positions, azimuth, freqs)
    gamma = diffuse_coherence(positions, freqs)
    m = positions.shape[0]
    target = 10.0 ** (min_wng_db / 10.0)
    eye = np.eye(m)
    weights = np.empty_like(steer)
    for k in range(len(freqs)):
        d = steer[k]

        def wng(log_mu):
            w = _mvdr(gamma[k] + 10.0 ** log_mu * eye, d)
            return w, abs(np.vdot(w, d)) ** 2 / np.vdot(w, w).real

        w, g = wng(-8.0)
        if g < target:
            lo, hi = -8.0, 4.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if wng(mid)[1] < target:
                    lo = mid
                else:
                    hi = mid
            w, _ = wng(hi)
        weights[k] = w
    return weights


def beamformer_weights(method, channel_map, azimuth_deg=0.0, min_wng_db=-10.0):
    """Return (F, M) weights for one of BEAMFORMERS, applied as Y = w^H X.

    Args:
        method (str): 'none', 'delay_and_sum' or 'superdirective'.
        channel_map (sequence of int): AudioBuffer channel enums, in order.
        azimuth_deg (float): look direction, degrees (0 = forward, + = left).
        min_wng_db (float): white-noise-gain bound for 'superdirective'.

    Returns:
        np.ndarray: complex (F, M).

    Raises:
        ValueError: unknown method, or 'none' without a front-left channel.
    """
    freqs = stft_frequencies()
    channel_map = list(channel_map)
    if method == 'none':
        if CHANNEL_FRONT_LEFT not in channel_map:
            raise ValueError("beamformer 'none' needs a front-left channel")
        w = np.zeros((len(freqs), len(channel_map)), dtype=np.complex128)
        w[:, channel_map.index(CHANNEL_FRONT_LEFT)] = 1.0
        return w
    positions = array_positions(channel_map)
    azimuth = np.radians(azimuth_deg)
    if method == 'delay_and_sum':
        return steering_vectors(positions, azimuth, freqs) / len(channel_map)
    if method == 'superdirective':
        return superdirective_weights(positions, azimuth, freqs, min_wng_db)
    raise ValueError('unknown beamformer %r (expected one of %s)' % (method, BEAMFORMERS))


class Decimator:
    """Stateful 48 kHz -> 16 kHz decimation of C channels.

    A 193-tap linear-phase low-pass (cut-off 7.2 kHz) followed by keeping
    every third sample. The filter state and the sample phase carry across
    calls, so splitting the input into blocks of any size gives exactly the
    output of one call on the whole signal. Group delay: 96 input samples
    (2 ms).
    """

    NUMTAPS = 193

    def __init__(self, channels):
        """Create a decimator for `channels` interleaved channels."""
        self.taps = firwin(self.NUMTAPS, 7200.0, fs=INPUT_RATE)
        self.zi = np.zeros((self.NUMTAPS - 1, channels))
        self.phase = 0

    def process(self, x):
        """Decimate an (n, C) float block; return (k, C) at 16 kHz."""
        y, self.zi = lfilter(self.taps, 1.0, x, axis=0, zi=self.zi)
        idx = np.arange(self.phase, x.shape[0], DECIMATION)
        self.phase = (idx[-1] + DECIMATION - x.shape[0]) if idx.size else self.phase - x.shape[0]
        return y[idx]


class PostFilter:
    """Single-channel noise suppression on STFT frames (see module docstring).

    Args:
        gain_floor_db (float): lowest gain applied to any bin, dB (<= 0).
        xi_h1_db (float): a-priori SNR assumed when speech is present, dB.
        noise_smoothing (float): recursive smoothing of the noise power.
        dd_smoothing (float): decision-directed smoothing of the a-priori SNR.
    """

    def __init__(self, gain_floor_db=-12.0, xi_h1_db=15.0,
                 noise_smoothing=0.8, dd_smoothing=0.98):
        """Store the parameters; the noise estimate starts on the first frame."""
        self.floor = 10.0 ** (gain_floor_db / 20.0)
        self.xi_h1 = 10.0 ** (xi_h1_db / 10.0)
        self.a_noise = noise_smoothing
        self.a_dd = dd_smoothing
        self.noise = None

    def process(self, spec):
        """Return the gain-weighted copy of one (F,) complex frame."""
        return self.gain(spec) * spec

    def gain(self, spec):
        """Update the noise estimate with one (F,) frame; return its (F,) real gain.

        Separate from process() so an evaluation can apply the gain computed on
        a mixture to the mixture's speech and noise parts ("shadow filtering").
        """
        p = np.abs(spec) ** 2 + 1e-12
        if self.noise is None:
            self.noise = p.copy()
            self.spp_avg = np.zeros_like(p)
            self.clean_prev = np.zeros_like(p)
        # Speech presence probability, with the stagnation guard of the paper.
        post = p / self.noise
        spp = 1.0 / (1.0 + (1.0 + self.xi_h1) * np.exp(-post * self.xi_h1 / (1.0 + self.xi_h1)))
        self.spp_avg = 0.9 * self.spp_avg + 0.1 * spp
        spp = np.where(self.spp_avg > 0.99, np.minimum(spp, 0.99), spp)
        self.noise = self.a_noise * self.noise + (1.0 - self.a_noise) * (
            (1.0 - spp) * p + spp * self.noise)
        # Decision-directed Wiener gain.
        gamma = p / self.noise
        xi = (self.a_dd * self.clean_prev / self.noise
              + (1.0 - self.a_dd) * np.maximum(gamma - 1.0, 0.0))
        gain = np.maximum(xi / (1.0 + xi), self.floor)
        self.clean_prev = gain ** 2 * p
        return gain


class StreamingEnhancer:
    """Multichannel 16 kHz in, enhanced mono 16 kHz out, any block size.

    Weighted overlap-add with square-root Hann analysis and synthesis windows
    (their product, a periodic Hann, sums to one at 50 % overlap), so with the
    'none' beamformer and no post-filter the output is the front-left input
    delayed by LATENCY samples, exactly.

    Args:
        weights (np.ndarray): (F, M) beamformer weights, Y = w^H X.
        postfilter (PostFilter or None): applied to the beamformer output.
    """

    LATENCY = N_FFT - HOP   # 256 samples, 16 ms

    def __init__(self, weights, postfilter=None):
        """Set up the frame buffers for weights.shape[1] channels."""
        self.weights_conj = np.conj(weights)
        self.postfilter = postfilter
        self.window = np.sqrt(np.hanning(N_FFT + 1)[:N_FFT])
        self.frame = np.zeros((N_FFT, weights.shape[1]))
        self.pending = np.zeros((0, weights.shape[1]))
        self.overlap = np.zeros(N_FFT)

    def process(self, x):
        """Consume an (n, M) block; return the mono samples now complete."""
        self.pending = np.concatenate([self.pending, x], axis=0)
        hops = self.pending.shape[0] // HOP
        out = np.empty(hops * HOP)
        for i in range(hops):
            self.frame = np.concatenate([self.frame[HOP:], self.pending[i * HOP:(i + 1) * HOP]])
            spec = np.fft.rfft(self.frame * self.window[:, None], axis=0)
            mono = np.sum(self.weights_conj * spec, axis=1)
            if self.postfilter is not None:
                mono = self.postfilter.process(mono)
            self.overlap += np.fft.irfft(mono, N_FFT) * self.window
            out[i * HOP:(i + 1) * HOP] = self.overlap[:HOP]
            self.overlap = np.concatenate([self.overlap[HOP:], np.zeros(HOP)])
        self.pending = self.pending[hops * HOP:]
        return out


class HumRemover:
    """High-pass plus notches at the stationary tonal lines of a mono stream.

    Line detection: 1 s power spectra (1 Hz bins) of the input are kept for
    `history_s` seconds; every `update_s` seconds the median over them is
    compared with its own 51 Hz running median, and local peaks at least
    `min_prominence_db` above it become notch frequencies. Speech harmonics
    move from second to second, so the median drops them; fan and mains lines
    do not move, so it keeps them. Detection reads the unfiltered input, so a
    notched line stays detected. A line that persists keeps its filter state
    across updates; a new one starts from rest. A new set of notches takes
    effect at the sample where the 1 s segment that triggered it ends, so the
    output does not depend on how the input is split into blocks.

    Args:
        highpass_hz (float): 2nd-order Butterworth high-pass corner; 0 = none.
        max_frequency_hz (float): highest line frequency notched.
        min_prominence_db (float): how far above the local floor a line must be.
        bandwidth_hz (float): -3 dB width of each notch.
        max_lines (int): at most this many notches, the most prominent first.
        history_s (int): seconds of spectra the median is taken over.
        update_s (int): seconds between line searches.
        fixed_frequencies (sequence of float or None): notch exactly these
            frequencies and do no detection; set_frequencies() can change
            them later. None = detect.
    """

    SEGMENT = OUTPUT_RATE   # 1 s, 1 Hz bins

    def __init__(self, highpass_hz=70.0, max_frequency_hz=7500.0, min_prominence_db=10.0,
                 bandwidth_hz=4.0, max_lines=20, history_s=8, update_s=2,
                 fixed_frequencies=None):
        """Build the high-pass; notches come from detection or `fixed_frequencies`."""
        self.highpass_hz = float(highpass_hz)
        self.max_frequency_hz = float(max_frequency_hz)
        self.min_prominence_db = float(min_prominence_db)
        self.bandwidth_hz = float(bandwidth_hz)
        self.max_lines = int(max_lines)
        self.update_s = int(update_s)
        if self.highpass_hz > 0:
            self.hp_sos = butter(2, self.highpass_hz, 'highpass', fs=OUTPUT_RATE, output='sos')
        else:
            self.hp_sos = np.zeros((0, 6))
        self.hp_zi = np.zeros((self.hp_sos.shape[0], 2))
        self.lines = {}   # frequency -> [sos (1, 6), zi (1, 2)]
        self.spectra = deque(maxlen=int(history_s))
        self.window = np.hanning(self.SEGMENT)
        self.acc = np.zeros(0)
        self.since_update = 0
        self.fixed = fixed_frequencies is not None
        if self.fixed:
            self.set_frequencies(fixed_frequencies)

    def frequencies(self):
        """Return the notch frequencies now in use, Hz, ascending."""
        return sorted(self.lines)

    def _notch(self, freq):
        b, a = iirnotch(freq, freq / self.bandwidth_hz, fs=OUTPUT_RATE)
        return np.concatenate([b, a])[None, :]

    def set_frequencies(self, freqs):
        """Notch exactly `freqs` (Hz) from the next sample on.

        A line within 2 Hz of one already notched keeps that filter's state.
        """
        self._set_lines([float(f) for f in freqs])

    def _set_lines(self, freqs):
        old = self.lines
        self.lines = {}
        for f in freqs:
            near = [g for g in old if abs(g - f) <= 2.0]
            zi = old[near[0]][1] if near else np.zeros((1, 2))
            self.lines[f] = [self._notch(f), zi]

    def _detect(self):
        spec = np.median(np.array(self.spectra), axis=0)
        level = 10.0 * np.log10(spec + 1e-20)
        prominence = level - median_filter(level, size=51, mode='nearest')
        freqs = np.fft.rfftfreq(self.SEGMENT, 1.0 / OUTPUT_RATE)
        # From 40 Hz even under the high-pass corner: a 2nd-order high-pass at
        # 70 Hz takes only ~6 dB off the 50 Hz line, which stands 24-26 dB
        # above the floor in the CSSR4Africa recordings.
        lo = 40.0
        peak = np.r_[False, (prominence[1:-1] >= prominence[:-2])
                     & (prominence[1:-1] > prominence[2:]), False]
        cand = np.where(peak & (prominence >= self.min_prominence_db)
                        & (freqs >= lo) & (freqs <= self.max_frequency_hz))[0]
        chosen = []
        for k in cand[np.argsort(-prominence[cand])]:
            if all(abs(freqs[k] - freqs[j]) > self.bandwidth_hz for j in chosen):
                chosen.append(k)
            if len(chosen) == self.max_lines:
                break
        return [float(freqs[k]) for k in chosen]

    def samples_to_segment(self):
        """Samples until the current 1 s analysis segment is complete."""
        return self.SEGMENT - self.acc.size

    def observe(self, x):
        """Feed at most samples_to_segment() samples to the line detection.

        Completing a segment may change the notch set, which then applies to
        the next sample filtered.
        """
        self.acc = np.concatenate([self.acc, x])
        if self.acc.size < self.SEGMENT:
            return
        seg, self.acc = self.acc[:self.SEGMENT], self.acc[self.SEGMENT:]
        self.spectra.append(np.abs(np.fft.rfft(seg * self.window)) ** 2)
        self.since_update += 1
        if len(self.spectra) >= 4 and self.since_update >= self.update_s:
            self._set_lines(self._detect())
            self.since_update = 0

    def filter(self, x):
        """High-pass and notch x with the current notch set (no detection)."""
        y = x
        if self.hp_sos.shape[0]:
            y, self.hp_zi = sosfilt(self.hp_sos, y, zi=self.hp_zi)
        for f in sorted(self.lines):
            sos, zi = self.lines[f]
            y, self.lines[f][1] = sosfilt(sos, y, zi=zi)
        return y

    def process(self, x):
        """Filter one mono block at 16 kHz; return a block of the same length."""
        if self.fixed:
            return self.filter(x)
        out, i = [], 0
        while i < len(x):
            n = min(len(x) - i, self.samples_to_segment())
            out.append(self.filter(x[i:i + n]))
            self.observe(x[i:i + n])
            i += n
        return np.concatenate(out) if out else x


class FrontEnd:
    """The speech_recognition node's front end: four microphones in, 16 kHz mono out.

    Decimator, then StreamingEnhancer (beamformer and optional post-filter),
    then HumRemover on the mono output. The chain is built for the input's
    channel_map and rebuilt when it changes. process() returns None for input
    it cannot use (not 48 kHz, a channel that is not one of the four head
    microphones, or no front-left microphone for 'none'), so the caller can
    fall back to the front-left microphone resampled per message, as
    speech_event did before.

    Args:
        beamformer (str): one of BEAMFORMERS.
        azimuth_deg (float): look direction, degrees (0 = forward, + = left).
        min_wng_db (float): white-noise-gain bound for 'superdirective'.
        postfilter_floor_db (float or None): enables the post-filter.
        hum (dict or None): HumRemover keyword arguments; None disables it.
        logger: optional rclpy logger.
    """

    def __init__(self, beamformer='delay_and_sum', azimuth_deg=0.0, min_wng_db=-10.0,
                 postfilter_floor_db=None, hum=None, logger=None):
        """Store the settings; the chain is built on the first message."""
        if beamformer not in BEAMFORMERS:
            raise ValueError('beamformer must be one of %s, not %r' % (BEAMFORMERS, beamformer))
        self.beamformer = beamformer
        self.azimuth_deg = float(azimuth_deg)
        self.min_wng_db = float(min_wng_db)
        self.postfilter_floor_db = postfilter_floor_db
        self.hum = dict(hum) if hum is not None else None
        self.logger = logger
        self.decimator = self.enhancer = self.hum_remover = None
        self.channel_map = None
        self.unusable = None      # (channel_map, frequency) last refused, logged once

    def _log(self, level, msg):
        if self.logger is not None:
            getattr(self.logger, level)(msg)

    def _build(self, channel_map):
        """Build the chain for *channel_map*; ValueError if it cannot be beamformed."""
        weights = beamformer_weights(self.beamformer, channel_map, self.azimuth_deg,
                                     self.min_wng_db)
        postfilter = (PostFilter(gain_floor_db=self.postfilter_floor_db)
                      if self.postfilter_floor_db is not None else None)
        self.decimator = Decimator(len(channel_map))
        self.enhancer = StreamingEnhancer(weights, postfilter)
        self.hum_remover = HumRemover(**self.hum) if self.hum is not None else None
        self.channel_map = list(channel_map)

    def hum_frequencies(self):
        """Hum lines currently notched (Hz); [] without hum removal."""
        if self.enhancer is None or self.hum_remover is None:
            return []
        return self.hum_remover.frequencies()

    def _refuse(self, channel_map, rate, why):
        key = (tuple(channel_map), rate)
        if key != self.unusable:
            self._log('warning', 'front end: %s; this audio bypasses it' % why)
            self.unusable = key
        return None

    def process(self, samples, rate, channel_map):
        """Enhance one message's microphones: float (n, channels) in +-1 -> float32 mono, 16 kHz.

        The arguments are what microphones() returns. Returns None if this
        input cannot go through the front end.
        """
        channel_map = list(channel_map)
        if rate != INPUT_RATE or not channel_map:
            return self._refuse(channel_map, rate, 'input at %d Hz with channels %s; it needs '
                                '%d Hz' % (rate, channel_map, INPUT_RATE))
        if channel_map != self.channel_map:
            if self.channel_map is not None:
                self._log('warning', 'front end: channel_map changed to %s; restarting '
                          'the filters' % channel_map)
            try:
                self._build(channel_map)
            except ValueError as exc:
                self.decimator = self.enhancer = self.hum_remover = None
                self.channel_map = None
                return self._refuse(channel_map, rate, str(exc))
            self._log('info', 'front end: input channel_map %s' % self.channel_map)
        # The chain runs on the int16 scale, as it was tuned (exact: +-1 is int16 / 2**15).
        y = self.enhancer.process(self.decimator.process(
            np.asarray(samples, dtype=np.float64) * 32768.0))
        if self.hum_remover is not None and y.size:
            y = self.hum_remover.process(y)
        return (y / 32768.0).astype(np.float32)
