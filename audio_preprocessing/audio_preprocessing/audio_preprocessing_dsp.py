"""audio_preprocessing_dsp.py

Streaming signal processing for Pepper's four head microphones, with no ROS
dependency so it is unit-tested with synthetic signals and reused offline:

  1. Decimator: 48 kHz -> 16 kHz (the rate Silero VAD and Whisper use) with
     the FIR state carried across messages, so message boundaries leave no
     trace. Resampling each 4096-sample message on its own, as resample_poly
     does, treats every message as if it were surrounded by silence.
  2. StreamingEnhancer: a weighted-overlap-add STFT (512-point frames, 50 %
     overlap, square-root Hann) around a fixed beamformer, optionally followed
     by a single-channel post-filter.

Beamformers (all fixed, so none of them needs a speech/noise decision):

  none            the front-left microphone alone, for A/B comparisons.
  delay_and_sum   align the four microphones on the look direction and average.
  superdirective  MVDR against a diffuse (spherically isotropic) noise field,
                  distortionless toward the look direction, with the diagonal
                  loading chosen per frequency so the white-noise gain never
                  drops below `min_wng_db`. Pepper's microphones are 5.8-6.9 cm
                  apart, so without that bound the low frequencies would trade
                  a little directivity for a large amplification of microphone
                  self-noise.

Both delay_and_sum and superdirective pass a plane wave from the look
direction unchanged, so they cannot distort the talker the way a spectral
denoiser can; the post-filter can, which is why it ships disabled.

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

import numpy as np
from scipy.signal import firwin, lfilter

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
        return gain * spec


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


class Pipeline:
    """Decimator + StreamingEnhancer, for 48 kHz int16 frames from /audio.

    Args:
        channel_map (sequence of int): AudioBuffer channel enums of the input.
        beamformer (str): one of BEAMFORMERS.
        azimuth_deg (float): look direction, degrees (0 = forward, + = left).
        min_wng_db (float): white-noise-gain bound for 'superdirective'.
        postfilter (PostFilter or None): optional noise suppression.
    """

    def __init__(self, channel_map, beamformer='superdirective', azimuth_deg=0.0,
                 min_wng_db=-10.0, postfilter=None):
        """Build the weights once; they are fixed for the pipeline's life."""
        self.channel_map = list(channel_map)
        self.decimator = Decimator(len(self.channel_map))
        self.enhancer = StreamingEnhancer(
            beamformer_weights(beamformer, self.channel_map, azimuth_deg, min_wng_db),
            postfilter)

    def process(self, frames):
        """Map an (n, M) int16 or float block at 48 kHz to float mono at 16 kHz.

        Input and output are on the same scale (int16 in, int16-range float out).
        """
        x = np.asarray(frames, dtype=np.float64)
        return self.enhancer.process(self.decimator.process(x))
