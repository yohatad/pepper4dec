"""Pepper's own voice out of its microphones, and whether someone else speaks.

text_to_speech publishes the exact audio it streams to Pepper's speakers
(/text_to_speech/reference_audio). Pepper plays it about 0.6 s after it was
sent, and its microphones hear it a few centimetres from the speakers, louder
than any visitor. Knowing what was played, EchoCanceller predicts what the
microphones hear of it and subtracts that; VoiceActivity decides from what is
left whether someone other than Pepper is speaking.

Everything runs at 16 kHz. Each raw microphone gets its own canceller
(EchoCancellers) and the residuals are delay-and-summed toward the front;
on Pepper one canceller on the front end's beam kept failing, while each
raw microphone cancels well (2026-12-23). A ResidualEchoSuppressor then
turns down what the cancellers leave of Pepper's voice before the detector
hears it. The front end's hum notches change every few seconds, so they go
on that output too (VoiceActivity's residual_filter), not before the
cancellers.

Each of Pepper's utterances reaches the microphones with its own delay, a
few milliseconds different each time (when Pepper starts playing it, when
its chunks arrive here). Half a sample off undoes the cancelling above
1 kHz, so each utterance's delay is measured about 1.6 s into it (GCC-PHAT,
to 1/32 of a sample); the reference then moves by whole samples and the
filter by the rest. The filter learns only from utterances whose delay is
measured.

What cannot be cancelled stays: the speakers' distortion, the room's echo
after the filter's length (256 ms), and the moments after the echo path
changes. While Pepper speaks, VoiceActivity is therefore stricter: what is
left must sound like speech, be clearly louder than what usually remains of
Pepper's voice, and not look like Pepper's voice itself.

Classes:
    EchoCanceller      two-path partitioned-block frequency-domain adaptive
                       filter.
    EchoCancellers     one EchoCanceller per microphone.
    ResidualEchoSuppressor  spectral post-filter after the cancellers.
    ReferenceTimeline  Pepper's speech placed on the microphones' sample
                       count.
    RefreshedVad       Silero with its recurrent state reset in turn.
    VoiceActivity      delay tracking, the cancellers, the suppressor and
                       the decision.
Function:
    estimate_delay     the lag of the reference in the microphone signal
                       (GCC-PHAT).
"""

import bisect
from collections import deque, namedtuple

import numpy as np

from speech_event.speech_event_front_end import Decimator, StreamingEnhancer

RATE = 16000
REFERENCE_RATE = 48000

VoiceState = namedtuple(
    'VoiceState', 'speaking pepper_heard probability reduction_db delay_s')
VoiceState.__doc__ = """VoiceActivity's latest decision.

speaking:     someone other than Pepper is speaking.
pepper_heard: Pepper's voice (or its echo) reaches the microphones now.
probability:  the voice activity detector's output on the last frame, on
              the echo-cancelled signal.
reduction_db: how much of Pepper's voice the canceller removes, typically
              (median over the last seconds of Pepper speaking); 0 until known.
delay_s:      time from a chunk's arrival to its sound in the microphones.
"""

# One decision per frame. Each value is 10*log10 of a mean square, or 0..1.
FrameFeatures = namedtuple(
    'FrameFeatures',
    'start pepper_heard allowed probability mic_db residual_db echo_db '
    'reduction_db excess_db echo_correlation speech speaking')


def mean_square(x):
    """Return the mean square of *x* (0 for an empty array)."""
    return float(np.dot(x, x)) / len(x) if len(x) else 0.0


def decibels(power):
    """Return 10*log10(*power*), floored at -150 dB."""
    return 10.0 * np.log10(max(power, 1e-15))


def estimate_delay(reference, microphone, max_lag, rate=RATE, band_hz=(200.0, 4000.0)):
    """Find where *reference* sits in *microphone*, by GCC-PHAT.

    Args:
        reference: L samples of Pepper's speech.
        microphone: the microphone signal from lag 0 on, at least
            L + max_lag samples.
        max_lag: the largest lag considered, in samples.
        rate: sample rate (Hz).
        band_hz: frequencies used; Pepper's speech has little outside them.

    Returns:
        (lag, confidence): microphone[lag:lag + L] matches the reference
        best, lag in samples to about 1/32 of a sample (a float);
        confidence is that correlation peak over the median of the
        correlation's magnitude (about 3 to 6 for unrelated signals).
    """
    reference = np.asarray(reference, np.float64)
    microphone = np.asarray(microphone, np.float64)
    n = 1 << int(np.ceil(np.log2(len(reference) + len(microphone))))
    spectrum = np.fft.rfft(microphone, n) * np.conj(np.fft.rfft(reference, n))
    freqs = np.fft.rfftfreq(n, 1.0 / rate)
    spectrum[(freqs < band_hz[0]) | (freqs > band_hz[1])] = 0.0
    spectrum /= np.abs(spectrum) + 1e-12
    signed = np.fft.irfft(spectrum, n)[:max_lag + 1]
    correlation = np.abs(signed)
    lag = int(np.argmax(correlation))
    confidence = float(correlation[lag] / (np.median(correlation) + 1e-12))
    # Between samples: the correlation evaluated on a 1/32-sample grid
    # around the peak, from the same spectrum (band-limited interpolation)
    bins = np.flatnonzero(spectrum)
    offsets = lag + np.arange(-32, 33) / 32.0
    fine = np.real(np.exp(2j * np.pi * np.outer(offsets, bins) / n) @ spectrum[bins])
    return float(offsets[np.argmax(fine * np.sign(signed[lag]))]), confidence


class EchoCanceller:
    """Subtract the echo of a known reference from a microphone signal.

    A partitioned-block frequency-domain NLMS filter (overlap-save, block B,
    P partitions: it models the first P*B samples of the echo path). Two
    copies run, the design of the Speex echo canceller: the background
    filter adapts on every block; the foreground filter, which makes the
    output, takes the background's coefficients only once the background has
    done clearly better for a few blocks. Someone else speaking throws the
    background off, so the foreground is left as it was and does not start
    cancelling the visitor too. Set `adapting` false to stop the background
    adapting altogether (VoiceActivity does while it hears someone speak).
    """

    def __init__(self, block=256, partitions=16, step=0.5):
        """Create the filters: *partitions* blocks of *block* samples."""
        self.block = int(block)
        self.partitions = int(partitions)
        self.step = float(step)
        self.adapting = True
        # Regularisation of the step's normalisation: a white reference at
        # -50 dBFS, so bins where Pepper's voice has no energy adapt slowly.
        self.delta = self.partitions * 2 * self.block * 1e-5
        self.reset()

    def reset(self):
        """Forget the echo path (after the delay has changed)."""
        bins = self.block + 1
        self.spectra = np.zeros((self.partitions, bins), np.complex128)
        self.foreground = np.zeros_like(self.spectra)
        self.background = np.zeros_like(self.spectra)
        self.power = np.zeros(bins)
        self.previous = np.zeros(self.block)
        self.quiet_blocks = self.partitions
        self.error_fg = 0.0
        self.error_bg = 0.0
        self.better = 0

    def process(self, reference, microphone):
        """Cancel one block of *block* reference and microphone samples.

        Returns:
            (residual, echo): the microphone minus the foreground filter's
            estimate of the echo, and that estimate.
        """
        b = self.block
        reference = np.asarray(reference, np.float64)
        microphone = np.asarray(microphone, np.float64)
        frame = np.concatenate([self.previous, reference])
        self.previous = reference
        self.spectra[1:] = self.spectra[:-1].copy()
        self.spectra[0] = np.fft.rfft(frame)
        if np.dot(reference, reference) > b * 1e-9:     # above -90 dBFS
            self.quiet_blocks = 0
        else:
            self.quiet_blocks += 1
        echo = np.fft.irfft((self.spectra * self.foreground).sum(axis=0))[b:]
        residual = microphone - echo
        if self.quiet_blocks >= self.partitions:
            return residual, echo    # no reference within the filter's reach
        echo_bg = np.fft.irfft((self.spectra * self.background).sum(axis=0))[b:]
        residual_bg = microphone - echo_bg
        # The step is normalised by the reference's power in each bin, summed
        # over the partitions (what the whole filter sees), lightly smoothed.
        self.power = 0.7 * self.power + 0.3 * (np.abs(self.spectra) ** 2).sum(axis=0)
        if self.adapting:
            error = np.fft.rfft(np.concatenate([np.zeros(b), residual_bg]))
            gradient = np.conj(self.spectra) * (
                error * self.step / (self.power + self.delta))
            # Constrain each partition to b taps (no circular wrap-around)
            taps = np.fft.irfft(gradient, axis=1)
            taps[:, b:] = 0.0
            self.background += np.fft.rfft(taps, axis=1)
        self._compare(residual, residual_bg)
        return residual, echo

    def realign(self, reference):
        """Take the reference at a new delay, keeping the echo path learnt so far.

        The echo path from Pepper's speakers to the microphones has not
        changed, only when its input arrives; with the reference re-aligned,
        the filters stay exactly as they were. Only the reference history
        they work on is rebuilt.

        Args:
            reference: the last (partitions + 1) * block reference samples
                at the new delay, ending with the block just processed.
        """
        b, p = self.block, self.partitions
        reference = np.asarray(reference, np.float64)
        for i in range(p):
            self.spectra[i] = np.fft.rfft(reference[(p - 1 - i) * b:(p + 1 - i) * b])
        self.previous = reference[p * b:].copy()
        self.power = (np.abs(self.spectra) ** 2).sum(axis=0)
        self.quiet_blocks = 0 if np.dot(reference, reference) > b * 1e-9 else p

    def shift(self, samples):
        """Delay the echo path learnt so far by *samples* (any fraction).

        For a change of delay smaller than a sample: the reference cannot be
        moved by less than one, so the filters move instead. Without this,
        even half a sample would undo the cancelling above about 1 kHz
        until the filters had learnt the path again, which takes seconds.
        """
        b, p = self.block, self.partitions
        n = 2 * p * b
        ramp = np.exp(-2j * np.pi * np.arange(n // 2 + 1) * samples / n)
        for filt in (self.foreground, self.background):
            path = np.fft.irfft(filt, axis=1)[:, :b].reshape(-1)
            moved = np.fft.irfft(np.fft.rfft(path, n) * ramp, n)[:p * b]
            filt[:] = np.fft.rfft(moved.reshape(p, b), 2 * b, axis=1)

    def _compare(self, residual_fg, residual_bg):
        """Copy the background into the foreground when it does better, or back."""
        self.error_fg = 0.7 * self.error_fg + 0.3 * float(np.dot(residual_fg, residual_fg))
        self.error_bg = 0.7 * self.error_bg + 0.3 * float(np.dot(residual_bg, residual_bg))
        if self.error_bg < 0.8 * self.error_fg:
            self.better += 1
            if self.better >= 4:
                self.foreground[:] = self.background
                self.error_fg = self.error_bg
                self.better = 0
            return
        self.better = 0
        if self.error_bg > 4.0 * self.error_fg > 0.0:
            # The background lost the path (someone spoke): start it again
            self.background[:] = self.foreground
            self.error_bg = self.error_fg


class EchoCancellers:
    """One EchoCanceller per microphone, all driven by the same reference.

    On Pepper each raw microphone cancels Pepper's voice well, while one
    canceller on a beam of them kept failing (2026-12-23); delay-and-sum of
    four cancelled microphones removed 3 dB more than one alone.
    """

    def __init__(self, channels, block=256, partitions=16, step=0.5):
        """Create *channels* cancellers."""
        self.items = [EchoCanceller(block, partitions, step) for _ in range(int(channels))]
        self.block = int(block)
        self.partitions = int(partitions)

    @property
    def adapting(self):
        """Whether the background filters learn."""
        return self.items[0].adapting

    @adapting.setter
    def adapting(self, value):
        for canceller in self.items:
            canceller.adapting = value

    def process(self, reference, microphones):
        """Cancel one block: (block,) reference, (block, channels) microphones.

        Returns:
            (residual, echo), each (block, channels).
        """
        out = [c.process(reference, microphones[:, i]) for i, c in enumerate(self.items)]
        return (np.stack([o[0] for o in out], axis=1), np.stack([o[1] for o in out], axis=1))

    def realign(self, reference):
        """EchoCanceller.realign for each."""
        for canceller in self.items:
            canceller.realign(reference)

    def shift(self, samples):
        """EchoCanceller.shift for each."""
        for canceller in self.items:
            canceller.shift(samples)

    def reset(self):
        """EchoCanceller.reset for each."""
        for canceller in self.items:
            canceller.reset()


class Delay:
    """A fixed delay of *samples* for blocks of any shape (n, ...)."""

    def __init__(self, samples):
        """Start with *samples* of silence."""
        self.samples = int(samples)
        self.buffer = None

    def process(self, x):
        """Return the block *x*, *samples* late."""
        x = np.asarray(x)
        if self.buffer is None:
            self.buffer = np.zeros((self.samples,) + x.shape[1:], x.dtype)
        joined = np.concatenate([self.buffer, x], axis=0)
        self.buffer = joined[len(x):]
        return joined[:len(x)]


class ResidualEchoSuppressor:
    """Turn down what the linear canceller leaves of Pepper's voice, per frequency.

    A spectral post-filter, as Speex and WebRTC's AEC3 put after their
    linear filters: STFT 512 / hop 256 with square-root Hann windows (the
    output is LATENCY samples late). In each bin the remaining echo is
    estimated as a leak factor times the canceller's echo estimate, plus a
    coupling factor times Pepper's reference with a slowly fading tail
    (reverberation and the speaker's distortion, which a linear filter
    cannot follow); both are learnt by least squares, causally, from frames
    where Pepper's echo is strong and the residual is not much louder than
    it (so a visitor speaking is left out), and only while the canceller
    works (process()). The gain is Wiener with a
    decision-directed a-priori ratio, the estimate over-weighted by
    *overestimate*, and never below *floor_db*. It distorts a visitor's
    voice a little; it is there for the detector, not to be listened to.
    Offline on the robot session of 2026-12-23 it took the removal from 17
    to 28 dB, and Silero caught 9 of 10 visitors over Pepper instead of 1.

    Args:
        floor_db: lowest gain (dB).
        overestimate: factor on the estimated remaining echo.
        reference_term: also use Pepper's reference (the fading-tail term).
        smoothing: decision-directed smoothing of the a-priori ratio.
        reference_delay_frames: the reference's lead on the echo, in hops
            (VoiceActivity gives it 32 ms early, plus the path).
        tail_decay_db: how fast the reference's tail fades, dB per hop.
        memory_frames: about how many frames of Pepper speaking the factors
            are learnt over.
    """

    N = 512
    HOP = 256
    LATENCY = N - HOP

    def __init__(self, floor_db=-30.0, overestimate=4.0, reference_term=True, smoothing=0.9,
                 reference_delay_frames=3, tail_decay_db=4.0, memory_frames=600):
        """Store the settings; start with nothing learnt."""
        self.floor = 10.0 ** (float(floor_db) / 20.0)
        self.overestimate = float(overestimate)
        self.reference_term = bool(reference_term)
        self.smoothing = float(smoothing)
        self.delay_frames = int(reference_delay_frames)
        self.decay = 10.0 ** (-float(tail_decay_db) / 10.0)
        self.forget = 1.0 - 1.0 / float(memory_frames)
        self.window = np.sqrt(np.hanning(self.N + 1)[:self.N])
        self.reset()

    def reset(self):
        """Forget the factors learnt and all buffered audio."""
        bins = self.N // 2 + 1
        eps = 1e-10
        self.s_re = np.full(bins, eps)
        self.s_ee = np.full(bins, eps)
        self.s_rx = np.full(bins, eps)
        self.s_xx = np.full(bins, eps)
        self.leak = np.full(bins, 0.1)
        self.coupling = np.zeros(bins)
        self.echo_level = None
        self.clear()

    def clear(self):
        """Forget the buffered audio (after a gap), keeping what was learnt."""
        bins = self.N // 2 + 1
        self.frames = np.zeros((3, self.N))
        self.overlap = np.zeros(self.N)
        self.history = deque(maxlen=self.delay_frames + 1)
        self.tail = np.zeros(bins)
        self.noise = np.full(bins, 1e-8)
        self.gain_prev = np.ones(bins)
        self.ratio_prev = np.zeros(bins)

    def process(self, residual, echo, reference, learn=True):
        """Take one hop of each signal; return one hop of the suppressed residual.

        *learn*: the factors may learn from this hop. VoiceActivity allows it
        only while the canceller is doing its job and nobody is speaking:
        while the canceller is still learning, what it leaves is most of
        Pepper's voice, and the suppressor would learn to turn down
        anything like it, a visitor included.
        """
        h = self.HOP
        for i, x in enumerate((residual, echo, reference)):
            self.frames[i, :-h] = self.frames[i, h:]
            self.frames[i, -h:] = x
        spectra = np.fft.rfft(self.frames * self.window, axis=1)
        p_res, p_echo, p_ref = np.abs(spectra) ** 2
        self.history.append(p_ref)
        current = self.history[0] if len(self.history) > self.delay_frames else 0.0
        self.tail = np.maximum(current, self.decay * self.tail)
        self.noise = np.where(p_res < self.noise, 0.9 * self.noise + 0.1 * p_res,
                              self.noise * 1.002 + 1e-13)
        total = float(p_echo.sum())
        if total > 1e-9:
            # A running (geometric) level of Pepper's echo, to tell strong frames
            self.echo_level = (total if self.echo_level is None
                               else float(np.exp(0.99 * np.log(self.echo_level)
                                                 + 0.01 * np.log(total))))
        if learn and self.echo_level is not None and total > 0.05 * self.echo_level:
            self._learn(p_res, p_echo)
        estimate = self.leak * p_echo
        if self.reference_term:
            estimate = estimate + self.coupling * self.tail
        estimate = self.overestimate * estimate
        ratio = p_res / (estimate + 1e-12)
        prior = (self.smoothing * self.gain_prev ** 2 * self.ratio_prev
                 + (1.0 - self.smoothing) * np.maximum(ratio - 1.0, 0.0))
        gain = np.maximum(prior / (1.0 + prior), self.floor)
        self.gain_prev, self.ratio_prev = gain, ratio
        self.overlap += np.fft.irfft(spectra[0] * gain, self.N) * self.window
        out = self.overlap[:h].copy()
        self.overlap[:-h] = self.overlap[h:]
        self.overlap[-h:] = 0.0
        return out

    def _learn(self, p_res, p_echo):
        """Update the leak and coupling factors from one frame with Pepper's echo."""
        a, b = self.forget, 1.0 - self.forget
        w = (p_res < 4.0 * p_echo + self.noise).astype(float)    # not a visitor
        self.s_re = a * self.s_re + b * w * p_res * p_echo
        self.s_ee = a * self.s_ee + b * w * p_echo * p_echo
        self.leak = np.clip(self.s_re / self.s_ee, 0.005, 1.0)
        if self.reference_term:
            rest = np.maximum(p_res - self.leak * p_echo, 0.0)
            w2 = w * (self.tail > 0)
            self.s_rx = a * self.s_rx + b * w2 * rest * self.tail
            self.s_xx = a * self.s_xx + b * w2 * self.tail * self.tail
            self.coupling = np.clip(self.s_rx / self.s_xx, 0.0, 0.5)


class _Utterance:
    """One stretch of Pepper's speech, played without a gap."""

    def __init__(self, arrival, rate):
        """Start an utterance whose first chunk arrived at microphone sample *arrival*."""
        self.arrival = int(arrival)
        self.pieces = []
        self.starts = [0]
        self.decimator = Decimator(1) if rate == REFERENCE_RATE else None
        self.rate = rate
        self.next_check = 0          # utterance sample of the next delay check
        self.confirmed = False       # a delay check found its echo

    @property
    def length(self):
        """Return the number of samples so far, at 16 kHz."""
        return self.starts[-1]

    def append(self, samples):
        """Append a chunk (float, at the chunk's rate)."""
        samples = np.asarray(samples, np.float64)
        if self.decimator is not None:
            samples = self.decimator.process(samples[:, np.newaxis])[:, 0]
        elif self.rate != RATE:
            from scipy.signal import resample_poly
            g = np.gcd(int(self.rate), RATE)
            samples = resample_poly(samples, RATE // g, int(self.rate) // g)
        if samples.size:
            self.pieces.append(samples.astype(np.float32))
            self.starts.append(self.starts[-1] + samples.size)

    def segment(self, k0, n):
        """Return samples k0 .. k0+n-1 of the utterance, zero outside it."""
        out = np.zeros(n, np.float32)
        lo, hi = max(k0, 0), min(k0 + n, self.length)
        i = bisect.bisect_right(self.starts, lo) - 1
        while lo < hi:
            piece = self.pieces[i]
            a = lo - self.starts[i]
            m = min(hi - lo, piece.size - a)
            out[lo - k0:lo - k0 + m] = piece[a:a + m]
            lo += m
            i += 1
        return out


class ReferenceTimeline:
    """Pepper's speech on the microphones' sample count.

    A chunk that arrives no later than gap_s after the previous one's audio
    would have ended continues that utterance: Pepper plays the stream
    without gaps, and text_to_speech sends it a little faster than real time.
    Any other chunk starts a new utterance at the microphone sample count
    when it arrived. Sample k of an utterance that arrived at microphone
    sample a is heard at a + delay + k.
    """

    def __init__(self, rate=RATE, gap_s=0.5):
        """Create an empty timeline."""
        self.rate = rate
        self.gap = int(gap_s * rate)
        self.utterances = []

    def add(self, samples, arrival, sample_rate=REFERENCE_RATE):
        """Add a chunk that arrived at microphone sample *arrival*; True if it starts one."""
        last = self.utterances[-1] if self.utterances else None
        new = (last is None or last.rate != sample_rate
               or arrival > last.arrival + last.length + self.gap)
        if new:
            last = _Utterance(arrival, sample_rate)
            self.utterances.append(last)
        last.append(samples)
        return new

    def block(self, start, n, delay):
        """Return the reference for microphone samples start .. start+n-1, heard *delay* late."""
        out = np.zeros(n, np.float32)
        for u in self.utterances:
            k0 = start - u.arrival - delay
            if k0 < u.length and k0 + n > 0:
                out += u.segment(k0, n)
        return out

    def heard(self, start, end, delay, tail):
        """Return the utterances whose sound (and *tail* of echo) falls in start .. end."""
        return [u for u in self.utterances
                if u.arrival + delay < end and u.arrival + delay + u.length + tail > start]

    def prune(self, before, delay, tail):
        """Forget utterances heard entirely before microphone sample *before*."""
        keep = [u for u in self.utterances[:-1]
                if u.arrival + delay + u.length + tail >= before]
        self.utterances = keep + self.utterances[-1:]

    def clear(self):
        """Forget everything."""
        self.utterances = []


class SpeechRule:
    """Whether one frame is someone other than Pepper speaking (see VoiceActivity)."""

    def __init__(self, speech_threshold=0.7, neg_threshold=0.35, echo_speech_threshold=0.8,
                 echo_margin_db=0.0, max_echo_correlation=0.5, min_reduction_db=12.0):
        """Store the thresholds."""
        self.speech_threshold = float(speech_threshold)
        self.neg_threshold = float(neg_threshold)
        self.echo_speech_threshold = float(echo_speech_threshold)
        self.echo_margin_db = float(echo_margin_db)
        self.max_echo_correlation = float(max_echo_correlation)
        self.min_reduction_db = float(min_reduction_db)

    def __call__(self, frame, speaking):
        """Return whether *frame* (FrameFeatures; its speech and speaking unused) is speech.

        *speaking* is the state before the frame: with Pepper silent, speech
        goes on at the lower neg_threshold.
        """
        if frame.pepper_heard:
            return bool(frame.allowed and frame.reduction_db >= self.min_reduction_db
                        and frame.probability >= self.echo_speech_threshold
                        and frame.excess_db >= self.echo_margin_db
                        and frame.echo_correlation <= self.max_echo_correlation)
        return frame.probability >= (self.neg_threshold if speaking else self.speech_threshold)


class RefreshedVad:
    """A voice activity detector whose recurrent state never gets old.

    Silero VAD carries a recurrent state from frame to frame. Run for
    minutes on what the canceller leaves of Pepper's voice, that state goes
    deaf: on the robot (2026-12-23) a visitor clearly audible in the
    residual never reached 0.25, while a fresh instance on the same frames
    reached 0.95. Two instances run on every frame, each reset every
    *period* frames, half a period apart; the answer comes from the one
    reset longer ago, so it always has between half a period and a period
    of context.

    Args:
        make: callable returning a new detector: callable(512 float32
            samples) -> probability, with reset_states().
        period: frames between resets of each instance (at least 2).
    """

    def __init__(self, make, period):
        """Create the two instances."""
        self.vads = [make(), make()]
        self.period = max(2, int(period))
        self.count = 0

    def __call__(self, frame):
        """Return the speech probability of one frame."""
        half = self.period // 2
        ages = [(self.count + j * half) % self.period for j in range(2)]
        probabilities = []
        for vad, age in zip(self.vads, ages):
            if age == 0:
                vad.reset_states()
            probabilities.append(float(vad(frame)))
        self.count += 1
        return probabilities[int(np.argmax(ages))]

    def reset_states(self):
        """Forget both states (they then start again half a period apart)."""
        for vad in self.vads:
            vad.reset_states()
        self.count = 0


class SpeakingState:
    """Speech frames to `speaking`: on after min_frames of them, off after hangover_frames without.

    One frame missing does not break the run that turns it on.
    """

    def __init__(self, min_frames, hangover_frames):
        """Create it, not speaking."""
        self.min_frames = max(1, int(min_frames))
        self.hangover_frames = max(1, int(hangover_frames))
        self.reset()

    def reset(self):
        """Not speaking, no run."""
        self.speaking = False
        self.run = 0
        self.gap = 0
        self.quiet = 0

    @property
    def starting(self):
        """Speech frames have begun a run that may turn `speaking` on."""
        return self.run > 0 and not self.speaking

    def update(self, speech):
        """Advance by one frame; return `speaking`."""
        if speech:
            self.run += 1
            self.gap = 0
            self.quiet = 0
            if not self.speaking and self.run >= self.min_frames:
                self.speaking = True
            return self.speaking
        self.quiet += 1
        if self.speaking:
            if self.quiet >= self.hangover_frames:
                self.speaking = False
                self.run = 0
            return self.speaking
        self.gap += 1
        if self.gap > 1:
            self.run = 0
            self.gap = 0
        return self.speaking


class VoiceActivity:
    """Whether someone other than Pepper is speaking, from 16 kHz microphone audio.

    Feed it the microphone signal with process() and each chunk of Pepper's
    speech with add_reference() as it arrives. Each 512-sample frame (32 ms)
    gets a decision:

    * Pepper silent: the voice activity detector on the microphone signal,
      with the two thresholds speech_event uses (speech_threshold to start,
      neg_threshold to go on).
    * Pepper heard: on what the canceller leaves, three conditions: the
      detector says speech (echo_speech_threshold); it is at least
      echo_margin_db louder than what usually remains of Pepper's voice; and
      it does not look like the canceller's own estimate of Pepper's voice
      (correlation at most 0.5). No decision until this utterance's delay
      has been measured (about 1.6 s into it) and the canceller has shown,
      on this utterance, that it removes at least min_reduction_db of
      Pepper's voice: a canceller still learning, or one that lost track,
      would otherwise pass what is left of Pepper's voice for a visitor's.
      In simulation (Pepper's Kokoro voice through a made-up echo path, over
      the CSSR4Africa recordings of people speaking to Pepper), the detector
      alone fired on 46 % of a visitor's frames and 4 % of Pepper-only frames;
      the loudness condition removed most of the rest when the speaker
      distorts. Tune both on recordings from the robot
      (tools/evaluate_voice_activity.py).

    `speaking` starts after min_speech_s of such frames (one frame missing
    allowed) and ends after hangover_s without any.

    Args:
        vad: callable(512 float32 samples) -> speech probability, with its
            own recurrent state (a second Silero VAD instance).
        residual_filter: callable applied, in order, to each frame of what
            the canceller leaves before the detector hears it (the front
            end's hum notches), or None.
        channels: microphones in each process() block. With more than one,
            each gets its own canceller and the residuals are combined with
            *beam_weights* (StreamingEnhancer, 16 ms late).
        beam_weights: (F, channels) beamformer weights, for channels > 1.
        front_channel: the column the delay is measured on.
        suppressor: ResidualEchoSuppressor keyword arguments, or None: the
            detector then hears the canceller's output as it is.
        initial_delay_s: delay assumed until it has been measured.
        delay_range_s: (min, max) delay searched for the first measurement.
        filter_ms: length of the echo path the canceller models.
        echo_tail_s: Pepper's voice still echoes this long after it ends.
        settle_s: no decisions this long after the delay changes.
        record: keep every frame's FrameFeatures in `frames` (for tools).
    """

    FRAME = 512
    BLOCK = 256
    DELAY_WINDOW_S = 0.75     # reference used to measure the delay
    RECHECK_S = 2.0           # measured again this often during an utterance
    NARROW_S = 0.15           # later measurements search +-this around the delay
    MIN_CONFIDENCE = 10.0     # GCC-PHAT peak over median to accept a delay
    SHIFT_TOLERANCE = 0.02    # samples: a smaller change of delay is left as it is
    RECHECK_TOLERANCE = 0.5   # samples: later checks of an utterance move it only by more
    LEAD_S = 0.032            # the filter starts this long before the echo
    HISTORY_S = 4.0
    MAX_ECHO_CORRELATION = 0.5

    def __init__(self, vad, initial_delay_s=0.7, delay_range_s=(0.1, 1.5), filter_ms=256.0,
                 speech_threshold=0.7, neg_threshold=0.35, echo_speech_threshold=0.8,
                 echo_margin_db=0.0, min_reduction_db=12.0, min_speech_s=0.25,
                 hangover_s=0.4, echo_tail_s=0.3, settle_s=0.5, rate=RATE, record=False,
                 residual_filter=None, channels=1, beam_weights=None, front_channel=0,
                 suppressor=None):
        """Set up the canceller and an empty timeline."""
        self.vad = vad
        self.residual_filter = residual_filter
        self.rate = int(rate)
        self.exact_delay = float(initial_delay_s * rate)    # samples, with a fraction
        self.delay = int(round(self.exact_delay))            # the reference moves by whole ones
        self.delay_range = (int(round(delay_range_s[0] * rate)),
                            int(round(delay_range_s[1] * rate)))
        self.delay_measured = False
        self.lead = int(round(self.LEAD_S * rate))
        partitions = max(1, int(round(filter_ms / 1000.0 * rate / self.BLOCK)))
        self.channels = int(channels)
        self.front_channel = int(front_channel)
        if self.channels > 1:
            if beam_weights is None or np.shape(beam_weights)[1] != self.channels:
                raise ValueError('VoiceActivity: %d channels need (F, %d) beam weights'
                                 % (self.channels, self.channels))
            self.canceller = EchoCancellers(self.channels, self.BLOCK, partitions)
        else:
            self.canceller = EchoCanceller(self.BLOCK, partitions)
        self.beam_weights = beam_weights if self.channels > 1 else None
        self.suppressor_settings = dict(suppressor) if suppressor is not None else None
        self.suppressor = (ResidualEchoSuppressor(**self.suppressor_settings)
                           if self.suppressor_settings is not None else None)
        # What the detector hears is this many samples behind the microphones
        self.latency = ((StreamingEnhancer.LATENCY if self.beam_weights is not None else 0)
                        + (ResidualEchoSuppressor.LATENCY if self.suppressor else 0))
        self._build_stages()
        self.timeline = ReferenceTimeline(rate)
        self.rule = SpeechRule(speech_threshold, neg_threshold, echo_speech_threshold,
                               echo_margin_db, self.MAX_ECHO_CORRELATION, min_reduction_db)
        self.min_reduction_db = float(min_reduction_db)
        self.speaking_state = SpeakingState(int(round(min_speech_s * rate / self.FRAME)),
                                            int(round(hangover_s * rate / self.FRAME)))
        self.tail = int(round(echo_tail_s * rate))
        self.settle = int(round(settle_s * rate))
        self.record = record
        self.frames = []
        self.count = 0                       # microphone samples received
        self.history = np.zeros(0, np.float32)
        self.history_start = 0               # sample count of history[0]
        self.reductions = deque(maxlen=int(3.0 * rate / self.FRAME))
        self.latest = None                   # the latest utterance heard
        self.noise = None                    # microphone floor, mean square
        self._reset_stream()

    @property
    def speaking(self):
        """Return whether someone other than Pepper is speaking, as of the last frame."""
        return self.speaking_state.speaking

    def _build_stages(self):
        """Fresh beams and delay lines (no audio buffered)."""
        self.beams = None
        if self.beam_weights is not None:
            # microphones, residuals, echo estimates; the reference waits as long
            self.beams = [StreamingEnhancer(self.beam_weights) for _ in range(3)]
            self.reference_delay = Delay(StreamingEnhancer.LATENCY)
        if self.suppressor is not None:
            self.suppressor.clear()
            self.suppressor_delays = [Delay(ResidualEchoSuppressor.LATENCY) for _ in range(3)]

    def _reset_stream(self):
        """Forget the partial block and frame, and the speaking state."""
        self.pending = (np.zeros((0, self.channels), np.float32) if self.channels > 1
                        else np.zeros(0, np.float32))
        self.block_start = self.count
        self.frame_parts = ([], [], [], [])  # microphone, residual, echo, what the VAD hears
        self.frame_start = self.count
        self.settled_from = self.count + self.settle
        self.speaking_state.reset()
        self.state = VoiceState(False, False, 0.0, 0.0, self.exact_delay / self.rate)

    def reset(self):
        """Start again after the microphone stream stopped (the sample count no longer matches)."""
        self.timeline.clear()
        self.latest = None
        self.history = np.zeros(0, np.float32)
        self.history_start = self.count
        if hasattr(self.vad, 'reset_states'):
            self.vad.reset_states()
        self._build_stages()
        self._reset_stream()

    def add_reference(self, samples, arrival=None, sample_rate=REFERENCE_RATE):
        """Add a chunk of Pepper's speech (float, +-1) that arrived at microphone sample *arrival*.

        *arrival* defaults to the samples received so far; the caller can
        interpolate between microphone messages for a closer value.
        """
        if arrival is None:
            arrival = self.count
        self.timeline.add(samples, arrival, sample_rate)

    def process(self, microphone):
        """Process 16 kHz microphone samples, (n,) or (n, channels); return the VoiceState."""
        microphone = np.asarray(microphone, np.float32)
        if self.channels > 1:
            if microphone.ndim != 2 or microphone.shape[1] != self.channels:
                raise ValueError('VoiceActivity: expected (n, %d) microphone samples, got %s'
                                 % (self.channels, microphone.shape))
            front = microphone[:, self.front_channel]
        else:
            microphone = microphone.reshape(-1)
            front = microphone
        self.count += microphone.shape[0]
        self.history = np.concatenate([self.history, front])
        excess = self.history.size - int(self.HISTORY_S * self.rate)
        if excess > 0:
            self.history = self.history[excess:]
            self.history_start += excess
        self.pending = np.concatenate([self.pending, microphone])
        while self.pending.shape[0] >= self.BLOCK:
            block, self.pending = self.pending[:self.BLOCK], self.pending[self.BLOCK:]
            self._process_block(block)
        self._check_delays()
        self.timeline.prune(self.block_start - self.rate, self.delay,
                            self.tail + self.canceller.partitions * self.BLOCK)
        return self.state

    # ── Delay ───────────────────────────────────────────────────────────────

    def _microphone(self, start, n):
        """Return microphone samples start .. start+n-1, or None if not all kept."""
        a = start - self.history_start
        if a < 0 or a + n > self.history.size:
            return None
        return self.history[a:a + n]

    def _check_delays(self):
        """Measure the delay on each utterance once enough of it has been heard.

        The first measurement searches delay_range_s; later ones search
        +-NARROW_S around the current delay, and the whole range again when
        that finds nothing while the canceller is not doing its job.
        """
        window = int(self.DELAY_WINDOW_S * self.rate)
        narrow = int(self.NARROW_S * self.rate)
        for u in self.timeline.utterances:
            while u.next_check + window <= u.length:
                wide = not self.delay_measured
                lo, hi = (self.delay_range if wide
                          else (max(0, self.delay - narrow), self.delay + narrow))
                if self.count < u.arrival + u.next_check + hi + window:
                    break                      # not heard yet
                k0 = u.next_check
                u.next_check += int(self.RECHECK_S * self.rate)
                reference = u.segment(k0, window)
                if mean_square(reference) < 1e-7:
                    continue
                found = self._measure(u, k0, reference, lo, hi)
                lost = self._typical_reduction() < self.min_reduction_db
                if found is None and not wide and lost:
                    found = self._measure(u, k0, reference, *self.delay_range)
                if found is not None:
                    first = not u.confirmed
                    u.confirmed = True
                    self.delay_measured = True
                    self._set_delay(found, first)

    def _measure(self, u, k0, reference, lo, hi):
        """Return the delay of *u* from its sample k0 on, searched in lo .. hi (or None)."""
        microphone = self._microphone(u.arrival + k0 + lo, (hi - lo) + reference.size)
        if microphone is None:
            return None
        lag, confidence = estimate_delay(reference, microphone, hi - lo, self.rate)
        return lo + lag if confidence >= self.MIN_CONFIDENCE else None

    def _set_delay(self, delay, first=True):
        """Use *delay* (samples, with a fraction) from now on, keeping the echo path learnt.

        The reference moves by whole samples (realign), the filters by the
        rest (shift): each of Pepper's utterances starts with its own small
        offset, and the filters would otherwise take seconds to learn the
        path again. They learn only from utterances whose delay is measured
        (_process_block), so on the first measurement of one (*first*) they
        still hold the path at the previous utterance's delay.

        A later check of the same utterance is used only when the canceller
        is not doing its job: by then the filters have learnt this
        utterance at its delay, small errors included, and moving the
        reference would undo that.
        """
        change = delay - self.exact_delay
        if abs(change) < (self.SHIFT_TOLERANCE if first else self.RECHECK_TOLERANCE):
            return
        if not first and (len(self.reductions) >= 8
                          and self._typical_reduction() >= self.min_reduction_db):
            return
        whole = int(round(delay))
        before = self.exact_delay - self.delay          # the fraction the filters are at
        if whole != self.delay:
            self.delay = whole
            n = (self.canceller.partitions + 1) * self.BLOCK
            self.canceller.realign(
                self.timeline.block(self.block_start - n, n, self.delay - self.lead))
        self.canceller.shift((delay - whole) - before)
        self.exact_delay = float(delay)
        if not first:
            self.reductions.clear()
        if abs(change) > self.lead:
            # Further than the filter reaches: what it learnt was not this echo
            self.reductions.clear()
            self.settled_from = self.block_start + self.settle

    def _typical_reduction(self):
        """Return the median echo reduction of the last frames of Pepper speaking (dB)."""
        return float(np.median(self.reductions)) if self.reductions else 0.0

    # ── Echo cancelling and the decision ────────────────────────────────────

    def _process_block(self, block):
        """Cancel the echo in one block; decide once a frame is complete."""
        reference = self.timeline.block(self.block_start, self.BLOCK, self.delay - self.lead)
        # Learning while someone else speaks, or from an utterance whose delay
        # is not confirmed yet (and may be a little off), would spoil the
        # echo path learnt so far; learning before any delay is known would
        # learn one that moves as soon as it is measured.
        reach = self.canceller.partitions * self.BLOCK
        current = self.timeline.heard(self.block_start, self.block_start + self.BLOCK,
                                      self.delay - self.lead, reach)
        aligned = self.delay_measured and all(u.confirmed for u in current)
        state = self.speaking_state
        self.canceller.adapting = aligned and not (state.speaking or state.starting)
        residual, echo = self.canceller.process(reference, block)
        if self.beams is not None:
            block, residual, echo = (b.process(x) for b, x in zip(self.beams,
                                                                  (block, residual, echo)))
            reference = self.reference_delay.process(reference)
        heard = residual
        if self.suppressor is not None:
            learn = (self.canceller.adapting and len(self.reductions) >= 8
                     and self._typical_reduction() >= self.min_reduction_db)
            heard = self.suppressor.process(residual, echo, reference, learn)
            block, residual, echo = (d.process(x) for d, x in zip(self.suppressor_delays,
                                                                  (block, residual, echo)))
        self.block_start += self.BLOCK
        parts = self.frame_parts
        for part, x in zip(parts, (block, residual, echo, heard)):
            part.append(x)
        if len(parts[0]) * self.BLOCK >= self.FRAME:
            mic, res, est, vad_in = (np.concatenate(p) for p in parts)
            self.frame_parts = ([], [], [], [])
            # The beam and the suppressor make what is decided on `latency` late
            self._decide(self.frame_start - self.latency, mic, res, est, vad_in)
            self.frame_start = self.block_start

    def _decide(self, start, mic, residual, echo, heard=None):
        """Classify one frame and update `speaking`.

        *heard* is what the detector hears (the suppressor's output), by
        default the residual; the loudness and correlation checks use the
        canceller's residual and echo estimate.
        """
        heard = residual if heard is None else heard
        heard_by_vad = heard if self.residual_filter is None else self.residual_filter(heard)
        probability = float(self.vad(np.asarray(heard_by_vad, np.float32)))
        utterances = self.timeline.heard(start, start + self.FRAME, self.delay, self.tail)
        heard = bool(utterances)
        if heard and utterances[-1] is not self.latest:
            # A new utterance: how much of it is removed is measured afresh,
            # so a canceller not yet right for it never passes for a good one
            self.latest = utterances[-1]
            self.reductions.clear()
        p_mic, p_res, p_echo = mean_square(mic), mean_square(residual), mean_square(echo)
        typical = self._typical_reduction()
        noise = self.noise if self.noise is not None else 1e-9
        excess = correlation = 0.0
        allowed = aligned = True
        if heard:
            # Its delay measured: the canceller is aligned with this utterance
            aligned = all(u.confirmed for u in utterances)
            expected = p_echo * 10.0 ** (-typical / 10.0) + noise
            excess = decibels(p_res) - decibels(expected)
            norm = np.sqrt(p_res * p_echo) * len(residual)
            correlation = abs(float(np.dot(residual, echo))) / norm if norm > 0 else 0.0
            # (and the rule: typical at least min_reduction_db)
            allowed = aligned and start >= self.settled_from and len(self.reductions) >= 8
        frame = FrameFeatures(start, heard, allowed, probability, decibels(p_mic),
                              decibels(p_res), decibels(p_echo), typical, excess, correlation,
                              None, None)
        was_speaking = self.speaking
        speech = self.rule(frame, was_speaking)
        if heard:
            # What usually remains of Pepper's voice: frames with its echo
            # clearly above the floor, and nobody else speaking.
            if aligned and not speech and not was_speaking and p_echo > 4.0 * noise:
                self.reductions.append(decibels(p_mic) - decibels(p_res))
        elif probability < self.rule.neg_threshold:
            self.noise = p_mic if self.noise is None else 0.95 * self.noise + 0.05 * p_mic
        speaking = self.speaking_state.update(speech)
        self.state = VoiceState(speaking, heard, probability, self._typical_reduction(),
                                self.exact_delay / self.rate)
        if self.record:
            self.frames.append(frame._replace(speech=speech, speaking=speaking))
