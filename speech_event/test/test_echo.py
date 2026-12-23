"""Unit tests for speech_event_echo and speech_event_voice: synthetic signals, no ROS.

Pepper's voice and a visitor's are band-limited noise in bursts of syllable
length (each with its own seed), and the echo path a direct sound, a few
reflections and a decaying tail. The voice activity detector is a stand-in:
speech when a frame is louder than a threshold set between what is left of
Pepper's voice after cancelling and the visitor's voice.
"""

import numpy as np
from scipy.signal import butter, lfilter, resample_poly
from speech_event.speech_event_echo import (
    EchoCanceller, estimate_delay, ReferenceTimeline, VoiceActivity)
from speech_event.speech_event_voice import (
    activity_settings, AddressedLatch, MicrophoneClock, VoiceTracker)

RATE = 16000
# The reference's 48 -> 16 kHz decimation filter delays it by 2 ms.
DECIMATION_DELAY = 32


def voice(seconds, seed, rate=RATE, level=0.05, bursts=(0.1, 0.4)):
    """Speech-like noise: 300-3400 Hz, in bursts of *bursts* seconds with short pauses."""
    rng = np.random.default_rng(seed)
    n = int(seconds * rate)
    b, a = butter(4, [300.0, 3400.0], 'bandpass', fs=rate)
    x = lfilter(b, a, rng.standard_normal(n))
    envelope = np.zeros(n)
    i = 0
    while i < n:
        length = int(rng.uniform(*bursts) * rate)
        envelope[i:i + length] = np.hanning(length)[:n - i]
        i += length + int(rng.uniform(0.02, 0.12) * rate)
    x *= envelope
    return level * x / np.sqrt(np.mean(x ** 2))


def echo_path(seed, length_s=0.15, rate=RATE):
    """Direct sound, reflections in the first 4 ms, an exponentially decaying tail."""
    rng = np.random.default_rng(seed)
    n = int(length_s * rate)
    h = np.zeros(n)
    h[3] = 1.0
    for _ in range(5):
        h[int(rng.uniform(0.0005, 0.004) * rate)] += rng.uniform(-0.5, 0.5)
    t = np.arange(n) / rate
    tail = 0.1 * rng.standard_normal(n) * np.exp(-t / 0.03)
    tail[:int(0.004 * rate)] = 0.0
    return h + tail


def delayed(x, samples):
    """*x* delayed by *samples*, any fraction of one (band-limited, through the FFT)."""
    n = 1 << int(np.ceil(np.log2(len(x) + 64)))
    k = np.arange(n // 2 + 1)
    return np.fft.irfft(np.fft.rfft(x, n) * np.exp(-2j * np.pi * k * samples / n), n)[:len(x)]


def erle_db(microphone, residual):
    """Return how much quieter the residual is than the microphone signal (dB)."""
    return 10 * np.log10(np.sum(microphone ** 2) / np.sum(residual ** 2))


def cancel(canceller, reference, microphone, block=256):
    """Run *canceller* over whole signals; return the residual."""
    out = np.zeros(len(microphone))
    for i in range(0, len(microphone) - block + 1, block):
        out[i:i + block], _ = canceller.process(reference[i:i + block], microphone[i:i + block])
    return out


# ── estimate_delay ───────────────────────────────────────────────────────────

def test_estimate_delay_finds_the_echo():
    x = voice(3.0, 1)
    lag = 4321
    microphone = np.concatenate([np.zeros(lag), 0.3 * np.convolve(x, echo_path(2))[:len(x)]])
    microphone += 1e-4 * np.random.default_rng(3).standard_normal(len(microphone))
    window = RATE // 2
    found, confidence = estimate_delay(x[:window], microphone[:window + 8000], 8000)
    assert abs(found - lag - 3) <= 1      # the direct sound is 3 samples into the path
    assert confidence > 20


def test_estimate_delay_finds_a_fraction_of_a_sample():
    x = voice(2.0, 1)
    microphone = np.concatenate([np.zeros(1000), 0.3 * delayed(x, 0.4)])
    microphone += 1e-4 * np.random.default_rng(3).standard_normal(len(microphone))
    found, _ = estimate_delay(x[:12000], microphone[:14000], 2000)
    assert abs(found - 1000.4) < 0.05


def test_estimate_delay_is_unsure_of_unrelated_sound():
    _, confidence = estimate_delay(voice(0.5, 1), voice(1.0, 9), 8000)
    assert confidence < 10


# ── EchoCanceller ────────────────────────────────────────────────────────────

def test_canceller_removes_a_linear_echo():
    x = voice(10.0, 1)
    d = np.convolve(x, echo_path(2))[:len(x)] + 1e-5 * np.random.default_rng(4).standard_normal(
        len(x))
    residual = cancel(EchoCanceller(256, 16), x, d)
    assert erle_db(d[-3 * RATE:], residual[-3 * RATE:]) > 20


def test_canceller_passes_nothing_through_while_the_reference_is_silent():
    canceller = EchoCanceller(256, 4)
    noise = 0.01 * np.random.default_rng(5).standard_normal(256)
    residual, echo = canceller.process(np.zeros(256), noise)
    assert np.allclose(residual, noise) and not echo.any()


def test_canceller_keeps_a_visitor_who_speaks_over_pepper():
    x = voice(12.0, 1)
    d = np.convolve(x, echo_path(2))[:len(x)]
    visitor = np.zeros(len(x))
    talk = slice(8 * RATE, 10 * RATE)
    visitor[talk] = voice(2.0, 7, level=0.3 * np.sqrt(np.mean(d ** 2)))
    canceller = EchoCanceller(256, 16)          # adapting throughout: the worst case
    residual = cancel(canceller, x, d + visitor)
    kept = np.dot(residual[talk], visitor[talk]) / np.dot(visitor[talk], visitor[talk])
    assert 0.85 < kept < 1.15
    # and Pepper's echo is still cancelled once the visitor stops
    after = slice(10 * RATE, 12 * RATE)
    assert erle_db(d[after], residual[after] - visitor[after]) > 15


def test_realign_keeps_what_was_learnt():
    x = voice(10.0, 1)
    h = echo_path(2)
    shift = 100
    split = 6 * RATE
    d = np.convolve(x, h)[:len(x)]
    # From split on the echo comes `shift` samples later
    late = np.concatenate([np.zeros(shift), d])[:len(x)]
    microphone = np.where(np.arange(len(x)) < split, d, late)
    reference = x.copy()
    canceller = EchoCanceller(256, 16)
    residual = np.zeros(len(x))
    for i in range(0, len(x) - 255, 256):
        if i == split:
            # the delay has been measured: the reference moves with the echo
            reference = np.concatenate([np.zeros(shift), x])[:len(x)]
            canceller.realign(reference[i - 17 * 256:i])
        residual[i:i + 256], _ = canceller.process(reference[i:i + 256], microphone[i:i + 256])
    right_after = slice(split, split + RATE)
    assert erle_db(microphone[right_after], residual[right_after]) > 20


def test_shift_follows_an_echo_that_moved_by_a_fraction_of_a_sample():
    x = voice(10.0, 1)
    split = 6 * RATE
    d = np.convolve(x, echo_path(2))[:len(x)]
    # From split on the echo comes 0.4 samples later
    microphone = np.where(np.arange(len(x)) < split, d, delayed(d, 0.4))
    right_after = slice(split, split + RATE // 2)
    erle = {}
    for move in (False, True):
        canceller = EchoCanceller(256, 16)
        residual = np.zeros(len(x))
        for i in range(0, len(x) - 255, 256):
            if i == split and move:
                canceller.shift(0.4)
            residual[i:i + 256], _ = canceller.process(x[i:i + 256], microphone[i:i + 256])
        erle[move] = erle_db(microphone[right_after], residual[right_after])
    assert erle[True] > 20
    assert erle[True] > erle[False] + 6


# ── ReferenceTimeline ────────────────────────────────────────────────────────

def test_chunks_sent_in_time_make_one_utterance():
    timeline = ReferenceTimeline()
    chunk = np.ones(16384)                      # 48 kHz: 5461.3 samples at 16 kHz
    assert timeline.add(chunk, 1000)
    assert not timeline.add(chunk, 1000 + 5300)     # sent a little early, as text_to_speech does
    assert len(timeline.utterances) == 1


def test_a_late_chunk_starts_a_new_utterance():
    timeline = ReferenceTimeline()
    timeline.add(np.ones(16384), 0)
    assert timeline.add(np.ones(16384), 5461 + RATE)    # a second late: Pepper ran out
    assert len(timeline.utterances) == 2


def test_reference_is_placed_at_arrival_plus_delay():
    timeline = ReferenceTimeline()
    samples = resample_poly(voice(1.0, 1, rate=48000), 1, 3)
    timeline.add(voice(1.0, 1, rate=48000), 2000)
    decimated = timeline.utterances[0].segment(0, 1000)
    assert np.allclose(timeline.block(2000 + 700 + 500, 1000, 700), timeline.utterances[0].segment(
        500, 1000))
    assert not timeline.block(0, 2000 + 700, 700).any()
    lag = DECIMATION_DELAY
    assert np.corrcoef(decimated[200 + lag:], samples[200:1000 - lag])[0, 1] > 0.99
    assert timeline.heard(2700 + RATE + 100, 2700 + RATE + 200, 700, tail=300)
    assert not timeline.heard(2700 + RATE + 400, 2700 + RATE + 500, 700, tail=300)


# ── VoiceActivity ────────────────────────────────────────────────────────────

class LoudnessVad:
    """Stand-in for Silero: speech when a frame's RMS exceeds *threshold*."""

    def __init__(self, threshold):
        self.threshold = threshold

    def __call__(self, frame):
        return 1.0 if np.sqrt(np.mean(np.square(frame))) > self.threshold else 0.0


def stream(activity, utterances, seconds, visitor=None, seed=2):
    """Stream Pepper's speech to *activity* as text_to_speech and Pepper do.

    utterances: (speech at 48 kHz, sent at s, heard delay_s later), each.
    The reference goes out in 16384-sample chunks, each 10 ms before the
    previous one has played; the microphones get it through echo_path(seed),
    with the delay to any fraction of a sample, plus *visitor*. Returns
    (sample count, VoiceState) after every 85 ms microphone message.
    """
    total = int(seconds * RATE)
    microphone = np.zeros(total)
    sends = []
    for pepper_48k, start_s, delay_s in utterances:
        pepper = resample_poly(pepper_48k, 1, 3)
        echo = np.convolve(pepper, echo_path(seed))[:len(pepper)]
        at = (start_s + delay_s) * RATE
        whole = int(at)
        echo = delayed(np.concatenate([echo, np.zeros(64)]), at - whole)
        microphone[whole:whole + len(echo)] += echo[:total - whole]
        chunks = [pepper_48k[i:i + 16384] for i in range(0, len(pepper_48k), 16384)]
        times = start_s + np.cumsum([0.0] + [len(c) / 48000 - 0.01 for c in chunks[:-1]])
        sends += list(zip(times, chunks))
    if visitor is not None:
        microphone[:len(visitor)] += visitor[:total]
    sends.sort(key=lambda c: c[0])
    states, sent = [], 0
    for m in range(0, total - 1365, 1365):
        while sent < len(sends) and sends[sent][0] * RATE <= m + 1365:
            activity.add_reference(sends[sent][1], int(sends[sent][0] * RATE))
            sent += 1
        states.append((m + 1365, activity.process(microphone[m:m + 1365].astype(np.float32))))
    return states


def run_pepper(activity, pepper_48k, start_s, delay_s, visitor=None):
    """One utterance (stream()), and a second after it ends."""
    seconds = start_s + delay_s + len(pepper_48k) / 48000 + 1.0
    if visitor is not None:
        seconds = max(seconds, len(visitor) / RATE)
    return stream(activity, [(pepper_48k, start_s, delay_s)], seconds, visitor)


def removed_db(activity, a, b):
    """Median of how much of Pepper's voice was removed, frames from a to b seconds."""
    f = [x for x in activity.frames if a * RATE <= x.start < b * RATE and x.echo_db > -60]
    return float(np.median([x.mic_db - x.residual_db for x in f]))


def test_pepper_alone_is_not_taken_for_a_visitor():
    activity = VoiceActivity(LoudnessVad(0.012), initial_delay_s=0.5)
    states = run_pepper(activity, voice(12.0, 1, rate=48000), 1.0, 0.7)
    # 0.7 s, plus the direct sound's 3 samples, less the reference's decimation
    assert abs(activity.delay - (int(0.7 * RATE) + 3 - DECIMATION_DELAY)) <= 1
    assert not any(s.speaking for _, s in states)
    assert states[-30][1].reduction_db > 15
    assert any(s.pepper_heard for _, s in states)


def test_a_visitor_speaking_over_pepper_is_heard():
    pepper = voice(12.0, 1, rate=48000)
    visitor = np.zeros(int(14 * RATE))
    # "Excuse me!": longer stretches of voice than Pepper's quick syllables
    visitor[int(9.0 * RATE):int(10.5 * RATE)] = voice(1.5, 7, level=0.03, bursts=(0.5, 0.8))
    states = run_pepper(VoiceActivity(LoudnessVad(0.012)), pepper, 1.0, 0.7, visitor)
    onsets = [n / RATE for n, s in states if s.speaking]
    assert onsets and 9.0 <= onsets[0] < 9.6
    assert all(s.pepper_heard for n, s in states if 9.0 <= n / RATE < 10.5)
    assert not any(s.speaking for n, s in states if n / RATE > 11.4)


def test_without_pepper_speech_is_plain_voice_activity():
    visitor = np.zeros(4 * RATE)
    visitor[RATE:2 * RATE] = voice(1.0, 7, level=0.03)
    activity = VoiceActivity(LoudnessVad(0.012))
    states = [(m + 1365, activity.process(visitor[m:m + 1365].astype(np.float32)))
              for m in range(0, len(visitor) - 1365, 1365)]
    onsets = [n / RATE for n, s in states if s.speaking]
    assert onsets and 1.0 <= onsets[0] < 1.5
    assert not any(s.pepper_heard for _, s in states)


def test_no_decision_before_the_delay_is_measured():
    # The first utterance: the delay is unknown until about 1.5 s of echo has
    # been heard. A loud visitor before that is not reported while Pepper speaks.
    visitor = np.zeros(int(6 * RATE))
    visitor[int(1.8 * RATE):int(2.4 * RATE)] = voice(0.6, 7, level=0.05)
    states = run_pepper(VoiceActivity(LoudnessVad(0.012)), voice(4.0, 1, rate=48000), 1.0, 0.7,
                        visitor)
    assert not any(s.speaking for n, s in states if n / RATE < 2.6)


def test_each_utterance_is_cancelled_with_its_own_delay():
    # The second utterance is heard 3.7 ms later than the first: 59.2 samples
    first, second = voice(8.0, 1, rate=48000), voice(8.0, 3, rate=48000)
    activity = VoiceActivity(LoudnessVad(1.0), record=True)
    stream(activity, [(first, 1.0, 0.7), (second, 11.0, 0.7037)], 21.0)
    assert removed_db(activity, 6.0, 9.0) > 20
    # once the second utterance's delay is measured (about 0.9 s into it)
    assert removed_db(activity, 12.8, 14.8) > 20


def test_reset_forgets_pepper_speech():
    activity = VoiceActivity(LoudnessVad(0.012))
    activity.add_reference(np.ones(16384) * 0.1)
    activity.reset()
    assert not activity.timeline.utterances


# ── AddressedLatch and MicrophoneClock ───────────────────────────────────────

def test_speech_after_a_look_is_addressed_to_pepper():
    latch = AddressedLatch(window_s=1.5)
    latch.gaze(10.0)
    assert latch.update(True, 11.0)
    assert latch.update(True, 20.0)              # looked away since: still the same speech
    assert not latch.update(False, 21.0)
    assert not latch.update(True, 22.0)          # new speech, no look for 12 s


def test_speech_without_a_look_is_not_addressed():
    assert not AddressedLatch(window_s=1.5).update(True, 5.0)
    assert AddressedLatch(window_s=1.5, required=False).update(True, 5.0)


def test_microphone_clock_places_a_chunk_between_messages():
    clock = MicrophoneClock(RATE)
    assert clock.at(5.0) == 0
    clock.heard(13650, 1365, 100.0)
    assert clock.at(100.04) == 13650 + 640
    assert clock.at(101.0) == 13650 + 1365       # never past the next message
    assert clock.at(99.0) == 13650


def test_microphone_clock_places_a_chunk_by_the_stamps():
    clock = MicrophoneClock(RATE)
    rng = np.random.default_rng(0)
    # Messages stamped by naoqi_driver about 30 ms after their last sample,
    # with a few ms of network jitter, and handled whenever speech_event gets to them
    for i in range(1, 30):
        clock.heard(1365 * i, 1365, now=100.0 + 0.3 * i,
                    stamp=50.03 + 1365 * i / RATE + rng.uniform(-0.005, 0.005))
    # A chunk stamped 1 s after sample 0 was heard: about sample 16000, however late handled
    assert abs(clock.at(now=999.0, stamp=51.03) - RATE) < 0.004 * RATE
    clock.reset()                                # a gap in the stream: back to handle times
    assert clock.at(now=999.0, stamp=51.03) == 1365 * 29 + 1365


def test_tracker_places_queued_chunks_before_the_next_message():
    # The node's reference and gaze callbacks run beside the microphone's:
    # they only queue, and the next microphone message takes the queue first
    tracker = VoiceTracker(LoudnessVad(0.012), activity_settings({}))
    message = np.zeros(1365, np.float32)
    tracker.microphone(message, [], now=0.0, stamp=10.0)
    tracker.reference(np.full(1600, 0.1, np.float32), RATE, now=0.05, stamp=10.5)
    tracker.gaze(0.05)
    assert not tracker.activity.timeline.utterances and tracker.latch.last_gaze is None
    tracker.microphone(message, [], now=0.1, stamp=10.085)
    (utterance,) = tracker.activity.timeline.utterances
    assert utterance.arrival == 1365 + RATE // 2      # 0.5 s after stamp 10.0, by the stamps
    assert tracker.latch.last_gaze == 0.05
    tracker.reference(np.full(1600, 0.1, np.float32), RATE, now=0.15, stamp=10.6)
    tracker.reset()                                   # a gap: what was queued is stale
    tracker.microphone(message, [], now=2.0, stamp=12.0)
    assert not tracker.activity.timeline.utterances
