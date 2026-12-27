"""Unit tests for speech_event_front_end: exact signals, no ROS, no recordings.

Each test pins down a property the speech_recognition node relies on: lossless reconstruction,
a distortionless beam toward the look direction, the white-noise-gain bound,
directivity where speech energy is, block-size independence, the
decimator's pass and stop bands, and hum removal (lines found and removed,
the rest of the spectrum kept, voices and white noise left alone).
"""

import numpy as np
import pytest

from speech_event import speech_event_front_end as dsp

CM = [dsp.CHANNEL_REAR_LEFT, dsp.CHANNEL_REAR_RIGHT,
      dsp.CHANNEL_FRONT_LEFT, dsp.CHANNEL_FRONT_RIGHT]   # naoqi_driver2's order
FREQS = dsp.stft_frequencies()
POS = dsp.array_positions(CM)


def bin_at(hz):
    return int(np.argmin(np.abs(FREQS - hz)))


def response_db(method, azimuth_deg, hz):
    """Beam response |w^H d| toward azimuth_deg at hz, dB re the look direction."""
    w = dsp.beamformer_weights(method, CM)
    d = dsp.steering_vectors(POS, np.radians(azimuth_deg), FREQS)
    k = bin_at(hz)
    return 20 * np.log10(abs(np.vdot(w[k], d[k])))


def plane_wave(sig, azimuth_deg):
    """Four microphone signals of a far-field source whose origin signal is sig (16 kHz)."""
    f = np.fft.rfftfreq(len(sig), 1.0 / dsp.OUTPUT_RATE)
    d = dsp.steering_vectors(POS, np.radians(azimuth_deg), f)
    return np.fft.irfft(np.fft.rfft(sig)[:, None] * d, len(sig), axis=0)


def test_none_reproduces_front_left_exactly():
    x = np.random.default_rng(0).standard_normal((8000, 4))
    y = dsp.StreamingEnhancer(dsp.beamformer_weights('none', CM)).process(x)
    lat = dsp.StreamingEnhancer.LATENCY
    np.testing.assert_allclose(y[lat:], x[:len(y) - lat, CM.index(dsp.CHANNEL_FRONT_LEFT)],
                               atol=1e-12)


@pytest.mark.parametrize('method', ['delay_and_sum', 'superdirective'])
def test_look_direction_passes_unchanged(method):
    s = np.random.default_rng(1).standard_normal(32000)
    y = dsp.StreamingEnhancer(dsp.beamformer_weights(method, CM)).process(plane_wave(s, 0.0))
    lat = dsp.StreamingEnhancer.LATENCY
    ref, out = s[2000:len(y) - lat - 2000], y[lat + 2000:len(y) - 2000]
    err_db = 10 * np.log10(np.sum((out - ref) ** 2) / np.sum(ref ** 2))
    assert err_db < -25.0, err_db


@pytest.mark.parametrize('method', ['delay_and_sum', 'superdirective'])
def test_weights_are_distortionless_in_every_bin(method):
    w = dsp.beamformer_weights(method, CM)
    d = dsp.steering_vectors(POS, 0.0, FREQS)
    np.testing.assert_allclose(np.sum(np.conj(w) * d, axis=1), 1.0, atol=1e-9)


@pytest.mark.parametrize('bound_db', [-10.0, -3.0, 0.0])
def test_superdirective_respects_the_white_noise_gain_bound(bound_db):
    w = dsp.beamformer_weights('superdirective', CM, min_wng_db=bound_db)
    wng_db = 10 * np.log10(dsp.white_noise_gain(w, dsp.steering_vectors(POS, 0.0, FREQS)))
    assert wng_db.min() >= bound_db - 0.05
    assert wng_db.max() <= 10 * np.log10(4) + 1e-6   # never above delay-and-sum


def test_delay_and_sum_white_noise_gain_is_four():
    w = dsp.beamformer_weights('delay_and_sum', CM)
    wng = dsp.white_noise_gain(w, dsp.steering_vectors(POS, 0.0, FREQS))
    np.testing.assert_allclose(wng, 4.0, rtol=1e-9)


def test_superdirective_rejects_the_side_where_delay_and_sum_cannot():
    # Below 1 kHz, where most speech energy is, a 7 cm array barely steers
    # with delay-and-sum. Superdirective can, at the price of amplifying
    # uncorrelated noise (white noise gain), so delay-and-sum is the default.
    assert response_db('delay_and_sum', 90, 500) > -1.5
    assert response_db('superdirective', 90, 500) < -10.0
    assert response_db('superdirective', 90, 1000) < -10.0
    assert response_db('superdirective', 180, 1000) < -4.0


def test_superdirective_directivity_beats_delay_and_sum_at_low_frequency():
    gamma = dsp.diffuse_coherence(POS, FREQS)
    d = dsp.steering_vectors(POS, 0.0, FREQS)

    def di_db(method, hz):
        w = dsp.beamformer_weights(method, CM)[bin_at(hz)]
        g = gamma[bin_at(hz)]
        return 10 * np.log10(abs(np.vdot(w, d[bin_at(hz)])) ** 2 / np.real(np.vdot(w, g @ w)))

    assert di_db('superdirective', 500) > 5.0
    assert di_db('delay_and_sum', 500) < 1.0


def chain(channel_map=CM, **kwargs):
    """A FrontEnd as a function: (n, channels) blocks on the int16 scale -> 16 kHz, +-1."""
    fe = dsp.FrontEnd(**kwargs)
    return lambda x: fe.process(np.asarray(x) / 32768.0, dsp.INPUT_RATE, channel_map)


def test_block_size_does_not_change_the_output():
    x = np.random.default_rng(2).standard_normal((48000, 4)) * 1000
    whole = chain()(x)
    p = chain()
    parts, i = [], 0
    for size in [4096, 1000, 3, 7777, 4096] * 20:
        if i >= len(x):
            break
        parts.append(p(x[i:i + size]))
        i += size
    pieces = np.concatenate(parts)
    n = min(len(whole), len(pieces))
    assert n > 15000
    np.testing.assert_allclose(pieces[:n], whole[:n], atol=1e-6)


@pytest.mark.parametrize('hz,low,high', [(300, 0.99, 1.01), (3000, 0.99, 1.01),
                                         (9000, 0.0, 0.01), (12000, 0.0, 0.01)])
def test_decimator_pass_and_stop_band(hz, low, high):
    t = np.arange(dsp.INPUT_RATE) / dsp.INPUT_RATE
    y = dsp.Decimator(1).process(np.sin(2 * np.pi * hz * t)[:, None])[2000:, 0]
    gain = np.sqrt(2 * np.mean(y ** 2))
    assert low <= gain <= high, gain


def test_decimator_returns_a_third_of_the_samples():
    d = dsp.Decimator(4)
    total = sum(d.process(np.zeros((4096, 4))).shape[0] for _ in range(30))
    assert total == 30 * 4096 // 3


def test_postfilter_lowers_stationary_noise_and_keeps_a_tone():
    rng = np.random.default_rng(3)
    t = np.arange(16000 * 6) / 16000.0
    noise = rng.standard_normal(t.size) * 0.05
    tone = np.where(t % 2 > 1.0, 0.5 * np.sin(2 * np.pi * 440 * t), 0.0)
    e = dsp.StreamingEnhancer(dsp.beamformer_weights('none', [dsp.CHANNEL_FRONT_LEFT]),
                              dsp.PostFilter())
    y = e.process((noise + tone)[:, None])[e.LATENCY:]
    x, t = (noise + tone)[:len(y)], t[:len(y)]
    quiet = (t % 2 < 1.0) & (t > 2)
    loud = (t % 2 > 1.2) & (t > 2)

    def db(v):
        return 10 * np.log10(np.mean(v ** 2))

    assert db(y[quiet]) - db(x[quiet]) < -8.0
    assert abs(db(y[loud]) - db(x[loud])) < 1.0


def test_unknown_inputs_are_refused():
    with pytest.raises(ValueError):
        dsp.beamformer_weights('mvdr', CM)
    with pytest.raises(ValueError):
        dsp.beamformer_weights('superdirective', CM + [dsp.CHANNEL_FRONT_LEFT + 1])
    with pytest.raises(ValueError):
        dsp.beamformer_weights('none', [dsp.CHANNEL_REAR_LEFT])


# ----------------------------------------------------------------------------
# Hum removal
# ----------------------------------------------------------------------------

FS = dsp.OUTPUT_RATE
HUM = ((50, 0.3), (171, 0.3), (343, 0.2), (4000, 0.05))   # as in Pepper's recordings


def hum_and_noise(seconds=12, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(FS * seconds) / FS
    noise = 0.02 * rng.standard_normal(t.size)
    return t, noise, sum(a * np.sin(2 * np.pi * f * t) for f, a in HUM)


def power_at(x, hz):
    from scipy.signal import welch
    f, p = welch(x, FS, nperseg=FS)
    return p[int(hz)]


def test_hum_lines_are_found_and_removed():
    t, noise, tones = hum_and_noise()
    h = dsp.HumRemover()
    y = np.concatenate([h.process(b) for b in np.array_split(noise + tones, 40)])
    assert h.frequencies() == [50.0, 171.0, 343.0, 4000.0]
    x, y = (noise + tones)[6 * FS:], y[6 * FS:]
    for hz, _ in HUM:
        assert 10 * np.log10(power_at(y, hz) / power_at(x, hz)) < -30.0, hz


def test_hum_removal_leaves_the_rest_of_the_spectrum():
    # Frozen at the lines above, the filter is linear: apply it to the noise
    # alone and compare away from the lines and above the high-pass.
    _, noise, _ = hum_and_noise()
    y = dsp.HumRemover(fixed_frequencies=[f for f, _ in HUM]).process(noise)
    from scipy.signal import welch
    f, p0 = welch(noise[FS:], FS, nperseg=FS)
    _, p1 = welch(y[FS:], FS, nperseg=FS)
    keep = f > 150
    for hz, _ in HUM:
        keep &= np.abs(f - hz) > 10
    assert abs(10 * np.log10(p1[keep].sum() / p0[keep].sum())) < 0.2


def test_a_moving_voice_is_not_mistaken_for_hum():
    rng = np.random.default_rng(4)
    t = np.arange(FS * 12) / FS
    voice = 0.3 * np.sin(2 * np.pi * np.cumsum(180 + 60 * np.sin(2 * np.pi * 0.7 * t)) / FS)
    h = dsp.HumRemover()
    for b in np.array_split(voice + 0.02 * rng.standard_normal(t.size), 40):
        h.process(b)
    assert h.frequencies() == []


def test_white_noise_gives_no_lines():
    h = dsp.HumRemover()
    for b in np.array_split(np.random.default_rng(5).standard_normal(FS * 12), 30):
        h.process(b)
    assert h.frequencies() == []


def test_hum_removal_is_block_size_independent():
    _, noise, tones = hum_and_noise(seconds=10)
    x = noise + tones
    a = dsp.HumRemover().process(x)
    h = dsp.HumRemover()
    parts, i = [], 0
    for size in [1365, 1366, 7, 4000, 16000] * 40:
        if i >= len(x):
            break
        parts.append(h.process(x[i:i + size]))
        i += size
    np.testing.assert_allclose(np.concatenate(parts), a, atol=1e-9)


def test_set_frequencies_keeps_the_state_of_a_line_that_stays():
    _, noise, tones = hum_and_noise(seconds=4)
    x = noise + tones
    ref = dsp.HumRemover(fixed_frequencies=[171.0]).process(x)
    h = dsp.HumRemover(fixed_frequencies=[171.0])
    first = h.process(x[:FS * 2])
    h.set_frequencies([171.0])          # same line again: no restart
    np.testing.assert_allclose(np.concatenate([first, h.process(x[FS * 2:])]), ref, atol=1e-12)


def test_front_end_applies_hum_removal_last():
    rng = np.random.default_rng(6)
    x = rng.standard_normal((48000 * 2, 4)) * 1000
    plain = chain()(x)
    hum = chain(hum=dict(fixed_frequencies=[171.0]))(x)
    expected = dsp.HumRemover(fixed_frequencies=[171.0]).process(
        plain.astype(np.float64) * 32768.0) / 32768.0
    np.testing.assert_allclose(hum, expected, atol=1e-5)


def test_postfilter_gain_is_what_process_applies():
    spec = np.random.default_rng(7).standard_normal(257) + 0j
    a, b = dsp.PostFilter(), dsp.PostFilter()
    np.testing.assert_allclose(a.process(spec), b.gain(spec) * spec)


# ----------------------------------------------------------------------------
# FrontEnd: what the speech_recognition node calls per AudioBuffer
# ----------------------------------------------------------------------------

HUM_ARGS = dict(highpass_hz=70.0, max_frequency_hz=7500.0, min_prominence_db=10.0,
                bandwidth_hz=4.0, max_lines=20, fixed_frequencies=None)


def messages(x, size=4096):
    """Split (n, 4) int16 frames into messages as microphones() gives them: (size, 4), +-1."""
    return [x[i:i + size] / 32768.0 for i in range(0, len(x), size)]


def test_front_end_per_message_equals_one_block():
    x = (np.random.default_rng(8).standard_normal((48000 * 2, 4)) * 1000).astype(np.int16)
    fe = dsp.FrontEnd(hum=HUM_ARGS)
    out = np.concatenate([fe.process(m, 48000, CM) for m in messages(x)])
    ref = chain(hum=HUM_ARGS)(x)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, ref[:len(out)], atol=1e-6)


def test_front_end_bypasses_audio_it_cannot_beamform():
    fe = dsp.FrontEnd()
    assert fe.process(np.zeros((4096, 4)), 16000, CM) is None
    assert fe.process(np.zeros((4096, 2)), 48000, [dsp.CHANNEL_FRONT_LEFT, 1]) is None
    assert dsp.FrontEnd('none').process(np.zeros((4096, 1)), 48000,
                                        [dsp.CHANNEL_REAR_LEFT]) is None
    assert fe.process(np.zeros((4096, 0)), 48000, []) is None
    # and recovers when usable audio arrives
    assert fe.process(np.zeros((4096, 4)), 48000, CM).size > 0


def test_front_end_restarts_on_a_new_channel_order():
    x = (np.random.default_rng(9).standard_normal((4096 * 6, 4)) * 1000).astype(np.int16)
    fe = dsp.FrontEnd()
    for m in messages(x[:4096 * 3]):
        fe.process(m, 48000, CM)
    swapped = CM[::-1]
    out = np.concatenate([fe.process(m, 48000, swapped) for m in messages(x[4096 * 3:])])
    ref = chain(swapped)(x[4096 * 3:])
    np.testing.assert_allclose(out, ref[:len(out)], atol=1e-6)


def test_front_end_refuses_an_unknown_beamformer():
    with pytest.raises(ValueError):
        dsp.FrontEnd(beamformer='mvdr')


def test_front_end_reports_hum_lines():
    assert dsp.FrontEnd().hum_frequencies() == []
    fe = dsp.FrontEnd(hum=dict(HUM_ARGS, fixed_frequencies=[171.0]))
    fe.process(np.zeros((4096, 4)), 48000, CM)
    assert fe.hum_frequencies() == [171.0]
