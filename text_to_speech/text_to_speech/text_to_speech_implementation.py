"""text_to_speech_implementation.py

Implements the synthesis, audio-conversion, and playback helpers used by the
text_to_speech_application LifecycleNode.

The module-level helpers cover sentence splitting, duration estimation,
Kokoro-82M and ElevenLabs speech synthesis, WAV/PCM audio conversion and
resampling for Pepper's onboard speakers, and local playback via
sounddevice (AudioPlayer). Configuration is declared as ROS2 parameters by
TextToSpeechNode itself (see text_to_speech_application.py).

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: April 2025
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import io
import math
import re
import threading
import time
from typing import Callable, Generator, Iterator, List, Optional, Tuple, Union

import numpy as np
import rclpy.logging

logger = rclpy.logging.get_logger("text_to_speech")

# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


# NAOqi's inline speech tags, e.g. \pau=150\ (pause), \rspd=85\ (speed),
# \mrk=1\ (bookmark), \rst\ (reset). conversation_manager writes them for
# Pepper's own voice; other engines would read them out.
NAOQI_TAG = re.compile(r"\\[A-Za-z]+(?:=[^\\\s]*)?\\")


def strip_naoqi_tags(text: str) -> str:
    """Remove NAOqi inline speech tags and the extra spaces they leave."""
    return re.sub(r"\s{2,}", " ", NAOQI_TAG.sub(" ", text)).strip()


def volume_scale(requested: float) -> float:
    """
    Return a TTS goal's volume_scale as a factor for the configured volume.

    0 (unset) and anything not above 0 mean the configured volume (1.0);
    values above 1 are capped at 1: the scale only makes Pepper quieter.
    """
    if not requested or requested <= 0.0 or requested != requested:   # NaN
        return 1.0
    return min(float(requested), 1.0)


AGE_GROUPS = ("child", "older")


def age_setting(age_group: str, adult: float, by_age: dict) -> float:
    """
    Return the voice setting for a TTS goal's age_group.

    *by_age* maps "child" and "older" to their values; any other age group
    ("", "adult", or unknown) gets *adult*, the configured setting.
    """
    return float(by_age.get(age_group, adult)) if age_group in AGE_GROUPS else float(adult)


def skips_language(engine: str, language: str) -> bool:
    """True if *engine* cannot say text in *language*: Kokoro has no Kinyarwanda."""
    return engine.startswith("kokoro") and (language or "").strip().lower() == "rw"


def loudness_percent(value) -> float:
    """A loudness as a percentage of the configured volume, within 0-100."""
    return max(0.0, min(100.0, float(value)))


def culture_loudness(path: str) -> Optional[float]:
    """
    The culture knowledge base's expression_loudness (CSSR4Africa D1.2: the
    loudness of Pepper's voice, 0-100), or None if the file or the value is
    missing.
    """
    import yaml
    try:
        with open(path, "r", encoding="utf-8") as f:
            value = (yaml.safe_load(f) or {}).get("expression_loudness")
        return None if value is None else loudness_percent(value)
    except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError):
        return None


class LoudnessRamp:
    """
    Pepper's loudness, a percentage of the configured volume, that moves to a
    new value linearly over *ramp_s* rather than jumping (set while
    speaking: no sudden step in the voice). Thread-safe.
    """

    def __init__(self, loudness: float = 100.0, ramp_s: float = 0.5,
                 clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self.ramp_s = max(0.0, ramp_s)
        self._start = self._target = loudness_percent(loudness)
        self._t0 = clock()

    def jump(self, loudness: float) -> None:
        """Set the loudness at once (at configure, before any speech)."""
        with self._lock:
            self._start = self._target = loudness_percent(loudness)

    def set(self, loudness: float) -> None:
        """Move to *loudness* over ramp_s from where the loudness is now."""
        now = self._clock()
        with self._lock:
            self._start = self._value(now)
            self._target = loudness_percent(loudness)
            self._t0 = now

    @property
    def target(self) -> float:
        """The loudness being moved to."""
        with self._lock:
            return self._target

    def value(self) -> float:
        """The loudness now, in percent."""
        now = self._clock()
        with self._lock:
            return self._value(now)

    def scale(self) -> float:
        """The loudness now, as a factor for the configured volume."""
        return self.value() / 100.0

    def _value(self, now: float) -> float:
        if self.ramp_s <= 0.0 or now - self._t0 >= self.ramp_s:
            return self._target
        part = max(0.0, (now - self._t0) / self.ramp_s)
        return self._start + (self._target - self._start) * part


Volume = Union[float, Callable[[], float]]


def volume_now(volume: Volume) -> float:
    """A volume given as a number, or as a function read for each chunk (a ramp)."""
    return float(volume()) if callable(volume) else float(volume)


def gain_from_db(db: float) -> float:
    """A level change in dB as an amplitude factor (-6 dB: about half)."""
    return 10.0 ** (float(db) / 20.0)


# Where the soft limiter starts: -1 dBFS. Below it, samples pass unchanged.
LIMIT_KNEE = 0.89


def soft_limit(audio: np.ndarray, knee: float = LIMIT_KNEE) -> np.ndarray:
    """
    Keep *audio* (1.0 = full scale) within full scale without hard clipping.

    Samples up to *knee* pass unchanged; louder ones are bent smoothly towards
    full scale (tanh), so a loud syllable after a gain is rounded off instead
    of cut flat, which is heard as distortion.
    """
    audio = np.asarray(audio, dtype=np.float32)
    over = np.abs(audio) > knee
    if not over.any():
        return audio
    out = audio.copy()
    room = 1.0 - knee
    out[over] = np.sign(audio[over]) * (knee + room * np.tanh((np.abs(audio[over]) - knee) / room))
    return out


def to_int16(audio: np.ndarray) -> np.ndarray:
    """Float audio (1.0 = full scale), soft-limited, as int16 samples."""
    return (soft_limit(audio) * 32767).astype(np.int16)


def subtitle_message(sentence: str) -> str:
    """
    The tablet page's message (tablet_display) showing *sentence* as the
    subtitle; "" clears it. NAOqi's inline tags are left out.
    """
    import json
    return json.dumps({"subtitle": strip_naoqi_tags(sentence)}, ensure_ascii=False)


def naoqi_volume_tag(scale: float) -> str:
    r"""
    Return the NAOqi inline tag that speaks the text at *scale* of the volume.

    Empty at full volume, so the text NAOqi gets is unchanged then.
    ALTextToSpeech's \vol= tag takes a percentage.
    """
    if scale >= 1.0:
        return ""
    return f"\\vol={max(0, min(100, round(100.0 * scale)))}\\ "


def split_into_sentences(text: str) -> list:
    """Split *text* into individual sentences at .!? boundaries."""
    parts = SENTENCE_BOUNDARY.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# Duration estimation  (naoqi_ros backend)
# ---------------------------------------------------------------------------

def estimate_duration(text: str, chars_per_second: float, speech_padding_s: float) -> float:
    """Estimate how long Pepper will take to speak *text* (seconds)."""
    return max(1.0, len(text) / chars_per_second) + speech_padding_s


# ---------------------------------------------------------------------------
# Kokoro-82M synthesis
# ---------------------------------------------------------------------------

kokoro_pipeline = None
kokoro_pipeline_lock = threading.Lock()


def getkokoro_pipeline():
    """Return (and lazily load) the shared KPipeline instance."""
    global kokoro_pipeline
    if kokoro_pipeline is not None:
        return kokoro_pipeline
    with kokoro_pipeline_lock:
        if kokoro_pipeline is None:
            try:
                from kokoro import KPipeline  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "Kokoro-82M is not installed.\n"
                    "  pip install kokoro soundfile sounddevice\n"
                    "  sudo apt-get install espeak-ng"
                ) from exc
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Loading Kokoro-82M model on {device} (first call only)…")
            try:
                kokoro_pipeline = KPipeline(lang_code="a", device=device)
            except Exception as exc:
                if device == "cuda" and (
                    "cuda" in str(exc).lower() or "cudnn" in str(exc).lower()
                ):
                    logger.warn(f"CUDA failed ({exc}); falling back to CPU.")
                    kokoro_pipeline = KPipeline(lang_code="a", device="cpu")
                else:
                    raise
            logger.info(f"Kokoro-82M loaded on {device}.")
    return kokoro_pipeline


def synthesize_kokoro(
    text: str, voice: str, sample_rate: int, speed: float = 1.0,
    words: Optional[list] = None,
) -> np.ndarray:
    """
    Synthesise *text* with Kokoro-82M at *speed* (1.0 normal, below 1 slower).

    Returns a float32 numpy array at *sample_rate* Hz.
    The model is loaded once and cached for the process lifetime.
    *words*, if given, gets each word's (text, start_s, end_s) in the audio:
    Kokoro times its tokens from its own duration prediction, at no extra
    cost (co-speech gestures place a word's gesture with them).
    """
    pipeline = getkokoro_pipeline()

    chunks = []
    offset_s = 0.0
    for result in pipeline(text, voice=voice, speed=speed):
        _, _, audio_chunk = result
        if audio_chunk is None:
            continue
        audio_chunk = np.asarray(audio_chunk, dtype=np.float32)
        if words is not None:
            for token in getattr(result, "tokens", None) or []:
                start, end = getattr(token, "start_ts", None), getattr(token, "end_ts", None)
                if start is not None and end is not None:
                    words.append((token.text, offset_s + start, offset_s + end))
        chunks.append(audio_chunk)
        offset_s += len(audio_chunk) / 24_000     # Kokoro's own rate

    if not chunks:
        return np.zeros(0, dtype=np.float32)

    audio = np.concatenate(chunks)

    kokoro_native_rate = 24_000
    if kokoro_native_rate != sample_rate:
        from scipy.signal import resample_poly
        gcd = math.gcd(kokoro_native_rate, sample_rate)
        audio = resample_poly(
            audio, sample_rate // gcd, kokoro_native_rate // gcd
        ).astype(np.float32)

    return audio


def audio_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Encode a float32 numpy array as PCM-16 WAV and return the raw bytes."""
    import soundfile as sf  # type: ignore
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, subtype="PCM_16", format="WAV")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Robot audio helpers  (kokoro_pepper / elevenlabs_pepper backends)
# ---------------------------------------------------------------------------

ROBOT_RATE = 48_000
ROBOT_CHUNK_FRAMES = 16_384  # driver hard cap
STREAM_LEAD_S = 0.15         # streamed audio queued on Pepper ahead of playback


class StreamPacer:
    """Send streamed audio on a schedule, a little ahead of Pepper's playback.

    Sleeping each chunk's length after sending it added the send's own time
    (15-25 ms) to every chunk: the stream fell about 5 % behind, Pepper's
    buffer ran dry every few seconds and it paused about 0.25 s to refill
    (measured on Pepper, 2026-12-23). Pacing on the clock from the first
    send keeps *lead_s* of audio queued on Pepper instead.
    """

    def __init__(self, lead_s=STREAM_LEAD_S, clock=time.monotonic):
        """Start with nothing sent; *clock* returns seconds."""
        self.lead_s = lead_s
        self.clock = clock
        self.t0 = None
        self.sent_s = 0.0

    def sent(self, seconds):
        """Note a chunk of *seconds* of audio sent now."""
        if self.t0 is None:
            self.t0 = self.clock()
        self.sent_s += seconds

    def wait(self):
        """Return how long to sleep before sending the next chunk."""
        if self.t0 is None:
            return 0.0
        return max(0.0, self.t0 + self.sent_s - self.lead_s - self.clock())

    def remaining(self):
        """Return how long until everything sent so far has played."""
        if self.t0 is None:
            return 0.0
        return max(0.0, self.t0 + self.sent_s - self.clock())


def prepare_stream_audio(
    wav_bytes: bytes,
    stream_volume: Volume = 1.0,
) -> Iterator[Tuple[List[int], float]]:
    """
    Decode WAV bytes, resample to ROBOT_RATE stereo int16, and yield
    ``(audio_list, wait_time)`` pairs ready for send_audio_buffer.

    ``stream_volume`` is a number, or a function read for each chunk (so a
    loudness change ramps within the sentence).

    ``audio_list`` is a ``List[int]`` of raw bytes (as unsigned ints).
    ``wait_time``  is how long to sleep before sending the next chunk.
    """
    import soundfile as sf  # type: ignore
    from scipy.signal import resample_poly

    audio, src_rate = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]

    if src_rate != ROBOT_RATE:
        _g = math.gcd(src_rate, ROBOT_RATE)
        audio = resample_poly(audio, ROBOT_RATE // _g, src_rate // _g).astype(np.float32)

    stereo = np.column_stack([audio, audio]).flatten()

    max_chunk = ROBOT_CHUNK_FRAMES * 2          # stereo int16 samples per send
    bytes_per_second = ROBOT_RATE * 2 * 2       # 48 kHz × 2 ch × 2 B

    offset = 0
    while offset < len(stereo):
        chunk = to_int16(stereo[offset: offset + max_chunk] * volume_now(stream_volume))
        wait_time = max(0.01, chunk.nbytes / bytes_per_second - 0.01)
        yield list(chunk.tobytes()), wait_time
        offset += max_chunk


def iter_robot_chunks(
    gen,
    api_rate: int,
    stream_volume: Volume = 1.0,
) -> Iterator[Tuple[List[int], float]]:
    """
    Accumulate streaming float32 chunks (at *api_rate*), resample to
    ROBOT_RATE stereo int16 on aligned ROBOT_CHUNK_FRAMES boundaries, and
    yield ``(audio_list, wait_time)`` pairs ready for send_audio_buffer.
    ``stream_volume`` is a number, or a function read for each chunk.

    Resampling on aligned boundaries avoids click artifacts that occur when
    each tiny API chunk is resampled independently.
    """
    from scipy.signal import resample_poly

    _g = math.gcd(api_rate, ROBOT_RATE)
    src_frames_per_chunk = ROBOT_CHUNK_FRAMES * api_rate // ROBOT_RATE
    up, down = ROBOT_RATE // _g, api_rate // _g

    def _flush(src_buf: np.ndarray) -> Tuple[List[int], float]:
        """Resample one buffered chunk to the robot rate and return it."""
        resampled = resample_poly(src_buf, up, down).astype(np.float32)
        stereo = to_int16(
            np.column_stack([resampled, resampled]).flatten() * volume_now(stream_volume))
        duration = len(stereo) // 2 / ROBOT_RATE
        return list(stereo.tobytes()), max(0.01, duration - 0.01)

    buf = np.zeros(0, dtype=np.float32)
    for chunk in gen:
        buf = np.concatenate([buf, chunk])
        while len(buf) >= src_frames_per_chunk:
            yield _flush(buf[:src_frames_per_chunk])
            buf = buf[src_frames_per_chunk:]

    if len(buf) > 0:
        yield _flush(buf)


def collect_and_resample(gen, src_rate: int, target_rate: int) -> np.ndarray:
    """Drain *gen*, concatenate chunks, and resample to *target_rate*."""
    from scipy.signal import resample_poly

    chunks = list(gen)
    if not chunks:
        return np.zeros(0, dtype=np.float32)

    audio = np.concatenate(chunks)
    if src_rate != target_rate:
        _g = math.gcd(src_rate, target_rate)
        audio = resample_poly(
            audio, target_rate // _g, src_rate // _g
        ).astype(np.float32)

    return audio


def resample_chunks(gen, src_rate: int, target_rate: int) -> Generator[np.ndarray, None, None]:
    """Yield resampled float32 chunks from *gen* (no-op if rates match)."""
    if src_rate == target_rate:
        yield from gen
        return

    from scipy.signal import resample_poly

    _g = math.gcd(src_rate, target_rate)
    _up, _down = target_rate // _g, src_rate // _g
    for chunk in gen:
        yield resample_poly(chunk, _up, _down).astype(np.float32)


# ---------------------------------------------------------------------------
# ElevenLabs synthesis  (streaming + batch)
# ---------------------------------------------------------------------------

# Supported PCM output rates by ElevenLabs API
ELEVENLABS_PCM_RATES = {16000, 22050, 24000, 44100}


def elevenlabs_client(api_key: str):
    """Construct an ElevenLabs API client.

    Args:
        api_key (str): ElevenLabs API key.

    Returns:
        elevenlabs.client.ElevenLabs: Client for the streaming/batch TTS calls.

    Raises:
        RuntimeError: If the ElevenLabs SDK is not installed.
    """
    try:
        from elevenlabs.client import ElevenLabs  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "ElevenLabs SDK is not installed.\n"
            "  pip install elevenlabs"
        ) from exc
    return ElevenLabs(api_key=api_key)


def stream_elevenlabs(
    text: str,
    voice_id: str,
    api_key: str,
    model_id: str = "eleven_turbo_v2_5",
    sample_rate: int = 24000,
    stability: float = 0.5,
    similarity_boost: float = 0.75,
    style: float = 0.0,
    speed: float = 1.0,
):
    """
    Stream audio from ElevenLabs as an iterator of float32 numpy chunks.

    Returns ``(generator, api_rate)``.  Each yielded chunk is a float32 array
    at *api_rate* Hz (the nearest PCM rate the API supports to *sample_rate*).
    The caller is responsible for resampling if api_rate ≠ the target rate.

    Audio starts arriving within ~200 ms (TTFA = first API chunk).

    Requires:  pip install elevenlabs
    """
    from elevenlabs import VoiceSettings
    api_rate = min(ELEVENLABS_PCM_RATES, key=lambda r: abs(r - sample_rate))
    api_rate = min(ELEVENLABS_PCM_RATES, key=lambda r: abs(r - sample_rate))

    def _gen():
        """Yield PCM chunks from the ElevenLabs streaming endpoint."""
        client = elevenlabs_client(api_key)
        logger.info(
            f"ElevenLabs stream: voice={voice_id}, model={model_id}, "
            f"format=pcm_{api_rate}, speed={speed}, stability={stability}"
        )
        for raw in client.text_to_speech.convert(
            voice_id=voice_id,
            text=text,
            model_id=model_id,
            output_format=f"pcm_{api_rate}",
            voice_settings=VoiceSettings(
                stability=stability,
                similarity_boost=similarity_boost,
                style=style,
                speed=speed,
            ),
        ):
            if raw:
                yield np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    return _gen(), api_rate


def stream_elevenlabs_timed(
    text: str,
    voice_id: str,
    api_key: str,
    model_id: str = "eleven_turbo_v2_5",
    sample_rate: int = 24000,
    stability: float = 0.5,
    similarity_boost: float = 0.75,
    style: float = 0.0,
    speed: float = 1.0,
):
    """
    Stream a whole text from ElevenLabs with the time each character is spoken.

    One request for the whole text: no gap between sentences, and the voice
    phrases across them. Returns ``(generator, api_rate)``; the generator
    yields ``(audio, char_start_times)`` pairs: float32 audio at *api_rate*
    (possibly empty), and either None or the start times (seconds from the
    start of the audio) of the next characters of *text*, in order.
    SentenceTimeline turns these into sentence start times.
    """
    import base64

    from elevenlabs import VoiceSettings
    api_rate = min(ELEVENLABS_PCM_RATES, key=lambda r: abs(r - sample_rate))

    def _gen():
        """Yield (audio, char start times) from the timestamped streaming endpoint."""
        client = elevenlabs_client(api_key)
        logger.info(
            f"ElevenLabs timed stream: voice={voice_id}, model={model_id}, "
            f"format=pcm_{api_rate}, speed={speed}, stability={stability}, {len(text)} chars"
        )
        for chunk in client.text_to_speech.stream_with_timestamps(
            voice_id=voice_id,
            text=text,
            model_id=model_id,
            output_format=f"pcm_{api_rate}",
            voice_settings=VoiceSettings(
                stability=stability,
                similarity_boost=similarity_boost,
                style=style,
                speed=speed,
            ),
        ):
            raw = base64.b64decode(chunk.audio_base_64) if chunk.audio_base_64 else b""
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            alignment = chunk.alignment
            starts = list(alignment.character_start_times_seconds) if alignment else None
            yield audio, starts

    return _gen(), api_rate


class SentenceTimeline:
    """Where each sentence of a text starts in its synthesised audio.

    Built from the text and its sentences; fed the per-character start
    times that come with the audio (stream_elevenlabs_timed), possibly in
    several pieces. due(position) returns, once each, the sentences whose
    first character has been reached at that playback position.
    """

    def __init__(self, text: str, sentences: List[str]):
        """Locate each sentence's first character in *text*."""
        self.sentences = []   # [(char offset, sentence)]
        pos = 0
        for sentence in sentences:
            offset = text.find(sentence, pos)
            if offset < 0:   # not found verbatim: keep the order, guess the place
                offset = pos
            self.sentences.append((offset, sentence))
            pos = offset + len(sentence)
        self.char_starts: List[float] = []
        self.next = 0

    def add_alignment(self, char_start_times) -> None:
        """Append the start times of the next characters."""
        self.char_starts.extend(float(t) for t in char_start_times)

    def feed(self, chunks):
        """Pass the audio of (audio, char start times) pairs on, recording the times."""
        for audio, starts in chunks:
            if starts:
                self.add_alignment(starts)
            if len(audio):
                yield audio

    def start_time(self, index: int) -> Optional[float]:
        """Seconds into the audio where sentence *index* starts, or None if not known yet."""
        offset = self.sentences[index][0]
        if offset < len(self.char_starts):
            return self.char_starts[offset]
        return 0.0 if index == 0 else None

    def remaining(self) -> bool:
        """True while a sentence has not been returned by due()."""
        return self.next < len(self.sentences)

    def due(self, position_s: float) -> List[str]:
        """Sentences that start at or before *position_s* and were not returned before."""
        out = []
        while self.next < len(self.sentences):
            start = self.start_time(self.next)
            if start is None or start > position_s:
                break
            out.append(self.sentences[self.next][1])
            self.next += 1
        return out


def synthesize_elevenlabs(
    text: str,
    voice_id: str,
    api_key: str,
    sample_rate: int,
    model_id: str = "eleven_turbo_v2_5",
) -> np.ndarray:
    """
    Batch-synthesise *text* via the ElevenLabs API (collects full audio).

    Returns a float32 numpy array at *sample_rate* Hz.
    For lower latency use stream_elevenlabs() instead.

    Requires:  pip install elevenlabs
    """
    gen, api_rate = stream_elevenlabs(
        text, voice_id, api_key, model_id=model_id, sample_rate=sample_rate
    )
    chunks = list(gen)
    if not chunks:
        return np.zeros(0, dtype=np.float32)

    audio = np.concatenate(chunks)

    if api_rate != sample_rate:
        from scipy.signal import resample_poly
        g = math.gcd(api_rate, sample_rate)
        audio = resample_poly(
            audio, sample_rate // g, api_rate // g
        ).astype(np.float32)

    return audio


# ---------------------------------------------------------------------------
# Local audio playback via sounddevice  (kokoro_local backend)
# ---------------------------------------------------------------------------

class AudioPlayer:
    """
    Plays a float32 audio array through sounddevice in 50 ms chunks
    so that stop() interrupts within ~50 ms from any thread.
    """

    CHUNK_DURATION_S = 0.05

    def __init__(self, sample_rate: int, output_device: Optional[int] = None):
        """Configure the output stream.

        Args:
            sample_rate (int): Playback sample rate (Hz).
            output_device (Optional[int]): sounddevice output device index;
                None or a negative value selects the system default.
        """
        self.sample_rate = sample_rate
        self.output_device = (
            None if (output_device is None or output_device < 0) else output_device
        )
        self._stop_event = threading.Event()

    def play(self, audio: np.ndarray) -> bool:
        """
        Play *audio* synchronously.

        Returns True on natural completion, False if interrupted by stop().
        """
        if len(audio) == 0:
            return True

        self._stop_event.clear()
        chunk_size = int(self.sample_rate * self.CHUNK_DURATION_S)

        try:
            import sounddevice as sd  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "sounddevice is not installed.  Run:  pip install sounddevice"
            ) from exc

        device_kw = {} if self.output_device is None else {"device": self.output_device}
        try:
            with sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                **device_kw,
            ) as stream:
                pos = 0
                while pos < len(audio):
                    if self._stop_event.is_set():
                        return False
                    chunk = audio[pos: pos + chunk_size].reshape(-1, 1)
                    stream.write(chunk)
                    pos += chunk_size
        except Exception as exc:
            logger.error(f"AudioPlayer error: {exc}")
            return False

        return True

    def play_chunks(self, chunks) -> bool:
        """
        Stream an iterable of float32 arrays through one OutputStream.

        Audio starts playing as soon as the first chunk arrives.
        Returns True on natural completion, False if interrupted by stop().
        """
        self._stop_event.clear()

        try:
            import sounddevice as sd  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "sounddevice is not installed.  Run:  pip install sounddevice"
            ) from exc

        device_kw = {} if self.output_device is None else {"device": self.output_device}
        try:
            with sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                **device_kw,
            ) as stream:
                for chunk in chunks:
                    if self._stop_event.is_set():
                        return False
                    if len(chunk) > 0:
                        stream.write(chunk.reshape(-1, 1))
        except Exception as exc:
            logger.error(f"AudioPlayer.play_chunks error: {exc}")
            return False

        return True

    def stop(self):
        """Interrupt playback at the next chunk boundary (~50 ms)."""
        self._stop_event.set()
