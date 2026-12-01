"""remote_dialogue_vad.py

Voice activity detection on the robot: the voice server has none, so the
robot cuts each utterance out of the filtered 16 kHz stream and sends only
that, the same segment speech_event hands to Whisper.

  SileroVad        Silero VAD (ONNX, CPU): speech probability per 512-sample
                   (32 ms) chunk. A copy of speech_event's OnnxWrapper.
  SpeechSegmenter  speech_event's segmentation (speech_event_implementation.py,
                   process_vad_chunk / finalize_speech_segment), as a state
                   machine that returns events instead of transcribing:
                     ('start', audio)   speech began: the lookback audio (up
                                        to pre_speech_ms before the chunk that
                                        started it) and that chunk
                     ('audio', audio)   the next chunk of the segment
                     ('end', reason)    segment complete: 'silence',
                                        'max_duration' or 'audio_gap'
                     ('cancel', reason) segment dropped: 'too_short' (under
                                        min_speech_s, as speech_event ignores
                                        it) or 'stopped' (abort())

Two-threshold hysteresis: speech starts when the probability reaches
speech_threshold, and ends after min_silence_ms of chunks below
neg_threshold (chunks in between continue the segment). A segment is capped
at max_speech_s. While no segment is open, audio whose raw front-left level
is below the intensity gate skips the VAD (it still goes into the lookback).
The segment's duration, compared with min_speech_s, includes the lookback
and the closing silence, as in speech_event.

The lookback is speech_event's pre-speech ring: the last pre_speech_ms of
audio from before the chunk that started speech, in order. Every chunk goes
into it after the VAD has seen it, in every state, and starting speech does
not empty it, so an utterance that starts soon after the previous one ended
begins with that one's last audio, as in speech_event. It is emptied only
when the stream breaks (finish) or the microphone gate closes (reset/abort).

Push the front end's float output, as remote_dialogue_implementation does,
not audio already rounded to 16 bits: on the same float audio the segments
equal speech_event's sample for sample, while rounding first moves
probabilities near the thresholds and with them the utterance's ends.

No ROS dependency, so it is unit-tested directly.

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: November 30, 2026
Version: v1.0

Copyright (C) 2026 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

from collections import deque

import numpy as np

SAMPLE_RATE = 16000
CHUNK = 512   # Silero's chunk at 16 kHz: 32 ms


class SileroVad:
    """Silero VAD (ONNX Runtime, CPU): speech probability of a 512-sample chunk.

    Keeps the model's recurrent state and 64-sample context across calls;
    reset() clears them between segments.
    """

    def __init__(self, path):
        """Load the model at `path` (silero_vad.onnx); raises if it cannot."""
        import onnxruntime   # only here, so the segmenter's tests need no runtime
        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            path, providers=['CPUExecutionProvider'], sess_options=opts)
        self.reset()

    def reset(self):
        """Zero the recurrent state and context."""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)

    def __call__(self, chunk):
        """Speech probability of one 512-sample float chunk at 16 kHz (+-1)."""
        x = np.asarray(chunk, dtype=np.float32).reshape(1, -1)
        x = np.concatenate([self._context, x], axis=1)
        out, self._state = self.session.run(
            None, {'input': x, 'state': self._state,
                   'sr': np.array(SAMPLE_RATE, dtype='int64')})
        self._context = x[:, -64:]
        return float(out.squeeze())


class SpeechSegmenter:
    """speech_event's VAD segmentation, returning start/audio/end/cancel events."""

    def __init__(self, vad, speech_threshold=0.7, neg_threshold=0.35, min_silence_ms=800,
                 min_speech_s=0.3, max_speech_s=10.0, pre_speech_ms=200):
        """Bind a VAD (callable chunk -> probability, with reset()) and its settings."""
        self.vad = vad
        self.speech_threshold = float(speech_threshold)
        self.neg_threshold = float(neg_threshold)
        # Integer chunk counts, computed as speech_event does.
        self.min_silence_chunks = int((min_silence_ms / 1000.0) * SAMPLE_RATE / CHUNK)
        self.max_chunks = int(max_speech_s * SAMPLE_RATE / CHUNK)
        self.min_speech_samples = min_speech_s * SAMPLE_RATE
        self.pre_samples = int((pre_speech_ms / 1000.0) * SAMPLE_RATE)
        self.history = deque(maxlen=self.pre_samples)   # maxlen 0: no lookback
        self.pending = np.zeros(0, dtype=np.float32)
        self.active = False
        self.silence_chunks = 0
        self.chunk_count = 0
        self.samples = 0
        self.last_probability = 0.0

    def reset(self):
        """Forget everything: open segment, lookback, partial chunk, VAD state.

        For when the audio stops being the visitor's (the microphone gate
        closed); an open segment is dropped without an event, so call abort()
        first to tell the server.
        """
        self.history.clear()
        self.pending = np.zeros(0, dtype=np.float32)
        self.active = False
        self.silence_chunks = 0
        self.chunk_count = 0
        self.samples = 0
        self.vad.reset()

    def abort(self):
        """Drop an open segment: [('cancel', 'stopped')], or [] if none is open."""
        events = [('cancel', 'stopped')] if self.active else []
        self.reset()
        return events

    def finish(self, reason):
        """Close an open segment now (e.g. the audio stopped): its end or cancel event."""
        if not self.active:
            return []
        events = self._finalize(reason)
        self.history.clear()
        self.pending = np.zeros(0, dtype=np.float32)
        return events

    def push(self, audio, intense=True):
        """Feed 16 kHz float audio; returns the events it completes, in order.

        Args:
            audio: float samples at 16 kHz, +-1 (the audio sent to the server)
            intense: the message's raw front-left level passed the intensity
                gate. Ignored while a segment is open.
        """
        audio = np.asarray(audio, dtype=np.float32)
        if not self.active and not intense:
            # Too quiet for the VAD: lookback only, in order (a partial chunk
            # waiting for the VAD came first).
            self.history.extend(self.pending)
            self.history.extend(audio)
            self.pending = np.zeros(0, dtype=np.float32)
            return []
        self.pending = np.concatenate([self.pending, audio])
        events = []
        while self.pending.size >= CHUNK:
            chunk = self.pending[:CHUNK]
            self.pending = self.pending[CHUNK:]
            events += self._chunk(chunk)
        return events

    def _chunk(self, chunk):
        events = self._classify(chunk)
        # As speech_event's feed_vad: every chunk joins the lookback once the
        # VAD has seen it, in every state, so the next segment's lookback can
        # hold the end of this one.
        self.history.extend(chunk)
        return events

    def _classify(self, chunk):
        probability = self.vad(chunk)
        self.last_probability = probability
        is_speech = probability >= self.speech_threshold
        is_silence = probability < self.neg_threshold
        if not self.active:
            if not is_speech:
                return []
            # ---- START ----
            self.active = True
            self.silence_chunks = 0
            self.chunk_count = 1
            lookback = np.array(self.history, dtype=np.float32)
            self.samples = lookback.size + chunk.size
            return [('start', np.concatenate([lookback, chunk]))]

        self.samples += chunk.size
        self.chunk_count += 1
        events = [('audio', chunk.copy())]
        if is_speech:
            self.silence_chunks = 0
        elif is_silence:
            self.silence_chunks += 1
            if self.silence_chunks >= self.min_silence_chunks:
                return events + self._finalize('silence')
        if self.chunk_count >= self.max_chunks:
            return events + self._finalize('max_duration')
        return events

    def _finalize(self, reason):
        self.active = False
        self.vad.reset()
        too_short = self.samples < self.min_speech_samples
        self.samples = 0
        self.chunk_count = 0
        self.silence_chunks = 0
        return [('cancel', 'too_short')] if too_short else [('end', reason)]

    def duration_s(self):
        """Length of the open segment so far, lookback included."""
        return self.samples / SAMPLE_RATE
