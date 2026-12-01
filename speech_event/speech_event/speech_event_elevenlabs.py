"""speech_event_elevenlabs.py

ElevenLabs Scribe speech-to-text, the cloud alternative to Whisper
(asr_engine "elevenlabs"). speech_event still cuts each utterance with
Silero VAD on the robot; only the transcription goes to the cloud: the
utterance's filtered 16 kHz samples, as raw 16-bit PCM (file_format
pcm_s16le_16, ElevenLabs' lower-latency input), in one POST to
/v1/speech-to-text.

Scribe recognises languages Whisper does badly, e.g. Amharic, and finds the
language itself when none is given ("" or "auto").

The API key comes from the ELEVENLABS_API_KEY environment variable only,
never a ROS parameter. Standard library only (urllib): no new dependency.

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: December 1, 2026
Version: v1.0

Copyright (C) 2026 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

import json
import urllib.error
import urllib.request
import uuid

import numpy as np

API_URL = "https://api.elevenlabs.io/v1/speech-to-text"
API_KEY_ENV = "ELEVENLABS_API_KEY"


def pcm16(audio):
    """Float samples (+-1) as little-endian 16-bit PCM bytes, rounded once."""
    return np.clip(np.round(np.asarray(audio, dtype=np.float64) * 32768.0),
                   -32768, 32767).astype("<i2").tobytes()


def multipart(fields, file_field, file_name, file_bytes):
    """Encode a multipart/form-data body; returns (body, content_type)."""
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
            f'{value}\r\n'.encode("utf-8"))
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; '
        f'filename="{file_name}"\r\nContent-Type: application/octet-stream\r\n\r\n'
        .encode("utf-8") + file_bytes + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class ElevenLabsScribe:
    """Transcribe one 16 kHz utterance with ElevenLabs Scribe."""

    def __init__(self, api_key, model_id="scribe_v2", language="", timeout_s=5.0,
                 url=API_URL):
        """Bind the key, model and language.

        Args:
            api_key: the ElevenLabs key (from ELEVENLABS_API_KEY)
            model_id: e.g. "scribe_v2" (numbers as words) or "scribe_v3"
            language: ISO 639-1 or 639-3 ("am", "amh", "en"); "" or "auto"
                lets Scribe detect it
            timeout_s: seconds to wait for the reply
            url: the speech-to-text endpoint (API_URL)
        """
        if not api_key:
            raise ValueError(f"no ElevenLabs API key: export {API_KEY_ENV}")
        self.api_key = api_key
        self.model_id = model_id
        language = (language or "").strip()
        self.language = "" if language.lower() == "auto" else language
        self.timeout_s = float(timeout_s)
        self.url = url

    def request(self, audio):
        """The urllib Request for one utterance (float samples at 16 kHz)."""
        fields = {"model_id": self.model_id, "file_format": "pcm_s16le_16",
                  "tag_audio_events": "false"}
        if self.language:
            fields["language_code"] = self.language
        body, content_type = multipart(fields, "file", "utterance.pcm", pcm16(audio))
        return urllib.request.Request(
            self.url, data=body, method="POST",
            headers={"xi-api-key": self.api_key, "Content-Type": content_type,
                     "Accept": "application/json"})

    def transcribe(self, audio):
        """Return (text, language_code) for one utterance.

        Raises RuntimeError with the server's message on an HTTP error, and
        the urllib/socket error on a network failure or timeout.
        """
        try:
            with urllib.request.urlopen(self.request(audio), timeout=self.timeout_s) as reply:
                result = json.loads(reply.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"ElevenLabs speech-to-text HTTP {e.code}: {detail}") from e
        return (result.get("text") or "").strip(), result.get("language_code") or ""
