from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000

SPEECH_CONTENT_TYPES: dict[str, str] = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "opus": "audio/ogg; codecs=opus",
    "flac": "audio/flac",
    "pcm": "audio/pcm",
}


class AudioProcessingError(RuntimeError):
    """Raised when ffmpeg fails to decode or encode audio."""


@dataclass(frozen=True)
class DecodedAudio:
    samples: np.ndarray  # float32 mono
    sample_rate: int = SAMPLE_RATE

    @property
    def duration_seconds(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return float(len(self.samples)) / float(self.sample_rate)


def _require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise AudioProcessingError(
            "ffmpeg is required to decode/encode audio formats but was not found in PATH."
        )
    return path


def decode_audio_bytes(data: bytes, target_sample_rate: int = SAMPLE_RATE) -> DecodedAudio:
    """Decode arbitrary compressed audio (webm/opus, mp4/m4a, mp3, ogg, wav, flac)
    into mono float32 PCM samples using ffmpeg via stdin/stdout pipes."""
    if not data:
        raise AudioProcessingError("Audio payload is empty.")
    ffmpeg = _require_ffmpeg()
    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(target_sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, input=data, capture_output=True, timeout=60, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="ignore").strip()[:240]
        raise AudioProcessingError(detail or "Failed to decode audio input.")
    if not proc.stdout:
        return DecodedAudio(samples=np.zeros(0, dtype=np.float32), sample_rate=target_sample_rate)
    samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return DecodedAudio(samples=samples, sample_rate=target_sample_rate)


def encode_pcm_float32(
    samples: np.ndarray,
    sample_rate: int,
    response_format: str = "mp3",
) -> tuple[bytes, str]:
    """Encode mono float32 samples into an OpenAI-compatible speech output format."""
    fmt = response_format.strip().lower()
    if fmt not in SPEECH_CONTENT_TYPES:
        raise ValueError(
            f"Unsupported response_format '{response_format}'. "
            f"Supported: {', '.join(SPEECH_CONTENT_TYPES)}."
        )

    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm_s16 = (clipped * 32767.0).astype("<i2").tobytes()

    if fmt == "pcm":
        return pcm_s16, SPEECH_CONTENT_TYPES[fmt]

    ffmpeg = _require_ffmpeg()
    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-i",
        "pipe:0",
    ]
    if fmt == "mp3":
        cmd.extend(["-codec:a", "libmp3lame", "-q:a", "4", "-f", "mp3"])
    elif fmt == "opus":
        cmd.extend(["-codec:a", "libopus", "-b:a", "32k", "-f", "ogg"])
    elif fmt == "flac":
        cmd.extend(["-codec:a", "flac", "-f", "flac"])
    elif fmt == "wav":
        cmd.extend(["-codec:a", "pcm_s16le", "-f", "wav"])
    cmd.append("pipe:1")

    proc = subprocess.run(cmd, input=pcm_s16, capture_output=True, timeout=60, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="ignore").strip()[:240]
        raise AudioProcessingError(detail or f"Failed to encode audio as {fmt}.")
    return proc.stdout, SPEECH_CONTENT_TYPES[fmt]
