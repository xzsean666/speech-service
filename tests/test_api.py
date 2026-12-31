from __future__ import annotations

import wave
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from speech_service.app import create_app
from speech_service.asr import TranscriptionResult, normalize_language_code, strip_control_tokens
from speech_service.config import ServiceConfig


class _FakeAsr:
    def __init__(self, text: str = "hello world", lang: str = "en") -> None:
        self.text = text
        self.lang = lang
        self.is_loaded = True
        self.calls: list[str | None] = []

    def load(self) -> None:
        self.is_loaded = True

    def transcribe(self, samples: np.ndarray, sample_rate: int = 16000, *, language: str | None = None) -> TranscriptionResult:
        self.calls.append(language)
        dur = round(len(samples) / sample_rate, 3) if sample_rate else 0.0
        return TranscriptionResult(
            text=self.text,
            language=normalize_language_code(language) or self.lang,
            duration=dur,
            segments=[{"id": 0, "start": 0.0, "end": dur, "text": self.text}],
        )


class _FakeTts:
    def __init__(self) -> None:
        self.is_loaded = True
        self.num_speakers = 53
        self.calls: list[tuple[str, str | None, float]] = []

    def load(self) -> None:
        self.is_loaded = True

    def synthesize(self, text: str, *, voice: str | None = None, speed: float = 1.0) -> tuple[np.ndarray, int]:
        self.calls.append((text, voice, speed))
        t = np.linspace(0, 0.25, 6000, endpoint=False, dtype=np.float32)
        return (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32), 24000


def _make_wav_bytes(seconds: float = 0.2, sample_rate: int = 16000) -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(seconds * sample_rate))
    return buf.getvalue()


def test_strip_control_tokens_and_language_norm() -> None:
    assert strip_control_tokens("<|zh|><|NEUTRAL|><|Speech|>你好 世界<|woitn|>") == "你好 世界"
    assert normalize_language_code("zh-CN") == "zh"
    assert normalize_language_code("ja_JP") == "ja"
    assert normalize_language_code("EN-us") == "en"
    assert normalize_language_code("") == ""


def test_health_models_and_openai_compatible_asr() -> None:
    cfg = ServiceConfig(
        api_key="test-secret",
        models_dir=Path("./models"),
        preload_models=False,
        asr_enabled=True,
        tts_enabled=True,
        asr_max_file_bytes=64 * 1024,
    )
    fake_asr = _FakeAsr(text="帮我找涩谷拉面店", lang="zh")
    fake_tts = _FakeTts()
    client = TestClient(create_app(cfg, asr_engine=fake_asr, tts_engine=fake_tts))  # type: ignore[arg-type]

    # /health is open
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["asr"]["loaded"] is True
    assert health.json()["tts"]["loaded"] is True

    # Auth enforced on /v1/*
    assert client.get("/v1/models").status_code == 401
    headers = {"Authorization": "Bearer test-secret"}
    models = client.get("/v1/models", headers=headers)
    assert models.status_code == 200
    ids = [m["id"] for m in models.json()["data"]]
    assert "gpt-4o-mini-transcribe" in ids
    assert "whisper-1" in ids
    assert "gpt-4o-mini-tts" in ids

    wav = _make_wav_bytes()

    # json response_format
    r_json = client.post(
        "/v1/audio/transcriptions",
        headers=headers,
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"model": "gpt-4o-mini-transcribe", "language": "zh-CN", "response_format": "json"},
    )
    assert r_json.status_code == 200
    assert r_json.json() == {"text": "帮我找涩谷拉面店"}

    # text response_format
    r_text = client.post(
        "/v1/audio/transcriptions",
        headers=headers,
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"response_format": "text"},
    )
    assert r_text.status_code == 200
    assert r_text.text == "帮我找涩谷拉面店"

    # verbose_json response_format
    r_verbose = client.post(
        "/v1/audio/transcriptions",
        headers=headers,
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"language": "zh", "response_format": "verbose_json"},
    )
    assert r_verbose.status_code == 200
    body = r_verbose.json()
    assert body["task"] == "transcribe"
    assert body["language"] == "zh"
    assert body["text"] == "帮我找涩谷拉面店"
    assert len(body["segments"]) == 1

    # empty file & unsupported format
    assert (
        client.post(
            "/v1/audio/transcriptions",
            headers=headers,
            files={"file": ("empty.wav", b"", "audio/wav")},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/audio/transcriptions",
            headers=headers,
            files={"file": ("clip.wav", wav, "audio/wav")},
            data={"response_format": "srt"},
        ).status_code
        == 400
    )


def test_openai_compatible_tts_formats_and_disabled_flags() -> None:
    cfg = ServiceConfig(
        models_dir=Path("./models"),
        preload_models=False,
        asr_enabled=False,
        tts_enabled=True,
    )
    fake_tts = _FakeTts()
    client = TestClient(create_app(cfg, tts_engine=fake_tts))  # type: ignore[arg-type]

    assert client.post("/v1/audio/transcriptions", files={"file": ("a.wav", _make_wav_bytes(), "audio/wav")}).status_code == 503

    r_mp3 = client.post(
        "/v1/audio/speech",
        json={"model": "gpt-4o-mini-tts", "input": "Hello", "voice": "alloy", "response_format": "mp3"},
    )
    assert r_mp3.status_code == 200
    assert r_mp3.headers["content-type"].startswith("audio/mpeg")
    assert len(r_mp3.content) > 100

    r_wav = client.post(
        "/v1/audio/speech",
        json={"input": "Hello", "response_format": "wav", "speed": 1.2},
    )
    assert r_wav.status_code == 200
    assert r_wav.headers["content-type"].startswith("audio/wav")
    assert r_wav.content[:4] == b"RIFF"

    r_pcm = client.post(
        "/v1/audio/speech",
        json={"input": "Hello", "response_format": "pcm"},
    )
    assert r_pcm.status_code == 200
    assert len(r_pcm.content) == 6000 * 2

    assert client.post("/v1/audio/speech", json={"input": "Hello", "response_format": "ogg_bad"}).status_code == 400
    assert client.post("/v1/audio/speech", json={"input": "   "}).status_code == 400
