from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_ASR_MODEL_BASE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
)
DEFAULT_TTS_MODEL_BASE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models"
)


@dataclass(frozen=True)
class ModelPreset:
    key: str
    engine: str
    archive: str
    dir_name: str
    quantized: bool = True
    languages: str = ""
    description: str = ""


ASR_PRESETS: dict[str, ModelPreset] = {
    "sense-voice-funasr-nano-int8-2025-12-17": ModelPreset(
        key="sense-voice-funasr-nano-int8-2025-12-17",
        engine="sensevoice",
        archive="sherpa-onnx-sense-voice-funasr-nano-int8-2025-12-17.tar.bz2",
        dir_name="sherpa-onnx-sense-voice-funasr-nano-int8-2025-12-17",
        quantized=True,
        languages="31 langs + 7 zh dialects",
        description="Default CPU sweet spot: fast (~0.5s), low RAM (~493MB), clean zh/en/ja",
    ),
    "qwen3-asr-0.6b-int8": ModelPreset(
        key="qwen3-asr-0.6b-int8",
        engine="qwen3_asr",
        archive="sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2",
        dir_name="sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
        quantized=True,
        languages="30+ langs (zh/en/ja/ko/yue + dialects)",
        description="High-quality 2026 CPU preset: punctuation, casing, JA kanji (~2.4s, ~1.9GB RSS)",
    ),
    "whisper-turbo": ModelPreset(
        key="whisper-turbo",
        engine="whisper",
        archive="sherpa-onnx-whisper-turbo.tar.bz2",
        dir_name="sherpa-onnx-whisper-turbo",
        quantized=True,
        languages="99+ langs",
        description="Batch high-accuracy preset: digits + punctuation (~7.0s, ~1.9GB RSS)",
    ),
    "whisper-small": ModelPreset(
        key="whisper-small",
        engine="whisper",
        archive="sherpa-onnx-whisper-small.tar.bz2",
        dir_name="sherpa-onnx-whisper-small",
        quantized=True,
        languages="99+ langs",
        description="Whisper Small ONNX (~609MB archive)",
    ),
    "whisper-medium": ModelPreset(
        key="whisper-medium",
        engine="whisper",
        archive="sherpa-onnx-whisper-medium.tar.bz2",
        dir_name="sherpa-onnx-whisper-medium",
        quantized=True,
        languages="99+ langs",
        description="Whisper Medium ONNX (~1841MB archive)",
    ),
    "sense-voice-int8-2025-09-09": ModelPreset(
        key="sense-voice-int8-2025-09-09",
        engine="sensevoice",
        archive="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2",
        dir_name="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09",
        quantized=True,
        languages="zh,en,ja,ko,yue",
        description="Legacy SenseVoiceSmall INT8 (2025-09-09), ~158MB archive",
    ),
    "sense-voice-fp32-2025-09-09": ModelPreset(
        key="sense-voice-fp32-2025-09-09",
        engine="sensevoice",
        archive="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2025-09-09.tar.bz2",
        dir_name="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2025-09-09",
        quantized=False,
        languages="zh,en,ja,ko,yue",
        description="Legacy SenseVoiceSmall FP32 (2025-09-09), ~845MB archive",
    ),
    "paraformer-zh-int8-2025-10-07": ModelPreset(
        key="paraformer-zh-int8-2025-10-07",
        engine="paraformer",
        archive="sherpa-onnx-paraformer-zh-int8-2025-10-07.tar.bz2",
        dir_name="sherpa-onnx-paraformer-zh-int8-2025-10-07",
        quantized=True,
        languages="zh,en",
        description="Paraformer ZH INT8 (2025-10-07)",
    ),
}

TTS_PRESETS: dict[str, ModelPreset] = {
    "kokoro-int8-multi-lang-v1_0": ModelPreset(
        key="kokoro-int8-multi-lang-v1_0",
        engine="kokoro",
        archive="kokoro-int8-multi-lang-v1_0.tar.bz2",
        dir_name="kokoro-int8-multi-lang-v1_0",
        quantized=True,
        languages="en,zh,ja,hi",
        description="Kokoro 82M multi-lang v1.0 INT8 (53 voices), ~126MB archive",
    ),
    "kokoro-multi-lang-v1_0": ModelPreset(
        key="kokoro-multi-lang-v1_0",
        engine="kokoro",
        archive="kokoro-multi-lang-v1_0.tar.bz2",
        dir_name="kokoro-multi-lang-v1_0",
        quantized=False,
        languages="en,zh,ja,hi",
        description="Kokoro 82M multi-lang v1.0 FP32 (53 voices), ~333MB archive",
    ),
    "kokoro-int8-multi-lang-v1_1": ModelPreset(
        key="kokoro-int8-multi-lang-v1_1",
        engine="kokoro",
        archive="kokoro-int8-multi-lang-v1_1.tar.bz2",
        dir_name="kokoro-int8-multi-lang-v1_1",
        quantized=True,
        languages="en,zh",
        description="Kokoro 82M v1.1 INT8 (103 voices), ~140MB archive",
    ),
    "kokoro-multi-lang-v1_1": ModelPreset(
        key="kokoro-multi-lang-v1_1",
        engine="kokoro",
        archive="kokoro-multi-lang-v1_1.tar.bz2",
        dir_name="kokoro-multi-lang-v1_1",
        quantized=False,
        languages="en,zh",
        description="Kokoro 82M v1.1 FP32 (103 voices), ~347MB archive",
    ),
    "supertonic-3-tts-int8": ModelPreset(
        key="supertonic-3-tts-int8",
        engine="supertonic",
        archive="sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2",
        dir_name="sherpa-onnx-supertonic-3-tts-int8-2026-05-11",
        quantized=True,
        languages="31 langs (en,ja,ko,eu,...)",
        description="Supertonic 3 TTS 99M INT8 ONNX (2026-05-11), ~122MB archive",
    ),
}

VAD_FILES = {
    "silero_vad_v5.onnx",
    "silero_vad_v4.onnx",
    "silero_vad.onnx",
    "silero_vad.int8.onnx",
}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, *, minimum: int = 1, maximum: int = 10**9) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = int(raw.strip())
    if value < minimum or value > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}")
    return value


@dataclass(frozen=True)
class ServiceConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"
    api_key: str = ""
    models_dir: Path = field(default_factory=lambda: Path("/app/models"))
    auto_download_models: bool = True
    preload_models: bool = True
    asr_model_base_url: str = DEFAULT_ASR_MODEL_BASE_URL
    tts_model_base_url: str = DEFAULT_TTS_MODEL_BASE_URL

    asr_enabled: bool = True
    asr_engine: str = "sensevoice"
    asr_model: str = "sense-voice-funasr-nano-int8-2025-12-17"
    asr_public_model: str = "gpt-4o-mini-transcribe"
    asr_threads: int = 4
    asr_max_concurrency: int = 2
    asr_max_file_bytes: int = 25 * 1024 * 1024
    asr_vad_enabled: bool = True
    asr_vad_model: str = "silero_vad_v5.onnx"
    asr_use_itn: bool = True

    tts_enabled: bool = False
    tts_engine: str = "supertonic"
    tts_model: str = "supertonic-3-tts-int8"
    tts_public_model: str = "gpt-4o-mini-tts"
    tts_default_voice: str = "alloy"
    tts_threads: int = 4
    tts_max_concurrency: int = 2
    tts_max_input_chars: int = 4096

    @classmethod
    def from_env(cls) -> ServiceConfig:
        asr_model = os.getenv("ASR_MODEL", "sense-voice-funasr-nano-int8-2025-12-17").strip()
        asr_preset = ASR_PRESETS.get(asr_model)
        asr_engine = (
            os.getenv("ASR_ENGINE", "").strip().lower()
            or (asr_preset.engine if asr_preset else "sensevoice")
        )

        tts_model = os.getenv("TTS_MODEL", "supertonic-3-tts-int8").strip()
        tts_preset = TTS_PRESETS.get(tts_model)
        tts_engine = (
            os.getenv("TTS_ENGINE", "").strip().lower()
            or (tts_preset.engine if tts_preset else "supertonic")
        )

        return cls(
            host=os.getenv("HOST", "0.0.0.0").strip() or "0.0.0.0",
            port=_env_int("PORT", 8000, minimum=1, maximum=65535),
            log_level=os.getenv("LOG_LEVEL", "info").strip().lower() or "info",
            api_key=os.getenv("SPEECH_API_KEY", "").strip(),
            models_dir=Path(os.getenv("MODELS_DIR", "/app/models").strip() or "/app/models"),
            auto_download_models=_env_bool("AUTO_DOWNLOAD_MODELS", True),
            preload_models=_env_bool("PRELOAD_MODELS", True),
            asr_model_base_url=(
                os.getenv("ASR_MODEL_BASE_URL", DEFAULT_ASR_MODEL_BASE_URL).strip().rstrip("/")
                or DEFAULT_ASR_MODEL_BASE_URL
            ),
            tts_model_base_url=(
                os.getenv("TTS_MODEL_BASE_URL", DEFAULT_TTS_MODEL_BASE_URL).strip().rstrip("/")
                or DEFAULT_TTS_MODEL_BASE_URL
            ),
            asr_enabled=_env_bool("ASR_ENABLED", True),
            asr_engine=asr_engine,
            asr_model=asr_model,
            asr_public_model=os.getenv("ASR_PUBLIC_MODEL", "gpt-4o-mini-transcribe").strip()
            or "gpt-4o-mini-transcribe",
            asr_threads=_env_int("ASR_THREADS", 4, minimum=1, maximum=64),
            asr_max_concurrency=_env_int("ASR_MAX_CONCURRENCY", 2, minimum=1, maximum=16),
            asr_max_file_bytes=_env_int(
                "ASR_MAX_FILE_BYTES", 25 * 1024 * 1024, minimum=1024, maximum=100 * 1024 * 1024
            ),
            asr_vad_enabled=_env_bool("ASR_VAD_ENABLED", True),
            asr_vad_model=os.getenv("ASR_VAD_MODEL", "silero_vad_v5.onnx").strip()
            or "silero_vad_v5.onnx",
            asr_use_itn=_env_bool("ASR_USE_ITN", True),
            tts_enabled=_env_bool("TTS_ENABLED", False),
            tts_engine=tts_engine,
            tts_model=tts_model,
            tts_public_model=os.getenv("TTS_PUBLIC_MODEL", "gpt-4o-mini-tts").strip()
            or "gpt-4o-mini-tts",
            tts_default_voice=os.getenv("TTS_DEFAULT_VOICE", "alloy").strip() or "alloy",
            tts_threads=_env_int("TTS_THREADS", 4, minimum=1, maximum=64),
            tts_max_concurrency=_env_int("TTS_MAX_CONCURRENCY", 2, minimum=1, maximum=16),
            tts_max_input_chars=_env_int("TTS_MAX_INPUT_CHARS", 4096, minimum=1, maximum=16384),
        )
