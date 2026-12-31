from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sherpa_onnx

from .audio import SAMPLE_RATE
from .config import ServiceConfig
from .models import resolve_asr_model_dir, resolve_vad_model_path

logger = logging.getLogger(__name__)

_CONTROL_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")


def strip_control_tokens(text: str) -> str:
    """Remove SenseVoice/Whisper inline control tags such as <|zh|><|NEUTRAL|><|Speech|>."""
    cleaned = _CONTROL_TOKEN_RE.sub("", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_language_code(raw: str | None) -> str:
    if not raw:
        return ""
    primary = raw.strip().split("-")[0].split("_")[0].lower()
    if primary in {"zh", "en", "ja", "ko", "yue"}:
        return primary
    return primary if re.fullmatch(r"[a-z]{2}", primary) else ""


def _pick_file(directory: Path, candidates: list[str]) -> str:
    for pattern in candidates:
        matches = sorted(directory.glob(pattern))
        if matches:
            return str(matches[0])
    raise FileNotFoundError(
        f"None of {candidates} found in {directory}: {[p.name for p in directory.iterdir()]}"
    )


@dataclass(frozen=True)
class TranscriptionResult:
    text: string_type
    language: str
    duration: float
    segments: list[dict[str, object]]


string_type = str


class AsrEngine:
    """Thread-safe wrapper around sherpa-onnx offline ASR + optional Silero VAD."""

    def __init__(self, config: ServiceConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._recognizer: sherpa_onnx.OfflineRecognizer | None = None
        self._vad_path: str | None = None
        self._model_dir: Path | None = None

    @property
    def is_loaded(self) -> bool:
        return self._recognizer is not None

    def load(self) -> None:
        if self._recognizer is not None:
            return
        with self._lock:
            if self._recognizer is not None:
                return
            model_dir, preset = resolve_asr_model_dir(
                self._config.models_dir,
                self._config.asr_model,
                self._config.asr_model_base_url,
                auto_download=self._config.auto_download_models,
            )
            engine = self._config.asr_engine
            quantized = preset.quantized if preset else True
            self._model_dir = model_dir
            self._recognizer = self._build_recognizer(engine, model_dir, quantized=quantized)
            if self._config.asr_vad_enabled:
                self._vad_path = str(
                    resolve_vad_model_path(
                        self._config.models_dir,
                        self._config.asr_vad_model,
                        self._config.asr_model_base_url,
                        auto_download=self._config.auto_download_models,
                    )
                )
            logger.info(
                "Loaded ASR engine=%s model=%s dir=%s threads=%d vad=%s",
                engine,
                self._config.asr_model,
                model_dir,
                self._config.asr_threads,
                bool(self._vad_path),
            )

    def _build_recognizer(
        self,
        engine: str,
        model_dir: Path,
        *,
        quantized: bool,
    ) -> sherpa_onnx.OfflineRecognizer:
        threads = self._config.asr_threads
        tokens = (
            ""
            if engine == "qwen3_asr"
            else _pick_file(model_dir, ["tokens.txt", "*tokens*.txt"])
        )

        if engine == "sensevoice":
            model_patterns = (
                ["model.int8.onnx", "model.onnx", "*.int8.onnx", "*.onnx"]
                if quantized
                else ["model.onnx", "model.int8.onnx", "*.onnx"]
            )
            model_file = _pick_file(model_dir, model_patterns)
            return sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=model_file,
                tokens=tokens,
                num_threads=threads,
                sample_rate=SAMPLE_RATE,
                use_itn=self._config.asr_use_itn,
                language="auto",
                provider="cpu",
                debug=False,
            )

        if engine == "whisper":
            encoder = _pick_file(
                model_dir,
                ["*encoder.int8.onnx", "*encoder.onnx"]
                if quantized
                else ["*encoder.onnx", "*encoder.int8.onnx"],
            )
            decoder = _pick_file(
                model_dir,
                ["*decoder.int8.onnx", "*decoder.onnx"]
                if quantized
                else ["*decoder.onnx", "*decoder.int8.onnx"],
            )
            return sherpa_onnx.OfflineRecognizer.from_whisper(
                encoder=encoder,
                decoder=decoder,
                tokens=tokens,
                language="",
                task="transcribe",
                num_threads=threads,
                provider="cpu",
                debug=False,
            )

        if engine == "paraformer":
            model_file = _pick_file(
                model_dir,
                ["model.int8.onnx", "model.onnx", "*.onnx"]
                if quantized
                else ["model.onnx", "model.int8.onnx", "*.onnx"],
            )
            return sherpa_onnx.OfflineRecognizer.from_paraformer(
                paraformer=model_file,
                tokens=tokens,
                num_threads=threads,
                sample_rate=SAMPLE_RATE,
                provider="cpu",
                debug=False,
            )

        if engine == "qwen3_asr":
            conv_frontend = _pick_file(model_dir, ["conv_frontend.onnx", "*conv_frontend*.onnx"])
            encoder = _pick_file(
                model_dir,
                ["encoder.int8.onnx", "*encoder*.int8.onnx", "encoder.onnx", "*encoder*.onnx"]
                if quantized
                else ["encoder.onnx", "*encoder*.onnx"],
            )
            decoder = _pick_file(
                model_dir,
                ["decoder.int8.onnx", "*decoder*.int8.onnx", "decoder.onnx", "*decoder*.onnx"]
                if quantized
                else ["decoder.onnx", "*decoder*.onnx"],
            )
            tokenizer_dir = str(model_dir / "tokenizer") if (model_dir / "tokenizer").is_dir() else str(model_dir)
            return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
                conv_frontend=conv_frontend,
                encoder=encoder,
                decoder=decoder,
                tokenizer=tokenizer_dir,
                num_threads=threads,
                sample_rate=SAMPLE_RATE,
                provider="cpu",
                debug=False,
            )

        raise ValueError(
            f"Unsupported ASR_ENGINE '{engine}'. Supported: sensevoice, whisper, paraformer, qwen3_asr."
        )

    def _segment_with_vad(self, samples: np.ndarray, sample_rate: int) -> list[tuple[float, float, np.ndarray]]:
        if not self._vad_path:
            return [(0.0, len(samples) / sample_rate, samples)]

        vad_config = sherpa_onnx.VadModelConfig()
        vad_config.silero_vad.model = self._vad_path
        vad_config.silero_vad.threshold = 0.45
        vad_config.silero_vad.min_silence_duration = 0.4
        vad_config.silero_vad.min_speech_duration = 0.15
        vad_config.silero_vad.max_speech_duration = 25.0
        vad_config.silero_vad.window_size = 512
        vad_config.sample_rate = sample_rate
        vad_config.num_threads = 1

        vad = sherpa_onnx.VoiceActivityDetector(vad_config, buffer_size_in_seconds=60)
        window = vad_config.silero_vad.window_size
        segments: list[tuple[float, float, np.ndarray]] = []

        idx = 0
        total = len(samples)
        while idx < total:
            end = min(idx + window, total)
            chunk = samples[idx:end]
            if len(chunk) < window:
                padded = np.zeros(window, dtype=np.float32)
                padded[: len(chunk)] = chunk
                chunk = padded
            vad.accept_waveform(chunk)
            while not vad.empty():
                seg = vad.front
                start_s = float(seg.start) / sample_rate
                seg_samples = np.asarray(seg.samples, dtype=np.float32)
                end_s = start_s + len(seg_samples) / sample_rate
                segments.append((start_s, end_s, seg_samples))
                vad.pop()
            idx = end

        vad.flush()
        while not vad.empty():
            seg = vad.front
            start_s = float(seg.start) / sample_rate
            seg_samples = np.asarray(seg.samples, dtype=np.float32)
            end_s = start_s + len(seg_samples) / sample_rate
            segments.append((start_s, end_s, seg_samples))
            vad.pop()

        return segments

    def _decode_chunk(self, chunk: np.ndarray, sample_rate: int, language: str) -> tuple[str, str]:
        assert self._recognizer is not None
        # sherpa-onnx Whisper accepts per-request language via config on stream if needed;
        # SenseVoice auto-detects reliably across zh/en/ja/ko/yue.
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sample_rate, chunk)
        self._recognizer.decode_stream(stream)
        raw_text = stream.result.text or ""
        detected_lang = normalize_language_code(getattr(stream.result, "lang", "") or language)
        return strip_control_tokens(raw_text), detected_lang

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        *,
        language: str | None = None,
    ) -> TranscriptionResult:
        if self._recognizer is None:
            self.load()
        duration = float(len(samples)) / float(sample_rate) if sample_rate > 0 else 0.0
        if len(samples) == 0:
            return TranscriptionResult(text="", language=normalize_language_code(language), duration=0.0, segments=[])

        lang_hint = normalize_language_code(language)
        raw_segments = self._segment_with_vad(samples, sample_rate)
        if not raw_segments:
            # Pure silence / noise filtered cleanly by Silero VAD.
            return TranscriptionResult(text="", language=lang_hint, duration=duration, segments=[])

        texts: list[str] = []
        out_segments: list[dict[str, object]] = []
        final_lang = lang_hint
        for seg_idx, (start_s, end_s, chunk) in enumerate(raw_segments):
            if len(chunk) < int(0.05 * sample_rate):
                continue
            seg_text, detected_lang = self._decode_chunk(chunk, sample_rate, lang_hint)
            if not seg_text:
                continue
            if not final_lang and detected_lang:
                final_lang = detected_lang
            texts.append(seg_text)
            out_segments.append(
                {
                    "id": seg_idx,
                    "start": round(start_s, 3),
                    "end": round(end_s, 3),
                    "text": seg_text,
                }
            )

        separator = "" if final_lang in {"zh", "ja", "yue"} else " "
        joined = separator.join(texts).strip()
        return TranscriptionResult(
            text=joined,
            language=final_lang,
            duration=round(duration, 3),
            segments=out_segments,
        )
