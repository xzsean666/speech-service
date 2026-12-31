from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np
import sherpa_onnx

from .config import ServiceConfig
from .models import resolve_tts_model_dir

logger = logging.getLogger(__name__)

# Friendly OpenAI voice alias -> Kokoro speaker ID defaults (overridable by numeric ID).
# Kokoro multi-lang v1.0 has 53 speakers; v1.1 has 103 speakers.
_OPENAI_VOICE_ALIASES_V10: dict[str, int] = {
    "alloy": 0,   # af_alloy / af_heart
    "echo": 11,   # am_adam
    "fable": 21,  # bf_emma
    "onyx": 12,   # am_echo
    "nova": 3,    # af_bella
    "shimmer": 4, # af_heart
    "coral": 45,  # zf_xiaobei
    "sage": 46,   # zf_xiaoni
    "ash": 49,    # zm_yunjian
    "marin": 37,  # jf_alpha (when present)
}


def _find_optional(directory: Path, pattern: str) -> str:
    matches = sorted(directory.glob(pattern))
    return str(matches[0]) if matches else ""


def _pick_required(directory: Path, candidates: list[str]) -> str:
    for pattern in candidates:
        matches = sorted(directory.glob(pattern))
        if matches:
            return str(matches[0])
    raise FileNotFoundError(
        f"None of {candidates} found in {directory}: {[p.name for p in directory.iterdir()]}"
    )


class TtsEngine:
    """Thread-safe wrapper around sherpa-onnx offline TTS (Kokoro / VITS)."""

    def __init__(self, config: ServiceConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._tts: sherpa_onnx.OfflineTts | None = None

    @property
    def is_loaded(self) -> bool:
        return self._tts is not None

    @property
    def num_speakers(self) -> int:
        if self._tts is None:
            return 0
        return int(self._tts.num_speakers)

    def load(self) -> None:
        if self._tts is not None:
            return
        with self._lock:
            if self._tts is not None:
                return
            model_dir, preset = resolve_tts_model_dir(
                self._config.models_dir,
                self._config.tts_model,
                self._config.tts_model_base_url,
                auto_download=self._config.auto_download_models,
            )
            quantized = preset.quantized if preset else True
            engine = self._config.tts_engine
            self._tts = self._build_tts(engine, model_dir, quantized=quantized)
            logger.info(
                "Loaded TTS engine=%s model=%s dir=%s speakers=%d sample_rate=%d threads=%d",
                engine,
                self._config.tts_model,
                model_dir,
                self._tts.num_speakers,
                self._tts.sample_rate,
                self._config.tts_threads,
            )

    def _build_tts(
        self,
        engine: str,
        model_dir: Path,
        *,
        quantized: bool,
    ) -> sherpa_onnx.OfflineTts:
        threads = self._config.tts_threads

        if engine == "kokoro":
            model_file = _pick_required(
                model_dir,
                ["model.int8.onnx", "model.onnx", "*.onnx"]
                if quantized
                else ["model.onnx", "model.int8.onnx", "*.onnx"],
            )
            voices = _pick_required(model_dir, ["voices.bin"])
            tokens = _pick_required(model_dir, ["tokens.txt"])
            data_dir = str(model_dir / "espeak-ng-data")
            lexicons = [
                p for p in [
                    _find_optional(model_dir, "lexicon-us-en.txt"),
                    _find_optional(model_dir, "lexicon-zh.txt"),
                ]
                if p
            ]
            lexicon_arg = ",".join(lexicons)
            dict_dir = str(model_dir / "dict") if (model_dir / "dict").is_dir() else ""

            kokoro_cfg = sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=model_file,
                voices=voices,
                tokens=tokens,
                data_dir=data_dir if Path(data_dir).is_dir() else "",
                lexicon=lexicon_arg,
                dict_dir=dict_dir,
            )
            model_cfg = sherpa_onnx.OfflineTtsModelConfig(
                kokoro=kokoro_cfg,
                num_threads=threads,
                debug=False,
                provider="cpu",
            )
            tts_cfg = sherpa_onnx.OfflineTtsConfig(model=model_cfg)
            return sherpa_onnx.OfflineTts(tts_cfg)

        if engine == "vits":
            model_file = _pick_required(model_dir, ["*.onnx"])
            tokens = _pick_required(model_dir, ["tokens.txt"])
            lexicon = _find_optional(model_dir, "lexicon.txt")
            data_dir = str(model_dir / "espeak-ng-data")
            vits_cfg = sherpa_onnx.OfflineTtsVitsModelConfig(
                model=model_file,
                tokens=tokens,
                lexicon=lexicon,
                data_dir=data_dir if Path(data_dir).is_dir() else "",
            )
            model_cfg = sherpa_onnx.OfflineTtsModelConfig(
                vits=vits_cfg,
                num_threads=threads,
                debug=False,
                provider="cpu",
            )
            return sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=model_cfg))

        if engine == "supertonic":
            st_cfg = sherpa_onnx.OfflineTtsSupertonicModelConfig(
                duration_predictor=_pick_required(model_dir, ["*duration_predictor*.onnx"]),
                text_encoder=_pick_required(model_dir, ["*text_encoder*.onnx"]),
                vector_estimator=_pick_required(model_dir, ["*vector_estimator*.onnx"]),
                vocoder=_pick_required(model_dir, ["*vocoder*.onnx"]),
                tts_json=_pick_required(model_dir, ["tts.json", "*.json"]),
                unicode_indexer=_pick_required(model_dir, ["unicode_indexer.bin", "*.bin"]),
                voice_style=_pick_required(model_dir, ["voice.bin", "*voice*.bin"]),
            )
            model_cfg = sherpa_onnx.OfflineTtsModelConfig(
                supertonic=st_cfg,
                num_threads=threads,
                debug=False,
                provider="cpu",
            )
            return sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=model_cfg))

        raise ValueError(f"Unsupported TTS_ENGINE '{engine}'. Supported: kokoro, supertonic, vits.")

    def resolve_speaker_id(self, voice: str | None) -> int:
        assert self._tts is not None
        max_sid = max(0, int(self._tts.num_speakers) - 1)
        raw = (voice or self._config.tts_default_voice or "alloy").strip().lower()
        if raw.isdigit():
            sid = int(raw)
            return min(sid, max_sid)
        sid = _OPENAI_VOICE_ALIASES_V10.get(raw, 0)
        return min(sid, max_sid)

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> tuple[np.ndarray, int]:
        if self._tts is None:
            self.load()
        assert self._tts is not None
        sid = self.resolve_speaker_id(voice)
        clamped_speed = max(0.25, min(4.0, float(speed)))
        audio = self._tts.generate(text, sid=sid, speed=clamped_speed)
        samples = np.asarray(audio.samples, dtype=np.float32)
        return samples, int(audio.sample_rate)
