"""Pre-download configured ASR / VAD / TTS models into MODELS_DIR."""

from __future__ import annotations

import logging

from speech_service.config import ServiceConfig
from speech_service.models import (
    resolve_asr_model_dir,
    resolve_tts_model_dir,
    resolve_vad_model_path,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    cfg = ServiceConfig.from_env()
    if cfg.asr_enabled:
        asr_dir, _ = resolve_asr_model_dir(
            cfg.models_dir,
            cfg.asr_model,
            cfg.asr_model_base_url,
            auto_download=True,
        )
        logger.info("ASR model ready: %s", asr_dir)
        if cfg.asr_vad_enabled:
            vad_path = resolve_vad_model_path(
                cfg.models_dir,
                cfg.asr_vad_model,
                cfg.asr_model_base_url,
                auto_download=True,
            )
            logger.info("VAD model ready: %s", vad_path)
    if cfg.tts_enabled:
        tts_dir, _ = resolve_tts_model_dir(
            cfg.models_dir,
            cfg.tts_model,
            cfg.tts_model_base_url,
            auto_download=True,
        )
        logger.info("TTS model ready: %s", tts_dir)


if __name__ == "__main__":
    main()
