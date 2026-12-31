from __future__ import annotations

import asyncio
import hmac
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, Request, Response, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from . import __version__
from .asr import AsrEngine
from .audio import (
    AudioProcessingError,
    SPEECH_CONTENT_TYPES,
    decode_audio_bytes,
    encode_pcm_float32,
)
from .config import ServiceConfig
from .tts import TtsEngine

logger = logging.getLogger(__name__)


def _openai_error(status_code: int, message: str, *, err_type: str = "invalid_request_error", code: str | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "code": code,
            }
        },
    )


class SpeechRequest(BaseModel):
    model: str | None = None
    input: str = Field(..., min_length=1)
    voice: str | None = None
    response_format: str = "mp3"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)


def create_app(
    config: ServiceConfig | None = None,
    *,
    asr_engine: AsrEngine | None = None,
    tts_engine: TtsEngine | None = None,
) -> FastAPI:
    cfg = config or ServiceConfig.from_env()
    asr = asr_engine if asr_engine is not None else (AsrEngine(cfg) if cfg.asr_enabled else None)
    tts = tts_engine if tts_engine is not None else (TtsEngine(cfg) if cfg.tts_enabled else None)
    asr_sem = asyncio.Semaphore(cfg.asr_max_concurrency)
    tts_sem = asyncio.Semaphore(cfg.tts_max_concurrency)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if cfg.preload_models:
            if asr is not None:
                await asyncio.to_thread(asr.load)
            if tts is not None:
                await asyncio.to_thread(tts.load)
        yield

    app = FastAPI(
        title="speech-service",
        version=__version__,
        lifespan=lifespan,
    )

    async def verify_auth(authorization: str | None = Header(default=None)) -> None:
        if not cfg.api_key:
            return
        if not authorization or not authorization.lower().startswith("bearer "):
            raise _AuthError("Missing or invalid Authorization header.")
        token = authorization[7:].strip()
        if not hmac.compare_digest(token, cfg.api_key):
            raise _AuthError("Invalid API key.")

    class _AuthError(Exception):
        def __init__(self, message: str) -> None:
            self.message = message

    @app.exception_handler(_AuthError)
    async def _handle_auth_error(_request: Request, exc: _AuthError) -> JSONResponse:
        return _openai_error(
            401,
            exc.message,
            err_type="authentication_error",
            code="invalid_api_key",
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "asr": {
                "enabled": cfg.asr_enabled,
                "loaded": bool(asr and asr.is_loaded),
                "engine": cfg.asr_engine if cfg.asr_enabled else None,
                "model": cfg.asr_model if cfg.asr_enabled else None,
                "public_model": cfg.asr_public_model if cfg.asr_enabled else None,
                "vad_enabled": cfg.asr_vad_enabled if cfg.asr_enabled else False,
            },
            "tts": {
                "enabled": cfg.tts_enabled,
                "loaded": bool(tts and tts.is_loaded),
                "engine": cfg.tts_engine if cfg.tts_enabled else None,
                "model": cfg.tts_model if cfg.tts_enabled else None,
                "public_model": cfg.tts_public_model if cfg.tts_enabled else None,
                "speakers": tts.num_speakers if tts else 0,
            },
        }

    @app.get("/v1/models", dependencies=[Depends(verify_auth)])
    async def list_models() -> dict[str, Any]:
        created = int(time.time())
        models: list[dict[str, Any]] = []
        if cfg.asr_enabled:
            seen: set[str] = set()
            for model_id in (cfg.asr_public_model, cfg.asr_model, "whisper-1"):
                if model_id and model_id not in seen:
                    seen.add(model_id)
                    models.append(
                        {"id": model_id, "object": "model", "created": created, "owned_by": "speech-service"}
                    )
        if cfg.tts_enabled:
            seen_tts: set[str] = set()
            for model_id in (cfg.tts_public_model, cfg.tts_model):
                if model_id and model_id not in seen_tts:
                    seen_tts.add(model_id)
                    models.append(
                        {"id": model_id, "object": "model", "created": created, "owned_by": "speech-service"}
                    )
        return {"object": "list", "data": models}

    @app.post("/v1/audio/transcriptions", dependencies=[Depends(verify_auth)])
    async def create_transcription(
        file: UploadFile = File(...),
        model: str | None = Form(default=None),
        language: str | None = Form(default=None),
        prompt: str | None = Form(default=None),
        response_format: str = Form(default="json"),
    ) -> Response:
        del model, prompt  # Accepted for full OpenAI API compatibility.
        if not cfg.asr_enabled or asr is None:
            return _openai_error(503, "ASR service is disabled.", err_type="server_error", code="asr_disabled")

        fmt = (response_format or "json").strip().lower()
        if fmt not in {"json", "text", "verbose_json"}:
            return _openai_error(
                400,
                f"Unsupported response_format '{response_format}'. Supported: json, text, verbose_json.",
                code="unsupported_format",
            )

        raw = await file.read(cfg.asr_max_file_bytes + 1)
        if not raw:
            return _openai_error(400, "Uploaded audio file is empty.", code="empty_file")
        if len(raw) > cfg.asr_max_file_bytes:
            return _openai_error(
                413,
                f"Audio file exceeds maximum allowed size ({cfg.asr_max_file_bytes} bytes).",
                code="file_too_large",
            )

        started = time.perf_counter()
        try:
            async with asr_sem:
                decoded = await asyncio.to_thread(decode_audio_bytes, raw)
                result = await asyncio.to_thread(
                    asr.transcribe,
                    decoded.samples,
                    decoded.sample_rate,
                    language=language,
                )
        except AudioProcessingError as exc:
            return _openai_error(400, f"Invalid audio file: {exc}", code="invalid_audio")
        except Exception:
            logger.exception("ASR transcription failed")
            return _openai_error(500, "Transcription failed.", err_type="server_error", code="transcription_error")

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "ASR ok size=%d audio=%.2fs elapsed=%dms lang=%s chars=%d",
            len(raw),
            result.duration,
            elapsed_ms,
            result.language or "auto",
            len(result.text),
        )

        if fmt == "text":
            return PlainTextResponse(result.text)
        if fmt == "verbose_json":
            return JSONResponse(
                {
                    "task": "transcribe",
                    "language": result.language,
                    "duration": result.duration,
                    "text": result.text,
                    "segments": result.segments,
                }
            )
        return JSONResponse({"text": result.text})

    @app.post("/v1/audio/speech", dependencies=[Depends(verify_auth)])
    async def create_speech(body: SpeechRequest) -> Response:
        if not cfg.tts_enabled or tts is None:
            return _openai_error(503, "TTS service is disabled.", err_type="server_error", code="tts_disabled")

        text = body.input.strip()
        if not text:
            return _openai_error(400, "input text must not be empty.", code="empty_input")
        if len(text) > cfg.tts_max_input_chars:
            return _openai_error(
                400,
                f"input text exceeds maximum length ({cfg.tts_max_input_chars} chars).",
                code="input_too_long",
            )

        fmt = body.response_format.strip().lower()
        if fmt not in SPEECH_CONTENT_TYPES:
            return _openai_error(
                400,
                f"Unsupported response_format '{body.response_format}'. "
                f"Supported: {', '.join(SPEECH_CONTENT_TYPES)}.",
                code="unsupported_format",
            )

        started = time.perf_counter()
        try:
            async with tts_sem:
                samples, sample_rate = await asyncio.to_thread(
                    tts.synthesize,
                    text,
                    voice=body.voice,
                    speed=body.speed,
                )
                audio_bytes, media_type = await asyncio.to_thread(
                    encode_pcm_float32,
                    samples,
                    sample_rate,
                    fmt,
                )
        except AudioProcessingError as exc:
            return _openai_error(500, f"Audio encoding failed: {exc}", err_type="server_error", code="encode_error")
        except Exception:
            logger.exception("TTS synthesis failed")
            return _openai_error(500, "Speech synthesis failed.", err_type="server_error", code="tts_error")

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "TTS ok chars=%d format=%s bytes=%d elapsed=%dms",
            len(text),
            fmt,
            len(audio_bytes),
            elapsed_ms,
        )
        return Response(content=audio_bytes, media_type=media_type)

    return app


app = create_app()
