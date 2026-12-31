from __future__ import annotations

import logging
import os
import shutil
import tarfile
from pathlib import Path

import httpx

from .config import ASR_PRESETS, TTS_PRESETS, ModelPreset, VAD_FILES

logger = logging.getLogger(__name__)


def _download_file(url: str, dest: Path, timeout_sec: float = 600.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s -> %s", url, dest)
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=timeout_sec) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dest


def _safe_extract_tar(archive_path: Path, target_dir: Path) -> None:
    target_root = target_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tar:
        for member in tar.getmembers():
            member_path = (target_root / member.name).resolve()
            if not str(member_path).startswith(str(target_root) + os.sep) and member_path != target_root:
                raise RuntimeError(f"Refusing to extract unsafe tar path: {member.name}")
        tar.extractall(path=target_root)


def ensure_preset_dir(
    models_dir: Path,
    preset: ModelPreset,
    base_url: str,
    *,
    auto_download: bool = True,
) -> Path:
    """Return extracted directory path for a model preset, downloading if missing."""
    model_dir = models_dir / preset.dir_name
    if model_dir.is_dir() and any(model_dir.iterdir()):
        return model_dir

    if not auto_download:
        raise FileNotFoundError(
            f"Model directory not found: {model_dir} (AUTO_DOWNLOAD_MODELS=false)."
        )

    models_dir.mkdir(parents=True, exist_ok=True)
    archive_path = models_dir / preset.archive
    url = f"{base_url.rstrip('/')}/{preset.archive}"
    try:
        if not archive_path.is_file():
            _download_file(url, archive_path)
        logger.info("Extracting %s -> %s", archive_path, models_dir)
        _safe_extract_tar(archive_path, models_dir)
    finally:
        if archive_path.exists():
            archive_path.unlink(missing_ok=True)

    if not model_dir.is_dir():
        # Handle archives whose top-level directory name differs slightly.
        candidates = [p for p in models_dir.iterdir() if p.is_dir() and preset.key in p.name]
        if candidates:
            shutil.move(str(candidates[0]), str(model_dir))
        else:
            raise FileNotFoundError(f"Extracted archive did not produce {model_dir}")
    return model_dir


def resolve_asr_model_dir(
    models_dir: Path,
    model_spec: str,
    base_url: str,
    *,
    auto_download: bool = True,
) -> tuple[Path, ModelPreset | None]:
    local = Path(model_spec)
    if local.is_dir():
        return local, None
    preset = ASR_PRESETS.get(model_spec)
    if preset is None:
        raise ValueError(
            f"Unknown ASR_MODEL '{model_spec}'. Provide a local directory path or one of: "
            f"{', '.join(ASR_PRESETS)}"
        )
    return ensure_preset_dir(models_dir, preset, base_url, auto_download=auto_download), preset


def resolve_tts_model_dir(
    models_dir: Path,
    model_spec: str,
    base_url: str,
    *,
    auto_download: bool = True,
) -> tuple[Path, ModelPreset | None]:
    local = Path(model_spec)
    if local.is_dir():
        return local, None
    preset = TTS_PRESETS.get(model_spec)
    if preset is None:
        raise ValueError(
            f"Unknown TTS_MODEL '{model_spec}'. Provide a local directory path or one of: "
            f"{', '.join(TTS_PRESETS)}"
        )
    return ensure_preset_dir(models_dir, preset, base_url, auto_download=auto_download), preset


def resolve_vad_model_path(
    models_dir: Path,
    vad_spec: str,
    base_url: str,
    *,
    auto_download: bool = True,
) -> Path:
    local = Path(vad_spec)
    if local.is_file():
        return local
    dest = models_dir / vad_spec
    if dest.is_file():
        return dest
    if vad_spec not in VAD_FILES:
        raise ValueError(
            f"Unknown ASR_VAD_MODEL '{vad_spec}'. Provide a local file path or one of: "
            f"{', '.join(sorted(VAD_FILES))}"
        )
    if not auto_download:
        raise FileNotFoundError(
            f"VAD model file not found: {dest} (AUTO_DOWNLOAD_MODELS=false)."
        )
    url = f"{base_url.rstrip('/')}/{vad_spec}"
    return _download_file(url, dest, timeout_sec=120.0)
