"""Benchmark self-hosted sherpa-onnx ASR models on CPU vs OpenAI STT.

Usage:
    uv run python scripts/benchmark_asr.py [--threads 4] [--openai-key-env OPENAI_API_KEY]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np

from speech_service.asr import AsrEngine
from speech_service.audio import decode_audio_bytes
from speech_service.config import ServiceConfig
from speech_service.models import resolve_asr_model_dir, resolve_vad_model_path

TEST_CASES = [
    {
        "id": "zh_restaurant",
        "lang": "zh",
        "text": "帮我找一下涩谷车站附近评分高一点、晚上十点还在营业的拉面店，两个人去。",
    },
    {
        "id": "zh_reservation",
        "lang": "zh",
        "text": "明天晚上七点半我想订一家安静一点的日料，不要太贵，最好靠近地铁口，我海鲜过敏。",
    },
    {
        "id": "zh_ja_mixed",
        "lang": "zh",
        "text": "我想去渋谷的鳥貴族吃烧鸟，顺便帮我问一下他们能不能刷信用卡。",
    },
    {
        "id": "ja_booking",
        "lang": "ja",
        "text": "明日の夜七時に二名で予約したいのですが、禁煙席は空いていますか？電話番号も教えてください。",
    },
    {
        "id": "ja_search",
        "lang": "ja",
        "text": "新宿駅の近くで評価の高い寿司屋を探しています。予算は一人五千円くらいです。",
    },
    {
        "id": "en_booking",
        "lang": "en",
        "text": "Can you find a quiet Italian restaurant near Shibuya station for two people tomorrow at 7:30 PM?",
    },
    {
        "id": "en_numbers",
        "lang": "en",
        "text": "My callback phone number is 090-1234-2810, and please mention I have a peanut allergy.",
    },
]

SILENCE_ID = "silence_1s"

CANDIDATE_MODELS = [
    "sense-voice-funasr-nano-int8-2025-12-17",
    "qwen3-asr-0.6b-int8",
    "whisper-turbo",
    "sense-voice-int8-2025-09-09",
]


def _normalize_for_cer(text: str) -> str:
    lowered = text.lower()
    return re.sub(r"[\s.,!?;:、。！？「」『』()（）\[\]\"'’”“・\-—]", "", lowered)


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    ref = _normalize_for_cer(reference)
    hyp = _normalize_for_cer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / len(ref)


def _make_silence_wav(path: Path, seconds: float = 1.0, sample_rate: int = 16000) -> None:
    import wave

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(seconds * sample_rate))


def _generate_openai_tts_samples(audio_dir: Path, base_url: str, api_key: str) -> list[dict[str, str]]:
    audio_dir.mkdir(parents=True, exist_ok=True)
    clips: list[dict[str, str]] = []
    with httpx.Client(timeout=60.0) as client:
        for case in TEST_CASES:
            out_path = audio_dir / f"{case['id']}.mp3"
            if not out_path.is_file():
                resp = client.post(
                    f"{base_url.rstrip('/')}/audio/speech",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": "gpt-4o-mini-tts",
                        "voice": "coral" if case["lang"] == "zh" else ("sage" if case["lang"] == "ja" else "alloy"),
                        "input": case["text"],
                        "response_format": "mp3",
                    },
                )
                resp.raise_for_status()
                out_path.write_bytes(resp.content)
            clips.append({**case, "path": str(out_path)})
    silence_path = audio_dir / f"{SILENCE_ID}.wav"
    if not silence_path.is_file():
        _make_silence_wav(silence_path, seconds=1.0)
    clips.append({"id": SILENCE_ID, "lang": "", "text": "", "path": str(silence_path)})
    return clips


def _run_openai_stt(clips: list[dict[str, str]], base_url: str, api_key: str, model: str) -> dict[str, object]:
    results = []
    cers = []
    silence_ok = True
    total_ms = 0
    total_audio_s = 0.0
    with httpx.Client(timeout=60.0) as client:
        for clip in clips:
            raw = Path(clip["path"]).read_bytes()
            decoded = decode_audio_bytes(raw)
            total_audio_s += decoded.duration_seconds
            started = time.perf_counter()
            files = {"file": (Path(clip["path"]).name, raw, "audio/mpeg" if clip["path"].endswith(".mp3") else "audio/wav")}
            data = {"model": model, "response_format": "json"}
            if clip["lang"]:
                data["language"] = clip["lang"]
            resp = client.post(
                f"{base_url.rstrip('/')}/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                files=files,
                data=data,
            )
            resp.raise_for_status()
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            total_ms += elapsed_ms
            hyp = resp.json().get("text", "").strip()
            score = cer(clip["text"], hyp)
            if clip["id"] == SILENCE_ID:
                silence_ok = hyp == ""
            else:
                cers.append(score)
            results.append({"id": clip["id"], "ref": clip["text"], "hyp": hyp, "cer": round(score, 4), "ms": elapsed_ms, "audio_s": round(decoded.duration_seconds, 2)})
    avg_cer = sum(cers) / len(cers) if cers else 0.0
    return {
        "model": f"openai:{model}",
        "avg_cer": round(avg_cer, 4),
        "avg_ms": int(total_ms / len(clips)),
        "rtf": round((total_ms / 1000.0) / total_audio_s, 3) if total_audio_s else 0.0,
        "silence_clean": silence_ok,
        "results": results,
    }


def _eval_local_worker(model_key: str, models_dir: str, threads: int, vad_enabled: bool, clips_json: str) -> dict[str, object]:
    """Run each local model in a clean subprocess so peak RSS is measured accurately."""
    from speech_service.config import ASR_PRESETS

    clips = json.loads(clips_json)
    preset = ASR_PRESETS.get(model_key)
    cfg = ServiceConfig(
        models_dir=Path(models_dir),
        asr_enabled=True,
        asr_model=model_key,
        asr_engine=preset.engine if preset else "sensevoice",
        asr_threads=threads,
        asr_vad_enabled=vad_enabled,
        asr_vad_model="silero_vad_v5.onnx",
        auto_download_models=True,
    )
    t_load = time.perf_counter()
    engine = AsrEngine(cfg)
    engine.load()
    load_ms = int((time.perf_counter() - t_load) * 1000)

    # Warm up once on the first clip.
    warmup_decoded = decode_audio_bytes(Path(clips[0]["path"]).read_bytes())
    engine.transcribe(warmup_decoded.samples, warmup_decoded.sample_rate, language=clips[0]["lang"] or None)

    results = []
    cers = []
    silence_ok = True
    total_ms = 0
    total_audio_s = 0.0
    for clip in clips:
        raw = Path(clip["path"]).read_bytes()
        decoded = decode_audio_bytes(raw)
        total_audio_s += decoded.duration_seconds
        started = time.perf_counter()
        out = engine.transcribe(decoded.samples, decoded.sample_rate, language=clip["lang"] or None)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        total_ms += elapsed_ms
        score = cer(clip["text"], out.text)
        if clip["id"] == SILENCE_ID:
            silence_ok = out.text == ""
        else:
            cers.append(score)
        results.append(
            {
                "id": clip["id"],
                "ref": clip["text"],
                "hyp": out.text,
                "cer": round(score, 4),
                "ms": elapsed_ms,
                "audio_s": round(decoded.duration_seconds, 2),
                "lang": out.language,
            }
        )

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    avg_cer = sum(cers) / len(cers) if cers else 0.0
    return {
        "model": model_key,
        "threads": threads,
        "vad": vad_enabled,
        "load_ms": load_ms,
        "peak_rss_mb": rss_mb,
        "avg_cer": round(avg_cer, 4),
        "avg_ms": int(total_ms / len(clips)),
        "rtf": round((total_ms / 1000.0) / total_audio_s, 3) if total_audio_s else 0.0,
        "silence_clean": silence_ok,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", default="")
    parser.add_argument("--models-dir", default="./models")
    parser.add_argument("--audio-dir", default="./bench_artifacts/audio")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--models", nargs="*", default=CANDIDATE_MODELS)
    parser.add_argument("--openai-base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--openai-api-key", default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--skip-openai", action="store_true")
    parser.add_argument("--out", default="./bench_artifacts/report.json")
    args = parser.parse_args()

    if args.worker:
        clips_json = sys.stdin.read()
        data = _eval_local_worker(args.model, args.models_dir, args.threads, True, clips_json)
        print(json.dumps(data, ensure_ascii=False))
        return

    audio_dir = Path(args.audio_dir)
    if args.openai_api_key:
        clips = _generate_openai_tts_samples(audio_dir, args.openai_base_url, args.openai_api_key)
    else:
        raise SystemExit("OPENAI_API_KEY is required to generate benchmark audio clips.")

    # Pre-download VAD & models up front so subprocess load_ms measures actual load time.
    resolve_vad_model_path(Path(args.models_dir), "silero_vad_v5.onnx", ServiceConfig.asr_model_base_url, auto_download=True)
    reports = []

    if not args.skip_openai:
        print(">> Running OpenAI gpt-4o-mini-transcribe baseline...")
        openai_rep = _run_openai_stt(clips, args.openai_base_url, args.openai_api_key, "gpt-4o-mini-transcribe")
        reports.append(openai_rep)
        print(f"   CER={openai_rep['avg_cer']:.4f} avg={openai_rep['avg_ms']}ms rtf={openai_rep['rtf']} silence_clean={openai_rep['silence_clean']}")

    for model_key in args.models:
        print(f">> Preparing & benchmarking {model_key} (threads={args.threads})...")
        try:
            resolve_asr_model_dir(Path(args.models_dir), model_key, ServiceConfig.asr_model_base_url, auto_download=True)
            proc = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--worker",
                    "--model",
                    model_key,
                    "--models-dir",
                    args.models_dir,
                    "--threads",
                    str(args.threads),
                ],
                input=json.dumps(clips, ensure_ascii=False),
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            if proc.returncode != 0:
                print(f"   FAILED ({proc.returncode}): {proc.stderr[-500:]}")
                reports.append({"model": model_key, "error": proc.stderr[-300:]})
                continue
            line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
            rep = json.loads(line)
            reports.append(rep)
            print(
                f"   CER={rep['avg_cer']:.4f} avg={rep['avg_ms']}ms rtf={rep['rtf']} "
                f"rss={rep['peak_rss_mb']}MB load={rep['load_ms']}ms silence_clean={rep['silence_clean']}"
            )
        except Exception as exc:
            print(f"   ERROR: {exc}")
            reports.append({"model": model_key, "error": str(exc)})

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark report to {out_path}")


if __name__ == "__main__":
    main()
