# Model Selection & CPU Benchmark Guide

> Last benchmarked: **2026-12-31** | Runtime: `sherpa-onnx 2.0.4` (`cpu` provider, `num_threads=4`, Silero VAD `silero_vad_v5.onnx`) | Architecture: `x86_64`

This document records **actual measured results** so future model upgrades do not have to re-test previously evaluated or broken models.

---

## 1. Quick Decision Matrix

| Use Case | Recommended Model | Engine (`ASR_ENGINE` / `TTS_ENGINE`) | Approx RAM (RSS) | Avg Latency (4 threads) |
| --- | --- | --- | ---: | ---: |
| **Default Interactive Voice Input (CPU, shared host)** | **`sense-voice-funasr-nano-int8-2025-12-17`** | `sensevoice` | **~493 MB** | **~0.52s** |
| **Higher Quality (punctuation, casing, JA kanji)** | **`qwen3-asr-0.6b-int8`** | `qwen3_asr` | ~1.87 GB | ~2.36s |
| **Offline / Batch High Accuracy (digits + punct)** | `whisper-turbo` | `whisper` | ~1.87 GB | ~7.00s |
| **Best Possible Quality / Zero Infra Overhead** | OpenAI `gpt-4o-mini-transcribe` | Cloud API | — | ~1.15s |
| **Default TTS (fast, multi-lang, 44.1 kHz)** | **`supertonic-3-tts-int8`** | `supertonic` | **~503 MB** | **`1.44s` / `6.78s` audio (`RTF=0.21`)** |
| **TTS w/ More ZH/EN/JA Voices (slower on CPU)** | `kokoro-int8-multi-lang-v1_0` | `kokoro` | ~473 MB | `6.61s` / `4.54s` audio (`RTF=1.45`) |

> **Combined Docker footprint** (`sense-voice-funasr-nano-int8-2025-12-17` + `supertonic-3-tts-int8` both loaded simultaneously): **~648 MiB live RAM** (`--cpus=4 --memory=2500m`).

---

## 2. ASR Benchmark Summary (`threads=4`)

### Test Dataset
7 multilingual audio clips generated via OpenAI `gpt-4o-mini-tts` (Mandarin, Mandarin+Japanese code-switching, Japanese, English, callback phone digits, allergy constraints) plus 1 silent 16kHz mono WAV (`silence_1s.wav`).

| Model | Release | Archive Size | Load Time | Peak RSS | Avg Latency | RTF | Raw CER* | Silence Clean | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `openai:gpt-4o-mini-transcribe` | Cloud | — | — | Cloud | `1152ms` | `0.136` | **`0.0807`** | Yes | Baseline |
| **`sense-voice-funasr-nano-int8-2025-12-17`** | 2025-12-17 | 178 MB | `1463ms` | **`493.1 MB`** | **`521ms`** | **`0.062`** | `0.1923` | Yes | **Default** |
| **`qwen3-asr-0.6b-int8`** | 2026-03-25 | 837 MB | `5013ms` | `1869.0 MB` | `2358ms` | `0.279` | **`0.1752`** | Yes | **Quality Preset** |
| `whisper-turbo` | 2024-10 | 537 MB | `2906ms` | `1866.6 MB` | `7001ms` | `0.828` | `0.0963` | Yes | Batch Only |
| `sense-voice-int8-2025-09-09` | 2025-09-09 | 158 MB | `1442ms` | `432.7 MB` | `513ms` | `0.061` | `0.3603` | Yes | Superseded |
| `rumble-2-flash-int8` | 2026-12-04 | 533 MB | `2757ms` | `1316.3 MB` | `2412ms` | `0.285` | `1.3668` | Yes | **Rejected** |
| `funasr-nano-int8` (LLM) | 2025-12-30 | 802 MB | `7076ms` | `1897.3 MB` | `4369ms` | `0.517` | `3.5248` | Yes | **Rejected** |
| `cohere-transcribe-2.0-nano-int8` | 2026-12 | 492 MB | `3560ms` | `1278.1 MB` | — | — | `1.0000` | Yes | **Rejected** |

*\*Why Raw CER overstates errors for SenseVoice / Qwen3-ASR*: Both models transcribe spoken numbers/times as words (`zero nine zero...` vs `090-1234-2810`, `seven thirty p.m.` vs `7:30 PM`). When consumed by an LLM chat agent, word and digit forms have identical semantic meaning.

---

## 3. Side-by-Side Transcript Samples

### Reference Texts
- `zh_restaurant`: `帮我找一下涩谷车站附近评分高一点、晚上十点还在营业的拉面店，两个人去。`
- `zh_reservation`: `明天晚上七点半我想订一家安静一点的日料，不要太贵，最好靠近地铁口，我海鲜过敏。`
- `zh_ja_mixed`: `我想去渋谷的鳥貴族吃烧鸟，顺便帮我问一下他们能不能刷信用卡。`
- `ja_booking`: `明日の夜七時に二名で予約したいのですが、禁煙席は空いていますか？電話番号も教えてください。`
- `ja_search`: `新宿駅の近くで評価の高い寿司屋を探しています。予算は一人五千円くらいです。`
- `en_booking`: `Can you find a quiet Italian restaurant near Shibuya station for two people tomorrow at 7:30 PM?`
- `en_numbers`: `My callback phone number is 090-1234-2810, and please mention I have a peanut allergy.`

### Observed Key Differences (Working Models)

| Clip | `openai:gpt-4o-mini-transcribe` | `sense-voice-funasr-nano-int8-2025-12-17` | `qwen3-asr-0.6b-int8` | `whisper-turbo` |
| --- | --- | --- | --- | --- |
| `zh_reservation` | Accurate + punctuation | Accurate (no punct) | Accurate + punctuation | `海鲜`→`海鮮` (trad.) |
| `zh_ja_mixed` | `渋谷`→`石鼓` (TTS pron.) | `渋谷`→`石谷` | `渋谷`→`石谷` | `渋谷`→`十谷` |
| `ja_booking` | Accurate (`7時`/`2名`) | `禁煙席`→`金煙席`、`空いて`→`開いて` | `禁煙席`→`金円席` | Accurate (`7時`/`2名`) |
| `ja_search` | Accurate (`5,000円`) | `新宿`→`新熟`、`寿司`→`スシ` | **CER `0.00` (exact)** | `探して`→`定して` |
| `en_booking` | Exact (`7:30 p.m.`) | Lowercase, `Shibuya`→`sha`, clipped `p` | Exact words + casing (`seven thirty p.m.`) | Exact (`7.30pm`) |
| `en_numbers` | Exact (`090-1234-2810`) | Exact words (digits spelled out, no punct) | Exact words + casing (digits spelled out) | Exact (`090-1234-2810`) |
| `silence_1s` | `""` | `""` | `""` | `""` |

**Takeaway**:
- Pick **`sense-voice-funasr-nano-int8-2025-12-17`** when you need fast (~0.5s), low-RAM (~493 MB) voice input on shared CPU hosts.
- Pick **`qwen3-asr-0.6b-int8`** when you have ~2 GB RAM available and care about clean punctuation, casing, proper English nouns (`Shibuya Station`), and accurate Japanese kanji.
- Pick **`whisper-turbo`** only when exact digit formatting matters more than latency (~7s/clip on 4 CPU threads).

---

## 4. Rejected / Broken Models Log (Do Not Re-Test Until Upstream Updates)

| Model | `sherpa-onnx` Version | Exact Failure Mode | Re-test Trigger |
| --- | --- | --- | --- |
| `sense-voice-int8-2025-09-09` | `2.0.4` | Drops Japanese particles (`明日夜七时二名予约禁宴席空电话番号教下`) and misspells English (`PENAT ALERY`, `SHBUA`). | Superseded permanently by `2025-12-17`. |
| `funasr-nano-int8` (2025-12-30 LLM) | `2.0.4` | Empty output on 4/7 clips; infinite repetition loop (`打开这个界面` × 20) and unrelated hallucination (`对方的队友已经死了`). | New `sherpa-onnx` release or FP16/non-INT8 export. |
| `rumble-2-flash-int8` (2026-12-04) | `2.0.4` | Repetition loop and cross-script garbage (`ужас`, `the word "the"`) **even on its own bundled `test_wavs/en.wav` and `vi.wav`**. | Upstream re-export fix for `qwen3-asr` decoder quantization. |
| `cohere-transcribe-2.0-nano-int8` | `2.0.4` | Every decode throws `Got invalid dimensions for input: in_n_layer_self_k_cache index: 4 Got: 0 Expected: 128` across `zh`, `ja`, and `en`. | Upstream `sherpa-onnx` fix for `cohere-transcribe` KV-cache shape. |

---

## 5. TTS Benchmark Summary (`threads=4`)

| Model | Release | Sample Rate | Speakers | Output Duration | Synthesis Time | RTF | Peak RSS | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`supertonic-3-tts-int8`** | 2026-05-11 | **44.1 kHz** | 10 | `6.78s` | **`1443ms`** | **`0.21`** | `503 MB` | **Default** — 7x faster than Kokoro, 31 languages, zero OOV skips |
| `kokoro-int8-multi-lang-v1_0` | 2025 | 24 kHz | 54 | `4.54s` | `6607ms` | `1.45` | `473 MB` | Skipped OOV words `'Shibuya'`, `'7'`, `'30'` without extra FST wiring |

---

## 6. How to Evaluate a Future Model (Upgrade SOP)

Follow this order before changing defaults in `.env.example` or `src/speech_service/config.py`:

1. **Check available release assets**:
   ```bash
   gh api repos/k2-fsa/sherpa-onnx/releases/tags/asr-models --jq '.assets[].name'
   gh api repos/k2-fsa/sherpa-onnx/releases/tags/tts-models --jq '.assets[].name'
   ```
2. **Smoke test the model's bundled `test_wavs/` first** (catches broken INT8 exports and KV-cache mismatches in 10 seconds before benchmarking).
3. **Run the benchmark script against the same baseline (`--threads 4`)**:
   ```bash
   OPENAI_API_KEY=... uv run python scripts/benchmark_asr.py \
     --threads 4 \
     --models <new-model-key> sense-voice-funasr-nano-int8-2025-12-17 qwen3-asr-0.6b-int8
   ```
4. **Always inspect per-sentence transcripts** (not just aggregate CER) for:
   - Silent audio returning `""` (zero hallucination)
   - Japanese particles & kanji accuracy
   - Chinese/Japanese/English mixed terms & allergy words
   - Repetition loops or empty outputs
5. **Promotion criteria**:
   - **Replace default ASR** only if quality matches or beats `sense-voice-funasr-nano-int8-2025-12-17`, avg latency stays `<= 1.5s` on 4 CPU threads, peak RSS stays `<= 1.0 GB`, and `silence_clean` is `True`.
   - **Replace quality preset** only if quality beats `qwen3-asr-0.6b-int8` at `<= 3.0s` avg latency and `<= 2.2 GB` RSS.
6. **Record results here** (both winners and rejected models with failure reasons) so future sessions stay fast.
