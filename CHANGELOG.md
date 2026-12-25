# Changelog

All notable changes to `quraq` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Documentation
- Version 1.0.1 does not always drop music between two phrases of one recording: it added words in 10 of 120 test recordings. [ARCHITECTURE](docs/ARCHITECTURE.md) said that such gaps are dropped. The measurement is in [BENCHMARKS](docs/BENCHMARKS.md#long-recordings-and-recordings-without-speech).

## [1.0.1] - 2026-12-25

Corrective release. The weights of both models are unchanged. The fixes are in the model server, the Python runtime, the examples and the documentation.

**To upgrade:** reinstall `quraq` in both environments with the new extras (`quraq[stream]` and `quraq[serve]`), restart the model servers, and transcribe affected recordings again.

### Defects of 1.0.0, fixed
- **Quraq-1.7B gave wrong text on long recordings, without an error.** Errors grew with length: against clip-by-clip decoding, about +5 pp at 46 s, +8 pp at 60 s and +44 pp at 120 s through the server. Passed whole, 12 recordings of 120 s had a WER of 43.8% and nine of 300 s had 79.2% (README call); cut at pauses, the 300 s recordings had 7.6% through the server. Kazakh output stopped at the 512-token limit. This affected everyone who gave the model a recording longer than about 45 s: the README example, `python -m quraq.serve_bridge`, and gateway uploads longer than 45 s. Now the server cuts long recordings at pauses: above 35 s into pieces of at most 25 s for the 1.7B, and above 28 s into pieces of at most 12 s for Stream. In your own code use `quraq.speech_segmentation.cut_long_audio`.
- **Quraq-Stream-0.6B had a WER of about 89% on recordings longer than 45 s.** Above 45 s the server decoded in 320 ms chunks with 160 ms of look-ahead, which the encoder was not trained for: 89.0% at 60 s and 88.4% at 120 s, against 14.7% and 15.3% for the same clips decoded one by one, and no confidence value. It affected recordings sent to the Stream model alone (`--backend stream`, `cascade_mode=stream`, deployments without the 1.7B model, and `auto` mode while the 1.7B model was down). A single pass over a long recording also lost words from about 30 s on. Chunked decoding is removed. The server cuts recordings longer than 28 s at pauses into pieces of at most 12 s and decodes them in batches of 8, as `cut_long_audio(..., model="stream")` does for you.
- **Quraq-1.7B wrote text for audio without speech.** On 300 clips of noise, tones, hum and silence it wrote text for all 300, mostly `Продолжение следует...` and `Thank you.`; the base model Qwen3-ASR-1.7B did so for 7. It affected everybody who sends clips without speech. Quraq-Stream-0.6B wrote words for 235 of the same clips. Now the server and `cut_long_audio` check for speech with Silero VAD first: without speech the transcript is empty and no model runs. In a final check the server wrote text for 7 of the 300 clips and 8 of 400 including 100 more with music and environmental sounds (Stream: words for 5 of 300 and 5 of 400). An empty draft is not sent to the 1.7B model in `auto` mode.
- **The Quraq-Stream-0.6B example failed on stereo and on files that were not 16 kHz.** Stereo at other rates raised an error; stereo at 16 kHz was mixed wrongly (WER 41.8% instead of 13.9%); mono at 44.1 or 48 kHz was resampled by linear interpolation. `transcribe_batch` now mixes to mono and resamples with a polyphase filter.
- **Linear 8 to 16 kHz resampling in the server** cost about 0.1 to 0.5 pp WER. It now uses a polyphase filter (`scipy`, installed with the `serve` and `stream` extras); linear interpolation remains only when `scipy` is missing.

### What remains
- Joined long recordings are still about 1 pp worse than the same clips decoded one by one (Stream +1.4 pp, Quraq-1.7B +1.0 pp).
- A recording with less than 0.2 s of detected speech returns empty text, 2 of 5,873 test clips (short phrases) were emptied that way, and about 1 to 2% of clips without speech still produce text (8 of 400 for the 1.7B, 5 of 400 for Stream).
- Cutting costs time: a 5 minute recording takes about 4 s with Quraq-1.7B on one H200 (at most 7 s over nine recordings).
- Single utterances just above the limit can be slightly worse than in 1.0.0; see [BENCHMARKS](docs/BENCHMARKS.md#long-recordings-and-recordings-without-speech).
- `quraq benchmark` does not cut recordings or check for speech. Use clips of at most 28 s with it.

### Changed
- The 45 s rule of the server and `transcribe_streaming_chunked` are removed. A Stream draft of a long recording now has a confidence, so `auto` mode rates it like any other draft.
- New extra `quraq[serve]` for the 1.7B environment; the `stream` extra and the model servers need `silero-vad` and `onnxruntime`.

### Documentation
- README examples and model cards use `cut_long_audio`. The cards list the defects above and who was affected.
- WebSocket limits are documented: send audio in real time, and the gateway drops speech quieter than about −36 dBFS (`--vad-energy-threshold`).
- Licences: `farabi-lab/kazakh-stt` is AFL-3.0 on Hugging Face and CC BY-SA 3.0 on OpenSLR; the source of `Vikhrmodels/ToneBooks` states no licence; the `yodas-granary` CC-BY label is the uploaders' statement; ISSAI asks for an attribution notice for KSC2 (CC BY 4.0). See [docs/DATA_LICENSE_POLICY.md](docs/DATA_LICENSE_POLICY.md) and [NOTICE](NOTICE).
- Test overlap, now stated in [docs/BENCHMARKS.md](docs/BENCHMARKS.md): judging by file names, 31 of 333 `farabi_kk` test speakers also occur in training; 8 `open_calls_ru` clips and 2 `sova_ru` clips are recordings that also occur in the SOVA training part; the `tel8k` sets use the training augmentation. Official KSC2 test clips are in the training data, so Quraq 1.0 must not be evaluated on KSC2 test. No published number changed.

## [1.0.0] - 2026-12-25

First public release.

### Models
- **Quraq-1.7B v1.0** ([`unbatch/quraq-1.7b`](https://huggingface.co/unbatch/quraq-1.7b), Apache-2.0): Kazakh, Russian, English and mixed speech, with punctuation and numbers as digits.
- **Quraq-Stream-0.6B v1.0** ([`unbatch/quraq-stream-0.6b`](https://huggingface.co/unbatch/quraq-stream-0.6b), CC-BY-4.0): fast CTC model for live audio, with an ONNX export.

### Toolkit
- **Serving:** `quraq-serve`, a Rust gateway with an OpenAI-compatible upload endpoint, a WebSocket for live audio and automatic routing between the two models; `python -m quraq.serve_bridge` hosts the models.
- **Text:** mixed-script spelling rules, number formatting (`quraq itn`) and filler removal (`quraq clean-speech`).
- **Evaluation:** WER, CER, code-switching metrics, punctuation and casing F1 (`quraq benchmark`, `quraq eval`, `quraq eval-calls`, `quraq eval-cascade`).
- **Data:** licence gate for training data, ingestion, telephony augmentation and synthetic code-switching.
- **Training:** trainers for both models and an experimental SALM track.
- **Export:** ONNX export of the streaming model with a numerical check against PyTorch.
