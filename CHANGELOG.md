# Changelog

All notable changes to `quraq` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
