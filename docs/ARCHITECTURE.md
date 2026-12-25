# Architecture

Quraq has two released speech-to-text models and a gateway that combines them. All parts run on one server.

```mermaid
flowchart LR
    client["Client: HTTP or WebSocket"] --> gateway["quraq-serve gateway"]
    gateway --> stream["Quraq-Stream-0.6B: fast draft"]
    stream --> check{"Draft good enough?"}
    check -->|yes| out["Transcript"]
    check -->|no| flagship["Quraq-1.7B: final text"]
    flagship --> out
```

## Quraq-1.7B

- Base model: [`Qwen/Qwen3-ASR-1.7B`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), 2.0B parameters in total, including the audio encoder. Weights are stored in BF16.
- The base model does not support Kazakh. Fine-tuning adds Kazakh and speech that mixes Kazakh, Russian and English.
- The loss gives more weight to words next to a language switch (2×) and to words that mix two languages, such as `Kubernetes-те` (3×).
- The model accepts a text prompt, so rare names and terms can be passed as context.
- Decoding is greedy and autoregressive. It can repeat itself on noise; see the error analysis in [BENCHMARKS.md](BENCHMARKS.md).

## Quraq-Stream-0.6B

- Base model: the FastConformer encoder of [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), with a new CTC head.
- Vocabulary: 1,024 SentencePiece tokens for Kazakh, Russian and English, including `ә, ғ, қ, ң, ө, ұ, ү, һ, і`.
- Chunked decoding (`transcribe_streaming_chunked`): 320 ms chunks with 2.0 s of left context and 160 ms of right context. The model server uses it for clips longer than 45 s.
- A CTC model cannot fall into a repetition loop, and it gives word timestamps and confidences.
- It exports to ONNX (`quraq export onnx-stream`). The exporter compares ONNX Runtime with PyTorch at two input lengths before it writes the files.

## Gateway

`quraq-serve` is a Rust service (`crates/quraq-serve`). It talks to two model servers started with `python -m quraq.serve_bridge`.

| Endpoint | Purpose |
|---|---|
| `POST /v1/audio/transcriptions` | OpenAI-compatible upload. Extra fields: `cascade_mode`, `clean_speech` |
| `GET /v1/stream` | WebSocket with 16 kHz mono PCM16 audio |
| `GET /healthz`, `GET /readyz` | Liveness and readiness |
| `GET /metrics` | Prometheus metrics |

`cascade_mode` selects the route:

- `stream`: fast model only.
- `flagship`: 1.7B model only.
- `auto` (default): start with the fast model. For an uploaded file, call the 1.7B model when the draft has confidence below 0.92 or none at all (clips longer than 45 s), mixes scripts, or repeats itself. On the WebSocket, every finished phrase goes to the 1.7B model; `--no-always-refine-final` applies the upload rule there too. If the 1.7B model fails temporarily, the draft is returned.

On the WebSocket the client sends binary audio and two JSON messages, `{"type": "config", ...}` and `{"type": "flush"}`. The server sends `partial`, `final`, `flushed` and `error` events. Voice activity detection closes a phrase after a pause. Until then the fast model decodes the whole current phrase again for each `partial`.

## Text output

- Kazakh and Russian words are written in Cyrillic; English terms and brands stay in Latin script.
- A Kazakh suffix on an English word is joined with a hyphen: `TikTok-та`, `API-дан`. The full rules are in [ORTHOGRAPHY.md](ORTHOGRAPHY.md).
- `quraq itn` turns spelled-out numbers, dates and percentages into digits.
- `quraq clean-speech` and the `clean_speech` option remove fillers (`э-э`, `ммм`, `uh`) and stutters. They are off by default.

## Rust tools

| Crate | Purpose |
|---|---|
| `crates/quraq-text` | Edit-distance alignment, CTC beam search with hotwords, word timestamps |
| `crates/quraq-dataprep` | Manifest audit, voice activity detection, splitting of stereo calls |
| `crates/quraq-serve` | The gateway |

The workspace forbids `unsafe` code. Python finds the binaries through `quraq.native` and falls back to pure Python for alignment when they are missing.

## Experimental: Quraq-SALM

`src/quraq/training/salm_model.py` combines the Whisper large-v3-turbo encoder with `issai/Qwen3.5-4B-Kazakh-OptimizedTokenizer`. An early pilot was clearly worse than Quraq-1.7B, so no weights are released.
