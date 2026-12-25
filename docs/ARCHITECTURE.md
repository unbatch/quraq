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
- Decoding is greedy and autoregressive. On audio without speech it writes stock phrases such as `Продолжение следует...`, and on a long recording decoded in one pass it loses text. The model server therefore checks every recording for speech first and cuts long ones at pauses; see [Speech detection and long recordings](#speech-detection-and-long-recordings).

## Quraq-Stream-0.6B

- Base model: the FastConformer encoder of [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), with a new CTC head.
- Vocabulary: 1,024 SentencePiece tokens for Kazakh, Russian and English, including `ә, ғ, қ, ң, ө, ұ, ү, һ, і`.
- One decoding pass per clip. The encoder was trained offline, on whole clips of at most 28 s. Decoding in 320 ms chunks with 160 ms of look-ahead gave about 89% WER and was removed in 1.0.1.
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
- `auto` (default): start with the fast model. For an uploaded file, call the 1.7B model when the draft has confidence below 0.92, mixes scripts, or repeats itself. A draft with no text is not escalated. On the WebSocket, every finished phrase goes to the 1.7B model; `--no-always-refine-final` applies the upload rule there too. If the 1.7B model fails temporarily, the draft is returned.

On the WebSocket the client sends binary audio and two JSON messages, `{"type": "config", ...}` and `{"type": "flush"}`. The server sends `partial`, `final`, `flushed` and `error` events. Send the audio in real time: the gateway drops phrases and reports `final utterance queue saturated` when a client pushes a file faster than it plays. The gateway closes a phrase after 640 ms below an energy threshold or after 25 s. The threshold is `--vad-energy-threshold` (default 0.015 RMS, about −36.5 dBFS). Speech quieter than that is dropped without a message. Loud noise passes this check, but the model server then usually finds no speech in it. Lower the threshold for quiet sources. Until a phrase is closed, the fast model decodes the whole current phrase again for each `partial`.

## Speech detection and long recordings

Both models were trained on clips of at most 28 s. Before a model sees a recording, `python -m quraq.serve_bridge` runs [Silero VAD](https://github.com/snakers4/silero-vad) (MIT licence, installed with the `serve` and `stream` extras) over it:

- No speech: the transcript is empty and no model is called. In `auto` mode an empty draft is not escalated either.
- Speech, at most 28 s (Quraq-Stream-0.6B) or 35 s (Quraq-1.7B): the recording goes to the model as it is.
- Longer: it is cut at pauses into pieces: at most 12 s for Quraq-Stream-0.6B, at most 25 s for Quraq-1.7B. Each piece is decoded on its own and the texts are joined. The confidence of the Stream model is the mean over the pieces, weighted by their length in tokens, so the gateway can rate it. Long gaps with silence, noise or tones are normally dropped, and pieces without speech are not decoded. Music between two phrases is not always recognised as such and can add words, see [BENCHMARKS](BENCHMARKS.md#long-recordings-and-recordings-without-speech).
- The detector runs on a copy whose level is raised (the 95th-percentile frame level to −26 dBFS, at most +30 dB), so quiet speech is found; the models get the original audio.

Version 1.0.0 decoded long recordings in one pass with Quraq-1.7B and, above 45 s, with 320 ms chunks with Quraq-Stream-0.6B. See the [changelog](../CHANGELOG.md).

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
