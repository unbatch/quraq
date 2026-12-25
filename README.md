<h1 align="center">Quraq</h1>

<p align="center">
  <strong>Open speech-to-text for Kazakh, Russian and English, including speech that mixes them</strong>
</p>

<p align="center">
  <a href="https://github.com/unbatch/quraq/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/unbatch/quraq/ci.yml?branch=main&label=ci&style=flat-square&labelColor=101418" alt="CI"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/release-v1.0.1-ff5a1f?style=flat-square&labelColor=101418" alt="Release v1.0.1"></a>
  <a href="https://huggingface.co/unbatch"><img src="https://img.shields.io/badge/models-Hugging%20Face-ff5a1f?style=flat-square&labelColor=101418" alt="Models on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-Apache--2.0-ff5a1f?style=flat-square&labelColor=101418" alt="Code licence: Apache-2.0"></a>
</p>

*Құрақ* is Kazakh patchwork: pieces of different cloth sewn into one. Quraq does this with languages. It transcribes sentences such as:

- `Kubernetes-те pod құлап қалды, rollback жасау керек.`
- `Бүгін менеджермен митингте проблеманы шешеміз.`

This repository has the serving gateway, evaluation tools and training code. The weights are on Hugging Face.

> **Using 1.0.0?** Version 1.0.1 fixes wrong text on long recordings and invented text on recordings without speech. The weights did not change. Read the [changelog](CHANGELOG.md).

## Models

| Model | Use it for | Size | Licence |
|---|---|---|---|
| [`unbatch/quraq-1.7b`](https://huggingface.co/unbatch/quraq-1.7b) | Best accuracy, numbers as digits, hints for rare names | 2.0B parameters, 4.1 GB | Apache-2.0 |
| [`unbatch/quraq-stream-0.6b`](https://huggingface.co/unbatch/quraq-stream-0.6b) | Live captions, calls, large archives (long recordings are cut at pauses, see below), ONNX | 0.6B parameters, 2.4 GB | CC-BY-4.0 |

## Results

Word error rate (WER), lower is better. Every model chose the language itself.

| Test set | What it is | Quraq-1.7B | Quraq-Stream-0.6B | Whisper large-v3-turbo | Qwen3-ASR-1.7B (base) |
|---|---|---:|---:|---:|---:|
| `fleurs_kk` | Kazakh, read | **11.4%** | 17.2% | 22.4% | 99.9% |
| `tel8k_fleurs_kk` | Kazakh, 8 kHz phone | **17.3%** | 26.3% | 39.6% | — |
| `farabi_kk` | Kazakh, mobile | **12.4%** | 21.1% | 20.8% | — |
| `fleurs_ru` | Russian, read | 7.1% | 12.3% | **5.4%** | 6.2% |
| `tel8k_fleurs_ru` | Russian, 8 kHz phone | 11.1% | 16.6% | **8.4%** | — |
| `sova_ru` | Russian, noisy devices | **18.1%** | 21.3% | 19.4% | — |
| `open_calls_ru` | Russian, real calls | **30.7%** | 36.0% | 31.2% | — |
| `fleurs_en` | English, read | 4.9% | 12.7% | 5.3% | **4.3%** |
| `tim2190_cs` | Kazakh + Russian mixed | **26.1%** | 38.9% | 80.6% | 100.6% |
| `tel8k_tim2190_cs` | Mixed, 8 kHz phone | **32.1%** | 45.5% | 83.5% | — |
| `aralas_test_disjoint` | Podcasts, mixed | **59.1%** | 64.3% | 128.2% | 97.4% |

`tel8k` means the same recordings passed through a simulated 8 kHz phone line. The simulation uses the same augmentation code as the training clips, so it does not show an unseen channel.

WER can exceed 100% when a model adds extra words. Bold marks the lowest value.

- **Kazakh, mixed speech and read English:** Quraq-1.7B makes fewer errors than Whisper.
- **Noisy Russian and real Russian calls:** Quraq-1.7B and Whisper are level; the gap is within the margin of error.
- **Read Russian, clean or over the phone:** Whisper is better.

Confidence intervals, error types, latency and the test protocol: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). All test clips are at most 43 s long and contain speech.

## Quickstart

Both models were trained on clips of at most 28 s. For longer recordings, and to skip silence, use `cut_long_audio` as below. It finds speech with [Silero VAD](https://github.com/snakers4/silero-vad) (MIT licence), returns mono pieces at the original sample rate, and returns an empty list when there is no speech. Without it, long recordings lose text and silence can produce invented text. Limits and costs: [docs/BENCHMARKS.md](docs/BENCHMARKS.md#long-recordings-and-recordings-without-speech).

### Quraq-1.7B

```bash
pip install "quraq[serve] @ git+https://github.com/unbatch/quraq@v1.0.1" qwen-asr
```

```python
import soundfile as sf
import torch
from qwen_asr import Qwen3ASRModel
from quraq.speech_segmentation import cut_long_audio

torch.backends.cuda.enable_cudnn_sdp(False)  # avoids very slow first calls on audio of new lengths
model = Qwen3ASRModel.from_pretrained(
    "unbatch/quraq-1.7b", dtype=torch.bfloat16, device_map="cuda:0"
)
audio, rate = sf.read("sample.wav", dtype="float32")
pieces = cut_long_audio(audio, rate)
results = model.transcribe(audio=[(p, rate) for p in pieces], language=None) if pieces else []
print(" ".join(r.text for r in results))
```

### Quraq-Stream-0.6B

```bash
pip install "quraq[stream] @ git+https://github.com/unbatch/quraq@v1.0.1"
```

```python
import soundfile as sf
import torch
from quraq.speech_segmentation import cut_long_audio
from quraq.training.stream_trainer import QuraqStreamModelRuntime

model = QuraqStreamModelRuntime.from_pretrained(
    "unbatch/quraq-stream-0.6b", device="cuda", dtype=torch.float32
)
audio, rate = sf.read("sample.wav", dtype="float32")
pieces = cut_long_audio(audio, rate, model="stream")
print(" ".join(model.transcribe_batch(pieces, sample_rate=rate)) if pieces else "")
```

Stereo files and sample rates other than 16 kHz are fine. The two models need different versions of `transformers`. Install them in separate virtual environments.

### Server with both models

Start each model in its own environment, with `quraq[stream]` in the Stream environment and `quraq[serve]` in the 1.7B environment, then the gateway:

```bash
python -m quraq.serve_bridge --backend stream    --model-id unbatch/quraq-stream-0.6b --port 8001
python -m quraq.serve_bridge --backend qwen3_asr --model-id unbatch/quraq-1.7b        --port 8002

cargo build --release -p quraq-serve
./target/release/quraq-serve --bind 127.0.0.1:8080 \
  --stream-url http://127.0.0.1:8001 --flagship-url http://127.0.0.1:8002
```

The model servers do what `cut_long_audio` does for every upload: a recording without speech gets an empty transcript, and a recording longer than 28 s (Stream) or 35 s (1.7B) is cut at pauses. The server accepts recordings of up to 10 minutes, and the gateway takes uploads of up to 25 MiB by default; cut longer files yourself with `cut_long_audio`.

The gateway speaks the OpenAI transcription API:

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@call.wav -F cascade_mode=auto -F clean_speech=true
```

In `auto` mode the fast model writes a draft, and the 1.7B model is called when the draft looks unreliable. For live audio there is a WebSocket at `/v1/stream`: drafts appear while you speak, and the 1.7B model rewrites each finished phrase. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

Two limits of the WebSocket:

- Send audio in real time. A client that pushes a file faster than it plays overloads the queue, and the gateway drops phrases.
- The gateway closes phrases by loudness, not by speech. Speech quieter than about −36 dBFS (RMS 0.015) is dropped without a message. Loud noise passes this check, but the model server then usually finds no speech in it. For quiet sources lower the threshold with `--vad-energy-threshold`.

## Command line

The base package needs only Python 3.11+ and `PyYAML`:

```bash
uv sync --extra dev
uv run quraq itn "Рост составил пятнадцать процентов."
uv run quraq clean-speech "Э-э, бүгін біз біз деплой жасаймыз."
uv run quraq eval --help       # score your own transcripts
uv run quraq benchmark --help  # run a model on a test set
```

## Documentation

- [Benchmarks](docs/BENCHMARKS.md): results, error analysis and how to repeat them
- [Training](docs/TRAINING.md): data, stages and commands
- [Architecture](docs/ARCHITECTURE.md): models, gateway and Rust tools
- [Spelling rules](docs/ORTHOGRAPHY.md): how mixed-language text is written
- [Data licences](docs/DATA_LICENSE_POLICY.md): what the licence gate allows, and open licence questions about the training data
- [Changelog](CHANGELOG.md), [Contributing](CONTRIBUTING.md), [Security](SECURITY.md)

## Licence

The code is under [Apache-2.0](LICENSE). Quraq-1.7B is under Apache-2.0 and Quraq-Stream-0.6B under CC-BY-4.0, like the models they are based on. Third-party models and datasets are credited in [NOTICE](NOTICE).

For four training datasets the original source names another licence, names none, or leaves a question open: `farabi-lab/kazakh-stt`, `Vikhrmodels/ToneBooks`, KSC2 and `espnet/yodas-granary`. The facts are in [docs/DATA_LICENSE_POLICY.md](docs/DATA_LICENSE_POLICY.md). We draw no legal conclusion. If you need certainty, ask the rights holders of these datasets.

Quraq is speech recognition software, not a cryptographic protection tool (не СКЗИ).
