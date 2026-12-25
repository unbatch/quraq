---
language:
- kk
- ru
- en
license: cc-by-4.0
base_model: nvidia/parakeet-tdt-0.6b-v3
pipeline_tag: automatic-speech-recognition
tags:
- quraq
- speech-to-text
- code-switching
- streaming
- ctc
- onnx
- kazakh
- russian
- english
datasets:
- govnejri/kazakh_speech_mfa_punctuation
- espnet/yodas-granary
- farabi-lab/kazakh-stt
- Vikhrmodels/ToneBooks
- bond005/sova_rudevices
metrics:
- wer
- cer
---

# Quraq-Stream-0.6B v1.0

A small, fast speech-to-text model for **Kazakh, Russian and English**, made for live audio and phone calls. It writes punctuation and capital letters and handles speech that mixes the three languages.

- Made by [Unbatch](https://unbatch.dev). The encoder comes from [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), was fine-tuned, and has a new CTC head and vocabulary
- 0.6B parameters, 2.4 GB; 2 to 2.5 GB of GPU memory in use
- About 21 ms of compute per 320 ms audio chunk on one NVIDIA H200, in chunked decoding
- Licence: CC-BY-4.0
- Code, gateway and evaluation: [github.com/unbatch/quraq](https://github.com/unbatch/quraq)
- Need the best accuracy? See [`unbatch/quraq-1.7b`](https://huggingface.co/unbatch/quraq-1.7b)

## Results

Word error rate, lower is better. All models chose the language themselves. The scorer ignores punctuation and case.

| Test set | What it is | Quraq-Stream-0.6B | Quraq-1.7B | Whisper large-v3-turbo |
|---|---|---:|---:|---:|
| `fleurs_kk` | Kazakh, read | 17.2% | **11.4%** | 22.4% |
| `tel8k_fleurs_kk` | Kazakh, 8 kHz phone | 26.3% | **17.3%** | 39.6% |
| `farabi_kk` | Kazakh, mobile | 21.1% | **12.4%** | 20.8% |
| `fleurs_ru` | Russian, read | 12.3% | 7.1% | **5.4%** |
| `tel8k_fleurs_ru` | Russian, 8 kHz phone | 16.6% | 11.1% | **8.4%** |
| `sova_ru` | Russian, noisy devices | 21.3% | **18.1%** | 19.4% |
| `open_calls_ru` | Russian, real calls | 36.0% | **30.7%** | 31.2% |
| `fleurs_en` | English, read | 12.7% | **4.9%** | 5.3% |
| `tim2190_cs` | Kazakh + Russian mixed | 38.9% | **26.1%** | 80.6% |
| `tel8k_tim2190_cs` | Mixed, 8 kHz phone | 45.5% | **32.1%** | 83.5% |
| `aralas_test_disjoint` | Podcasts, mixed | 64.3% | **59.1%** | 128.2% |

`tel8k` means the same recordings passed through a simulated 8 kHz phone line.

WER can exceed 100% when a model adds extra words. Against Whisper, this model is better on read Kazakh and mixed speech, level on `farabi_kk`, and worse on Russian and English.

Confidence intervals, character error rates, error types and the test protocol are in [BENCHMARKS.md](https://github.com/unbatch/quraq/blob/main/docs/BENCHMARKS.md).

## Usage

The model needs the `quraq` package; it does not load through `transformers` pipelines.

```bash
pip install "quraq[stream] @ git+https://github.com/unbatch/quraq"
```

```python
import soundfile as sf
import torch
from quraq.training.stream_trainer import QuraqStreamModelRuntime

model = QuraqStreamModelRuntime.from_pretrained(
    "unbatch/quraq-stream-0.6b", device="cuda", dtype=torch.float32
)
audio, rate = sf.read("sample.wav", dtype="float32")
print(model.transcribe_batch([audio], sample_rate=rate)[0])
```

For an OpenAI-compatible server:

```bash
python -m quraq.serve_bridge --backend stream --model-id unbatch/quraq-stream-0.6b --port 8001
```

### ONNX

The `onnx/` folder holds an FP32 export (opset 17). Its output matches PyTorch to within 1.3e-5. Inputs are 128-bin log-mel features and an attention mask; outputs are CTC logits and their lengths. Decode them with `onnx/spm.model`; the blank token is 1024.

## Limitations

- Its WER is higher than that of Quraq-1.7B on every test set, and higher than that of Whisper large-v3-turbo on Russian and English.
- On fast speech it can drop letters or short words: the model writes at most 12.5 word pieces per second.
- Mixed speech and noisy podcasts are hard: see `tim2190_cs` and `aralas_test_disjoint`. The first has only 31 clips, so its numbers are rough.
- Do not use it without human review for medical, legal or similar decisions.

## Training data

1,480.6 h, all under licences that allow commercial use:

| Source | Language | Hours | Licence |
|---|---|---:|---|
| `govnejri/kazakh_speech_mfa_punctuation` (KSC2) | kk | 525.0 | MIT |
| `espnet/yodas-granary` | ru, en | 497.5 | CC-BY-3.0 |
| `farabi-lab/kazakh-stt` | kk | 98.8 | AFL-3.0 |
| `Vikhrmodels/ToneBooks` | ru | 79.5 | Apache-2.0 |
| `bond005/sova_rudevices` | ru | 59.8 | CC-BY-4.0 |
| Clips joined or spliced from the sources above | mixed | 207.3 | as sources |
| Synthetic phrases made with Qwen3-TTS | mixed | 12.6 | Apache-2.0 and MIT |

`InflexionLab/Aralas` and `Joarnixon/open-stt-calls` were used only for testing. Stages and the command of the final run: [TRAINING.md](https://github.com/unbatch/quraq/blob/main/docs/TRAINING.md).

## Citation

```bibtex
@software{unbatch_quraq_2026,
  title  = {Quraq: Kazakh, Russian and English speech-to-text},
  author = {Unbatch},
  year   = {2026},
  url    = {https://github.com/unbatch/quraq}
}
```
