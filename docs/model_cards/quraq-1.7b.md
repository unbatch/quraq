---
language:
- kk
- ru
- en
license: apache-2.0
base_model: Qwen/Qwen3-ASR-1.7B
pipeline_tag: automatic-speech-recognition
tags:
- quraq
- speech-to-text
- code-switching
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

# Quraq-1.7B v1.0

Speech-to-text for **Kazakh, Russian and English**, including speech that switches between them inside a sentence or a word (`Kubernetes-те`, `TikTok-та`). Output has punctuation, capital letters and numbers as digits.

- Made by [Unbatch](https://unbatch.dev), fine-tuned from [`Qwen/Qwen3-ASR-1.7B`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
- 2.0B parameters, BF16, 4.1 GB; about 5 GB of GPU memory in use
- Licence: Apache-2.0
- Code, gateway and evaluation: [github.com/unbatch/quraq](https://github.com/unbatch/quraq)
- Need live captions or a small model? See [`unbatch/quraq-stream-0.6b`](https://huggingface.co/unbatch/quraq-stream-0.6b)

## Results

Word error rate, lower is better. All models chose the language themselves. The scorer ignores punctuation and case.

| Test set | What it is | Quraq-1.7B | Whisper large-v3-turbo | Qwen3-ASR-1.7B (base) |
|---|---|---:|---:|---:|
| `fleurs_kk` | Kazakh, read | **11.4%** | 22.4% | 99.9% |
| `tel8k_fleurs_kk` | Kazakh, 8 kHz phone | **17.3%** | 39.6% | — |
| `farabi_kk` | Kazakh, mobile | **12.4%** | 20.8% | — |
| `fleurs_ru` | Russian, read | 7.1% | **5.4%** | 6.2% |
| `tel8k_fleurs_ru` | Russian, 8 kHz phone | 11.1% | **8.4%** | — |
| `sova_ru` | Russian, noisy devices | **18.1%** | 19.4% | — |
| `open_calls_ru` | Russian, real calls | **30.7%** | 31.2% | — |
| `fleurs_en` | English, read | 4.9% | 5.3% | **4.3%** |
| `tim2190_cs` | Kazakh + Russian mixed | **26.1%** | 80.6% | 100.6% |
| `tel8k_tim2190_cs` | Mixed, 8 kHz phone | **32.1%** | 83.5% | — |
| `aralas_test_disjoint` | Podcasts, mixed | **59.1%** | 128.2% | 97.4% |

`tel8k` means the same recordings passed through a simulated 8 kHz phone line.

WER can exceed 100% when a model adds extra words. Against Whisper, Quraq-1.7B is better on Kazakh, mixed speech and read English, level on `sova_ru` and `open_calls_ru` (the gap is within the margin of error), and worse on `fleurs_ru` and `tel8k_fleurs_ru`.

Confidence intervals, character error rates, error types and the test protocol are in [BENCHMARKS.md](https://github.com/unbatch/quraq/blob/main/docs/BENCHMARKS.md).

## Usage

```bash
pip install qwen-asr
```

```python
import torch
from qwen_asr import Qwen3ASRModel

model = Qwen3ASRModel.from_pretrained(
    "unbatch/quraq-1.7b",
    dtype=torch.bfloat16,
    device_map="cuda:0",
)
result = model.transcribe(audio="sample.wav", language=None)[0]
print(result.language, result.text)
```

Keep `language=None`: the model detects the language and handles mixed speech. The `qwen-asr` package does not accept `"Kazakh"` as a forced language; [`quraq`](https://github.com/unbatch/quraq) adds that.

For an OpenAI-compatible server:

```bash
python -m quraq.serve_bridge --backend qwen3_asr --model-id unbatch/quraq-1.7b --port 8002
```

## Limitations

- Clean Russian and English are slightly worse than in the base model: that is the price of adding Kazakh.
- Spontaneous, overlapping or very noisy speech is still hard. On podcast recordings (`aralas_test_disjoint`) the WER is 59%.
- The mixed-speech set `tim2190_cs` has only 31 clips, so its numbers are rough.
- Like other generative models, it can repeat or invent text on noise. Cut silence with voice activity detection first.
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
