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

`tel8k` means the same recordings passed through a simulated 8 kHz phone line. The simulation uses the same augmentation code as the training clips, so it does not show an unseen channel.

WER can exceed 100% when a model adds extra words. Against Whisper, Quraq-1.7B is better on Kazakh, mixed speech and read English, level on `sova_ru` and `open_calls_ru` (the gap is within the margin of error), and worse on `fleurs_ru` and `tel8k_fleurs_ru`.

Confidence intervals, character error rates, error types and the test protocol are in [BENCHMARKS.md](https://github.com/unbatch/quraq/blob/main/docs/BENCHMARKS.md).

## Usage

The model was trained on clips of at most 28 s. For longer recordings, and to skip silence, cut the audio at pauses with `cut_long_audio` from the [`quraq`](https://github.com/unbatch/quraq) package, as below. A recording of up to 35 s with speech comes back as one unchanged piece, and a recording without speech gives an empty list.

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
    "unbatch/quraq-1.7b",
    dtype=torch.bfloat16,
    device_map="cuda:0",
)
audio, rate = sf.read("sample.wav", dtype="float32")
pieces = cut_long_audio(audio, rate)
results = model.transcribe(audio=[(p, rate) for p in pieces], language=None) if pieces else []
print(" ".join(r.text for r in results))
```

Keep `language=None`: the model detects the language and handles mixed speech. Each result also has a `language` field. The `qwen-asr` package does not accept `"Kazakh"` as a forced language; [`quraq`](https://github.com/unbatch/quraq) adds that.

For an OpenAI-compatible server, which does the cutting itself:

```bash
python -m quraq.serve_bridge --backend qwen3_asr --model-id unbatch/quraq-1.7b --port 8002
```

## Known defects of version 1.0.0

Version 1.0.1 has the same weights. Details: [CHANGELOG.md](https://github.com/unbatch/quraq/blob/main/CHANGELOG.md).

- **Wrong text on long recordings, without an error.** Errors grew with length (+44 pp against clip by clip at 120 s). 300 s recordings had 79.2% WER with the 1.0.0 example and 7.6% through the 1.0.1 server. Affected: everyone who passed recordings longer than about 45 s, in the example, the server or gateway uploads.
- **Text for audio without speech.** The model wrote text for 300 of 300 clips of noise, tones and silence, mostly `Продолжение следует...`; the base model did so for 7. The 1.0.1 server still writes text for 8 of 400.

## Limitations

- Clean Russian and English are slightly worse than in the base model: that is the price of adding Kazakh.
- Spontaneous, overlapping or very noisy speech is still hard. On podcast recordings (`aralas_test_disjoint`) the WER is 59%.
- The mixed-speech set `tim2190_cs` has only 31 clips, so its numbers are rough.
- Without the speech check described above the model invents text on audio without speech. Use `cut_long_audio` or the server.
- A very short, faint phrase of about 1 s can come back empty: the speech check needs 0.2 s of detected speech.
- Do not use it without human review for medical, legal or similar decisions.

## Training data

1,480.6 h.

| Source | Language | Hours | Licence |
|---|---|---:|---|
| `govnejri/kazakh_speech_mfa_punctuation` (KSC2) | kk | 525.0 | MIT on Hugging Face; CC BY 4.0 on the [ISSAI page](https://issai.nu.edu.kz/kz-speech-corpus/) |
| `espnet/yodas-granary` | ru, en | 497.5 | CC-BY-3.0 (the uploaders' label) |
| `farabi-lab/kazakh-stt` | kk | 98.8 | AFL-3.0 on Hugging Face; CC BY-SA 3.0 on [OpenSLR](https://www.openslr.org/140/) |
| `Vikhrmodels/ToneBooks` | ru | 79.5 | Apache-2.0; the source dataset states no licence |
| `bond005/sova_rudevices` | ru | 59.8 | CC-BY-4.0 |
| Clips joined or spliced from the sources above | mixed | 207.3 | as sources |
| Synthetic phrases made with Qwen3-TTS | mixed | 12.6 | Apache-2.0 and MIT |

The licence labels of four sources do not settle the question: the original source names another licence, names none, or leaves it open. The facts are in [DATA_LICENSE_POLICY.md](https://github.com/unbatch/quraq/blob/main/docs/DATA_LICENSE_POLICY.md#open-licence-questions-about-the-10-training-data). We draw no legal conclusion; if you need certainty, ask the rights holders. KSD and ToneBooks together are 178.3 h, 12% of the training data.

ISSAI asks commercial users of KSC2 to add this notice: *Our product uses ISSAI Kazakh Speech Corpus 2 (https://doi.org/10.48342/m90y-aj02), which is available under a Creative Commons Attribution 4.0 International License.*

`InflexionLab/Aralas` was used only for testing. `Joarnixon/open-stt-calls` was not a training source either, but 8 of its 500 test clips are the same recordings as clips in the SOVA training part. Stages and the command of the final run: [TRAINING.md](https://github.com/unbatch/quraq/blob/main/docs/TRAINING.md).

## Citation

```bibtex
@software{unbatch_quraq_2026,
  title  = {Quraq: Kazakh, Russian and English speech-to-text},
  author = {Unbatch},
  year   = {2026},
  url    = {https://github.com/unbatch/quraq}
}
```
