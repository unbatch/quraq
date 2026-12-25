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
- Decoding is one pass per clip. Clips longer than 28 s are cut at pauses first; see Usage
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

`tel8k` means the same recordings passed through a simulated 8 kHz phone line. The simulation uses the same augmentation code as the training clips, so it does not show an unseen channel.

WER can exceed 100% when a model adds extra words. Against Whisper, this model is better on read Kazakh and mixed speech, level on `farabi_kk`, and worse on Russian and English.

Confidence intervals, character error rates, error types and the test protocol are in [BENCHMARKS.md](https://github.com/unbatch/quraq/blob/main/docs/BENCHMARKS.md).

## Usage

The model needs the `quraq` package; it does not load through `transformers` pipelines. It was trained on clips of at most 28 s. For longer recordings, and to skip silence, cut the audio at pauses with `cut_long_audio`, as below. A recording of up to 28 s with speech comes back as one unchanged piece, and a recording without speech gives an empty list.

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

Stereo files and sample rates other than 16 kHz are fine.

For an OpenAI-compatible server, which does the cutting itself:

```bash
python -m quraq.serve_bridge --backend stream --model-id unbatch/quraq-stream-0.6b --port 8001
```

### ONNX

The `onnx/` folder holds an FP32 export (opset 17). Its output matches PyTorch to within 1.3e-5. Inputs are 128-bin log-mel features and an attention mask; outputs are CTC logits and their lengths. Decode them with `onnx/spm.model`; the blank token is 1024. The export decodes a whole clip in one pass, so feed it the pieces from `cut_long_audio`, not a long recording.

## Known defects of version 1.0.0

Version 1.0.1 has the same weights. Details: [CHANGELOG.md](https://github.com/unbatch/quraq/blob/main/CHANGELOG.md).

- **About 89% WER on recordings longer than 45 s** through the server: 89.0% at 60 s and 88.4% at 120 s, against 14.7% and 15.3% decoded one by one. Affected: recordings sent to the Stream model alone. Decoding a long recording in one pass also lost words from about 30 s on. In 1.0.1, pieces of at most 12 s are 1.4 pp above clip-by-clip decoding.
- **Stereo and non-16 kHz files** in the usage example: stereo at 16 kHz gave 41.8% WER instead of 13.9%, and other rates raised an error. `transcribe_batch` now handles both.
- **Words for audio without speech:** 235 of 300 clips of noise, tones and silence. The 1.0.1 server still writes words for 5 of 400.

## Limitations

- Its WER is higher than that of Quraq-1.7B on every test set, and higher than that of Whisper large-v3-turbo on Russian and English.
- On fast speech it can drop letters or short words: the model writes at most 12.5 word pieces per second.
- Mixed speech and noisy podcasts are hard: see `tim2190_cs` and `aralas_test_disjoint`. The first has only 31 clips, so its numbers are rough.
- Without the speech check described above it writes words for audio without speech. Use `cut_long_audio` or the server.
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
