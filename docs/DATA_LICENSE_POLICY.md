# Data and model licences

Every data mix and training run in Quraq passes a licence gate (`quraq.data.license_gate`). The gate fails closed: a dataset or model it does not know is rejected.

This page describes how the tool behaves. It is not legal advice.

## Modes

| Mode | Use | What is allowed |
|---|---|---|
| `commercial_clean`, `commercial_closed` | Models that may be used commercially | Sources marked green. Sources marked yellow only with an explicit approval in the config. Never ShareAlike or non-commercial |
| `open_sa` | Models released under a ShareAlike licence | Green, plus ShareAlike with `allow_share_alike: true` |
| `rd_only` | Internal research | Also non-commercial sources, each with its own opt-in flag. Do not release weights trained in this mode under a commercial licence |

Check a mix before training:

```bash
uv run quraq data validate-mix configs/data_mix_tier2_clean.yaml
```

## Green: accepted by the gate in commercial modes

The gate goes by dataset name. It accepts `farabi-lab/kazakh-stt` and holds back `openslr/SLR140`, although they are the same corpus.

| Dataset | Licence | Notes |
|---|---|---|
| `issai/Kazakh_Speech_Corpus_2` (KSC2) | MIT on Hugging Face; CC BY 4.0 on the ISSAI page | Already contains KSC and KazakhTTS2; do not add them again. See [Open licence questions](#open-licence-questions-about-the-10-training-data) |
| `govnejri/kazakh_speech_mfa_punctuation` | MIT on Hugging Face | A copy of KSC2 with punctuation and word times; ISSAI states CC BY 4.0 for KSC2 (see above) |
| `farabi-lab/kazakh-stt` | AFL-3.0 on Hugging Face; CC BY-SA 3.0 on OpenSLR | Mobile phone recordings; access request on Hugging Face. See [Open licence questions](#open-licence-questions-about-the-10-training-data) |
| `issai/KazakhTTS2` | CC-BY-4.0 | Studio speech for TTS |
| `espnet/yodas-granary` | CC-BY-3.0 audio, CC-BY-4.0 manifests | With raw `espnet/yodas2`, deduplication by source audio is required. The label is the uploader's statement; see [Open licence questions](#open-licence-questions-about-the-10-training-data) |
| `espnet/yodas2`, `nvidia/Granary` | CC-BY-3.0, CC-BY-4.0 | See above |
| `Vikhrmodels/ToneBooks` | Apache-2.0 | The source dataset states no licence; see [Open licence questions](#open-licence-questions-about-the-10-training-data) |
| `bond005/sova_rudevices` | CC-BY-4.0 | |
| `SLR96/RuLS` | CC0-1.0 / public domain | |
| `openslr/librispeech_asr`, `LibriHeavy` | CC-BY-4.0 | |
| `edinburghcstr/ami` | CC-BY-4.0 | |
| `facebook/voxpopuli`, Mozilla Common Voice | CC0-1.0 | |
| `MLCommons/peoples_speech` | mixed CC-BY and CC-BY-SA | Only with `shard_filter: cc_by_only` |

Evaluation only, blocked for training: `google/fleurs`, `Tim2190/kazakh-codeswitch-asr`, `Joarnixon/open-stt-calls`.

## Open licence questions about the 1.0 training data

The gate checks the licence label of the copy a dataset is downloaded from. For four sources of Quraq 1.0 we found that this label does not settle the question, or that the original says something else. We list the facts and what we do not know. We draw no legal conclusion. This page is the one place for these facts; the README, TRAINING.md and the model cards link here.

| Source (hours in the training data) | Label on the copy | What the original says |
|---|---|---|
| [`farabi-lab/kazakh-stt`](https://huggingface.co/datasets/farabi-lab/kazakh-stt) (98.8 h) | AFL-3.0 on Hugging Face | The same corpus, the Kazakh Speech Dataset of Al-Farabi Kazakh National University, is published on OpenSLR as [SLR140](https://www.openslr.org/140/) under CC BY-SA 3.0 |
| [`Vikhrmodels/ToneBooks`](https://huggingface.co/datasets/Vikhrmodels/ToneBooks) (79.5 h) | Apache-2.0 | The card thanks [`its5Q/bigger-ru-book`](https://huggingface.co/datasets/its5Q/bigger-ru-book) for collecting the data. That page has no licence and no description. The recordings are audiobook fragments read by ten named narrators |
| [`issai/Kazakh_Speech_Corpus_2`](https://huggingface.co/datasets/issai/Kazakh_Speech_Corpus_2) (KSC2; 525.0 h, taken from its copy with punctuation) | MIT on Hugging Face | The [ISSAI page](https://issai.nu.edu.kz/kz-speech-corpus/) says the corpus is available under CC BY 4.0 and asks commercial users to add a notice (see [NOTICE](../NOTICE)) |
| [`espnet/yodas-granary`](https://huggingface.co/datasets/espnet/yodas-granary) (497.5 h) | CC-BY-3.0 | The label is the one the YouTube uploader chose. The [YODAS2 card](https://huggingface.co/datasets/espnet/yodas2) says its video ids are not YouTube ids, so uploaders cannot be credited one by one |

What we do not know:

- **KSD:** who holds the rights, whether AFL-3.0 on Hugging Face is a deliberate second licence, and whether the ShareAlike condition of CC BY-SA 3.0 reaches model weights.
- **ToneBooks:** whether the rights holders of the audiobooks allow this use.
- **KSC2:** which of the two labels the authors intend for the copy we used. Both licences allow commercial use; CC BY 4.0 asks for attribution, which we give in [NOTICE](../NOTICE).
- **YODAS-Granary:** whether each uploader owned what they labelled CC BY.

KSD and ToneBooks together are 178.3 h, 12% of the 1,480.6 h of training data. Some of the joined and spliced clips (see [TRAINING.md](TRAINING.md)) are made from them as well. If you need certainty before using Quraq, ask the rights holders of these datasets.

## Yellow: needs a decision

| Dataset | Reason |
|---|---|
| `openslr/SLR140`, `issai/KazMix-3` | ShareAlike |
| `SberDevices/Golos` | Custom licence |
| `TilQazyna/Til-Audio` | Access by request |
| `InflexionLab/ISSAI-KSC2-Structured` | Conflicting licence tags |

## Red: blocked for commercial training

| Source | Reason |
|---|---|
| `InflexionLab/Aralas` | CC-BY-NC-4.0; transcripts come from a third-party speech recognition service |
| `baisalovar/Tynda-Synth-kk-ru`, `gtroiani/MultCorSKL`, `OpenSTT`, `amphion/Emilia-Dataset` | Non-commercial |
| `speechcolab/gigaspeech` | Non-commercial access terms |
| `NCSpeech/YO-CPT-kk` | Unclear audio rights, non-commercial components |
| `SWivid/F5-TTS`, `facebook/mms-tts-kaz` (weights) | Non-commercial |

## Base models

The gate also checks base models and TTS models. Non-commercial and ShareAlike weights are blocked in commercial modes. Weights under custom terms, such as `Nemotron-3.5-Transcribe` (OpenMDW-1.1), need an explicit approval. An optional vendor screening flag, `require_non_sanctioned`, is on by default.

## Rules for a data mix

- Sampling weights add up to 1.0.
- Synthetic speech is at most 20% of the mix.
- Granary and raw YODAS2 together require `require_original_audio_id_dedup: true`.
- GPL-3.0 tools, for example `apertium-kaz`, may be run as separate programs but are never linked or bundled.
