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

## Green: allowed for commercial training

| Dataset | Licence | Notes |
|---|---|---|
| `issai/Kazakh_Speech_Corpus_2` (KSC2) | MIT | Already contains KSC and KazakhTTS2; do not add them again |
| `govnejri/kazakh_speech_mfa_punctuation` | MIT | KSC2 with punctuation and word times |
| `farabi-lab/kazakh-stt` | AFL-3.0 | Mobile phone recordings; access request on Hugging Face |
| `issai/KazakhTTS2` | CC-BY-4.0 | Studio speech for TTS |
| `espnet/yodas-granary` | CC-BY-3.0 audio, CC-BY-4.0 manifests | With raw `espnet/yodas2`, deduplication by source audio is required |
| `espnet/yodas2`, `nvidia/Granary` | CC-BY-3.0, CC-BY-4.0 | See above |
| `Vikhrmodels/ToneBooks` | Apache-2.0 | |
| `bond005/sova_rudevices` | CC-BY-4.0 | |
| `SLR96/RuLS` | CC0-1.0 / public domain | |
| `openslr/librispeech_asr`, `LibriHeavy` | CC-BY-4.0 | |
| `edinburghcstr/ami` | CC-BY-4.0 | |
| `facebook/voxpopuli`, Mozilla Common Voice | CC0-1.0 | |
| `MLCommons/peoples_speech` | mixed CC-BY and CC-BY-SA | Only with `shard_filter: cc_by_only` |

Evaluation only, blocked for training: `google/fleurs`, `Tim2190/kazakh-codeswitch-asr`, `Joarnixon/open-stt-calls`.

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
