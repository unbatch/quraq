# How Quraq 1.0 was trained

This page describes the data, the training stages and the commands of the final runs behind [`unbatch/quraq-1.7b`](https://huggingface.co/unbatch/quraq-1.7b) and [`unbatch/quraq-stream-0.6b`](https://huggingface.co/unbatch/quraq-stream-0.6b).

Training needs one GPU server. The final runs of both models used two NVIDIA H200 GPUs with `torchrun --standalone --nproc_per_node=2` and BF16.

## Environments

The trainers need different versions of `transformers`, so use two environments:

```bash
# Quraq-Stream-0.6B
pip install -e ".[train]"

# Quraq-1.7B
pip install -e . qwen-asr scipy
```

## Data

Final training corpus: 1,480.6 h, 965,463 utterances.

| Source | Language | Hours | Licence |
|---|---|---:|---|
| [`govnejri/kazakh_speech_mfa_punctuation`](https://huggingface.co/datasets/govnejri/kazakh_speech_mfa_punctuation) (KSC2 with punctuation) | kk | 525.0 | MIT on Hugging Face; CC BY 4.0 on the [ISSAI page](https://issai.nu.edu.kz/kz-speech-corpus/) |
| [`espnet/yodas-granary`](https://huggingface.co/datasets/espnet/yodas-granary) | ru, en | 497.5 | CC-BY-3.0 (the uploaders' label) |
| [`farabi-lab/kazakh-stt`](https://huggingface.co/datasets/farabi-lab/kazakh-stt) (mobile phones) | kk | 98.8 | AFL-3.0 on Hugging Face; CC BY-SA 3.0 on [OpenSLR](https://www.openslr.org/140/) |
| [`Vikhrmodels/ToneBooks`](https://huggingface.co/datasets/Vikhrmodels/ToneBooks) | ru | 79.5 | Apache-2.0; the source dataset states no licence |
| [`bond005/sova_rudevices`](https://huggingface.co/datasets/bond005/sova_rudevices) (noisy devices) | ru | 59.8 | CC-BY-4.0 |
| Long clips stitched from the sources above | kk, ru, en | 108.7 | as sources |
| Code-switching splices of the sources above, with monolingual controls | mixed | 98.6 | as sources |
| Synthetic mixed-script phrases (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`) | mixed | 12.6 | Apache-2.0 and MIT |

Text preparation:

- Punctuation and casing for `kazakh-stt` and `sova_rudevices` were restored with `issai/Qwen3.5-4B-Kazakh-OptimizedTokenizer`. An utterance was kept only if the words did not change. That script is not part of this repository.
- Spelled-out numbers, dates and percentages were converted to digits with `quraq data apply-itn` (54,583 utterances changed).
- Every manifest passed the licence gate in `commercial_clean` mode. The gate checks the licence label of the copy, so it does not settle the questions below. See [DATA_LICENSE_POLICY.md](DATA_LICENSE_POLICY.md).

### Licence notes

Four sources have licence questions: KSD (98.8 h), ToneBooks (79.5 h), KSC2 (525.0 h) and `yodas-granary` (497.5 h). The facts, with links, are in [DATA_LICENSE_POLICY.md](DATA_LICENSE_POLICY.md#open-licence-questions-about-the-10-training-data). We draw no legal conclusion. The ISSAI notice for KSC2 is in [NOTICE](../NOTICE).

### KSC2 test clips are in the training data

The Hugging Face copy of KSC2 that we trained on (`govnejri/kazakh_speech_mfa_punctuation`) has no information about splits, and it contains clips of the official KSC2 test set. [`meetkai/kazakh-asr-eval`](https://huggingface.co/datasets/meetkai/kazakh-asr-eval) publishes 6,703 clips sampled from that test set. 3,017 of them (45%) match training rows of Quraq 1.0 by text and duration. The sample does not cover the whole test set, so more may be in the training data. We publish no KSC2 test result, and a KSC2 test result for Quraq 1.0 is not valid.

`InflexionLab/Aralas` was never used for training. `Joarnixon/open-stt-calls` was not a training source either, but 8 of its 500 test clips are the same recordings as clips in the SOVA training part; see [BENCHMARKS.md](BENCHMARKS.md#overlap-between-training-and-test-data).

## Quraq-1.7B

The model starts from `Qwen/Qwen3-ASR-1.7B`. The final run continues from a weighted average of three earlier checkpoints.

| Stage | Starts from | Data | Epochs / steps | LLM learning rate |
|---|---|---:|---|---:|
| A | base model | 752 h | 2 / 2,868 | 6.0e-5 |
| B | base model | 1,526 h | 2 / 7,340 | 1.5e-4 |
| B2 | B | 468 h | 1 / 1,339 | 3.0e-5 |
| C | base model | 1,481 h | 2 / 7,260 | 5.5e-5 |
| Average | 0.50 C + 0.30 B2 + 0.20 A | | | |
| **1.0** | average | 1,481 h, numbers as digits | 1 / 3,630 | 2.5e-5 |

The average is a plain weighted mean of the `safetensors` weights. It recovered Russian and English quality that stage B had lost to the higher learning rate. The final stage taught the model to write numbers as digits.

Final run:

```bash
torchrun --standalone --nproc_per_node=2 -m quraq.cli train run-qwen3-asr \
  --train-manifest data/train.jsonl \
  --val-manifest data/val.jsonl \
  --audio-root data --val-audio-root data \
  --data-mix-config configs/data_mix_tier2_clean.yaml \
  --base-model Qwen/Qwen3-ASR-1.7B \
  --resume-from checkpoints/average \
  --output checkpoints/quraq-1.7b \
  --max-epochs 1 --max-batch-duration 280 --max-batch-size 40 --grad-accum 4 \
  --lr 2.5e-5 --audio-tower-lr-scale 0.50 --warmup-steps 150 --min-lr-ratio 0.05 \
  --weight-decay 0.01 --max-grad-norm 1.0 --no-grad-ckpt \
  --attn-impl sdpa --audio-attn-impl eager \
  --switch-lambda 2.0 --intra-word-lambda 3.0 \
  --augment-preset robust_telephony --augment-prob 0.35 --spec-augment-prob 0.25 \
  --eval-every 400 --save-every 1200 --seed 202607
```

Best validation loss: 0.0876 on 600 held-out utterances. No training step was skipped for non-finite gradients.

`--audio-attn-impl eager` matters: SDPA attention in the audio encoder produced NaN gradients in BF16.

## Quraq-Stream-0.6B

The model takes the FastConformer encoder of `nvidia/parakeet-tdt-0.6b-v3` and adds a new CTC head over a 1,024-token SentencePiece vocabulary that contains all nine Kazakh-specific letters.

| Stage | Starts from | Data | Epochs / steps | Learning rate |
|---|---|---:|---|---:|
| 1 | base encoder, new CTC head | 752 h | 2 / 7,228 | |
| 2 | stage 1 | 1,481 h | 2 / 15,084 | 2.0e-4 |
| **1.0** | stage 2 | 1,481 h, numbers as digits | 2 / 15,084 | 1.0e-4 |

Final run:

```bash
torchrun --standalone --nproc_per_node=2 -m quraq.cli train run-stream \
  --train-manifest data/train.jsonl \
  --val-manifest data/val.jsonl \
  --audio-root data --val-audio-root data \
  --data-mix-config configs/data_mix_tier2_clean.yaml \
  --base-model nvidia/parakeet-tdt-0.6b-v3 \
  --resume-from checkpoints/stream-stage2 \
  --output checkpoints/quraq-stream-0.6b \
  --vocab-size 1024 --no-bn-to-ln \
  --max-epochs 2 --batch-size 64 --grad-accum 1 \
  --lr 1.0e-4 --ctc-head-lr-scale 2.0 --warmup-steps 200 --freeze-encoder-steps 0 \
  --augment-preset robust_telephony --augment-prob 0.40 \
  --eval-every 1000 --save-every 2500 --seed 202607
```

Best validation loss: 0.4707.

`--no-bn-to-ln` keeps the BatchNorm layers of the base encoder. Replacing them with LayerNorm did not converge in our tests (validation loss stayed near 5.9).

## Telephony augmentation

The `robust_telephony` preset applies G.711 and narrow-band filtering, room reverb, coloured noise, gain changes and packet loss to a share of the training clips (`--augment-prob`). Validation audio is never augmented. The code is in `src/quraq/data/augment.py`.

## Recipe files

`configs/train_*.yaml` are inputs for the launch planner (`quraq train plan`), which checks a recipe and estimates memory. They are templates, not a record of the runs above.

`Quraq-SALM` (`configs/train_quraq_salm_qwen35.yaml`, `quraq train run-salm`) is an experimental track. The code is included, but no weights are released.
