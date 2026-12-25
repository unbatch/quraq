# Benchmarks

Results of Quraq 1.0 on 11 test sets, measured on the published weights with the code in this repository. Every clip is at most 43 s long and contains speech. Long recordings and recordings without speech are covered [separately](#long-recordings-and-recordings-without-speech).

## Summary

Word error rate (WER) with the 95% confidence interval. Lower is better.

| Test set | Quraq-1.7B | Quraq-Stream-0.6B | Whisper large-v3-turbo | Qwen3-ASR-1.7B (base) |
|---|---:|---:|---:|---:|
| `fleurs_kk` | 11.4% (10.5–12.3) | 17.2% (16.4–18.1) | 22.4% (21.1–23.9) | 99.9% (99.3–100.4) |
| `tel8k_fleurs_kk` | 17.3% (16.2–18.4) | 26.3% (25.2–27.4) | 39.6% (37.0–43.0) | — |
| `farabi_kk` | 12.4% (11.3–13.6) | 21.1% (19.8–22.5) | 20.8% (19.4–22.1) | — |
| `fleurs_ru` | 7.1% (6.5–7.7) | 12.3% (11.6–13.0) | 5.4% (4.9–5.9) | 6.2% (5.7–6.7) |
| `tel8k_fleurs_ru` | 11.1% (10.3–12.0) | 16.6% (15.7–17.5) | 8.4% (7.8–9.1) | — |
| `sova_ru` | 18.1% (16.3–20.3) | 21.3% (19.3–23.3) | 19.4% (17.5–21.5) | — |
| `open_calls_ru` | 30.7% (28.3–32.8) | 36.0% (33.6–38.6) | 31.2% (28.6–33.7) | — |
| `fleurs_en` | 4.9% (4.4–5.4) | 12.7% (11.8–13.6) | 5.3% (4.8–5.9) | 4.3% (3.8–4.7) |
| `tim2190_cs` | 26.1% (21.4–31.2) | 38.9% (33.5–44.5) | 80.6% (60.6–106.3) | 100.6% (99.6–102.5) |
| `tel8k_tim2190_cs` | 32.1% (26.1–38.9) | 45.5% (39.2–51.9) | 83.5% (59.1–121.2) | — |
| `aralas_test_disjoint` | 59.1% (54.7–63.5) | 64.3% (62.2–66.2) | 128.2% (114.2–141.8) | 97.4% (95.0–99.3) |

WER can exceed 100% when a model adds extra words.

Against Whisper large-v3-turbo, by paired bootstrap:

- **Quraq-1.7B** is better on seven sets, level on `sova_ru` and `open_calls_ru`, and worse on `fleurs_ru` and `tel8k_fleurs_ru`.
- **Quraq-Stream-0.6B** is better on five sets (read Kazakh, clean and over the phone, and all mixed speech), level on `farabi_kk`, and worse on the five Russian and English sets.

The two `tim2190_cs` sets have only 31 clips, so their intervals are wide. Running the same weights twice changed the WER of Quraq-1.7B by up to 0.4 pp, most likely because batching affects BF16 rounding.

## Where Quraq loses

- **Read Russian.** Quraq-1.7B makes 1.7 pp more errors than Whisper on `fleurs_ru` and 2.7 pp more on `tel8k_fleurs_ru`.
- **Cost of adding Kazakh.** Against its own base model, Quraq-1.7B loses 0.9 pp on `fleurs_ru` and 0.6 pp on `fleurs_en`.
- **Small model.** Quraq-Stream-0.6B trails Whisper by 1.9 to 8.2 pp on Russian and English. On fast speech it can drop letters, because it writes at most 12.5 word pieces per second.
- **Podcasts.** On `aralas_test_disjoint` Quraq-1.7B has a WER of 59%: 46% of the words are wrong or missed, and 13% are extra. The references are machine-made, so part of this may be their errors.

## Character error rate

| Test set | Quraq-1.7B | Quraq-Stream-0.6B | Whisper large-v3-turbo | Qwen3-ASR-1.7B (base) |
|---|---:|---:|---:|---:|
| `fleurs_kk` | **3.3%** | 3.9% | 7.1% | 90.8% |
| `tel8k_fleurs_kk` | **5.8%** | 6.9% | 11.8% | — |
| `farabi_kk` | **3.2%** | 4.7% | 4.7% | — |
| `fleurs_ru` | 2.1% | 2.9% | **1.4%** | 1.8% |
| `tel8k_fleurs_ru` | 3.8% | 4.3% | **2.5%** | — |
| `sova_ru` | **7.8%** | 8.3% | 11.3% | — |
| `open_calls_ru` | **16.0%** | 17.5% | 17.6% | — |
| `fleurs_en` | 2.0% | 4.2% | 2.2% | **1.7%** |
| `tim2190_cs` | **10.8%** | 13.5% | 41.7% | 93.0% |
| `tel8k_tim2190_cs` | **13.7%** | 16.2% | 47.1% | — |
| `aralas_test_disjoint` | 31.7% | **31.2%** | 85.1% | 80.8% |

## Punctuation and casing

F1 score, higher is better. Only the FLEURS sets are listed, because the other references have no reliable punctuation.

| Test set | Quraq-1.7B | Quraq-Stream-0.6B | Whisper large-v3-turbo | Qwen3-ASR-1.7B (base) |
|---|---:|---:|---:|---:|
| `fleurs_kk` | **77.8%** | 72.2% | 41.6% | 21.6% |
| `tel8k_fleurs_kk` | **75.5%** | 70.9% | 37.2% | — |
| `fleurs_ru` | 90.0% | 87.5% | 92.0% | **92.4%** |
| `tel8k_fleurs_ru` | 88.2% | 86.2% | **90.8%** | — |
| `fleurs_en` | 87.5% | 84.0% | 87.1% | **88.1%** |

## Types of errors

| Test set | Model | Wrong word | Missed word | Extra word | Empty | Repeats | Cut short |
|---|---|---:|---:|---:|---:|---:|---:|
| `fleurs_kk` | 1.7B | 8.0% | 0.5% | 2.9% | 0 | 0 | 1 |
| `fleurs_kk` | Stream | 13.6% | 1.2% | 2.5% | 0 | 0 | 0 |
| `tel8k_fleurs_kk` | 1.7B | 12.7% | 1.1% | 3.5% | 0 | 1 | 0 |
| `tel8k_fleurs_kk` | Stream | 21.5% | 2.3% | 2.6% | 0 | 0 | 0 |
| `farabi_kk` | 1.7B | 9.6% | 0.9% | 1.8% | 0 | 0 | 1 |
| `farabi_kk` | Stream | 17.1% | 1.9% | 2.1% | 0 | 0 | 1 |
| `fleurs_ru` | 1.7B | 5.7% | 0.4% | 1.0% | 0 | 0 | 0 |
| `fleurs_ru` | Stream | 10.5% | 1.2% | 0.6% | 0 | 0 | 0 |
| `tel8k_fleurs_ru` | 1.7B | 8.7% | 0.6% | 1.7% | 0 | 0 | 0 |
| `tel8k_fleurs_ru` | Stream | 13.8% | 2.0% | 0.8% | 0 | 0 | 0 |
| `sova_ru` | 1.7B | 12.0% | 2.6% | 3.5% | 0 | 1 | 1 |
| `sova_ru` | Stream | 14.8% | 4.4% | 2.1% | 0 | 0 | 1 |
| `open_calls_ru` | 1.7B | 20.7% | 7.1% | 2.8% | 0 | 1 | 1 |
| `open_calls_ru` | Stream | 23.6% | 11.2% | 1.1% | 1 | 0 | 2 |
| `fleurs_en` | 1.7B | 3.3% | 0.7% | 0.9% | 0 | 0 | 0 |
| `fleurs_en` | Stream | 10.3% | 1.7% | 0.8% | 0 | 0 | 0 |
| `tim2190_cs` | 1.7B | 19.5% | 2.3% | 4.3% | 0 | 0 | 0 |
| `tim2190_cs` | Stream | 31.4% | 5.1% | 2.4% | 0 | 0 | 0 |
| `tel8k_tim2190_cs` | 1.7B | 25.6% | 2.1% | 4.5% | 0 | 0 | 0 |
| `tel8k_tim2190_cs` | Stream | 35.9% | 7.0% | 2.6% | 0 | 0 | 0 |
| `aralas_test_disjoint` | 1.7B | 38.2% | 7.9% | 13.0% | 0 | 3 | 11 |
| `aralas_test_disjoint` | Stream | 42.8% | 17.6% | 3.9% | 0 | 0 | 22 |

*Repeats* are transcripts with a looped phrase. *Cut short* are transcripts with less than half of the reference words, counted for references of eight words or more. *Empty* counts clips with no text; the sets have no clips without speech, so it says nothing about how a model treats them.

## Filler removal

`clean_speech` removes `э-э`, `ммм`, `uh` and stutters. It is off by default. This is its effect on the WER of Quraq-1.7B:

| Test set | Off | On | Change |
|---|---:|---:|---:|
| `fleurs_kk` | 11.4% | 11.3% | −0.1 pp |
| `tel8k_fleurs_kk` | 17.3% | 17.2% | −0.1 pp |
| `farabi_kk` | 12.4% | 12.4% | 0.0 pp |
| `fleurs_ru` | 7.1% | 7.2% | 0.0 pp |
| `tel8k_fleurs_ru` | 11.1% | 11.1% | 0.0 pp |
| `sova_ru` | 18.1% | 18.4% | +0.3 pp |
| `open_calls_ru` | 30.7% | 30.9% | +0.2 pp |
| `fleurs_en` | 4.9% | 4.9% | 0.0 pp |
| `tim2190_cs` | 26.1% | 23.5% | −2.6 pp |
| `tel8k_tim2190_cs` | 32.1% | 29.7% | −2.4 pp |
| `aralas_test_disjoint` | 59.1% | 57.1% | −2.0 pp |

It helps where people hesitate a lot (mixed speech, podcasts) and costs up to 0.3 pp on `sova_ru` and `open_calls_ru`, where the references keep the fillers and repeated words. Changes are calculated before rounding.

## Both models together

File uploads through `quraq-serve` with default settings. *Large model called* is the share of clips where `auto` used Quraq-1.7B.

| Clips | `stream` | `auto` | `flagship` | Large model called |
|---|---:|---:|---:|---:|
| `fleurs_kk`, first 100 clips | 19.2% | 14.6% | 11.2% | 37% |
| `tel8k_fleurs_kk`, first 100 clips | 28.5% | 19.1% | 17.9% | 70% |
| `tim2190_cs`, all 31 clips | 38.7% | 26.5% | 26.5% | 100% |

`auto` calls the large model only when the draft looks unreliable. On mixed speech that is almost every time, so there it gives the accuracy of the large model without saving work.

These runs used the 1.0.0 server. Version 1.0.1 cuts recordings longer than 28 s (Stream) or 35 s (1.7B) at pauses, which a few clips of these sets exceed (the longest is 43 s); shorter clips reach the models unchanged.

## Speed

Measured on NVIDIA H200 GPUs in BF16.

| | Quraq-1.7B | Quraq-Stream-0.6B |
|---|---:|---:|
| Archive processing on two GPUs, `fleurs_kk` | 34 × real time | 1,180 × real time |
| Batch size | 16 | 32 |

Speech detection with Silero VAD takes about 11 ms for 10 s of audio on one CPU thread, about 900 × real time. The servers run it on every recording. Quraq-1.7B decodes every piece: a 5 minute recording takes about 4 s on one H200 for Quraq-1.7B (median 3.9 s, at most 6.7 s over nine recordings) and 0.6 s for Quraq-Stream-0.6B. The 1.0.0 server took 14 s in the median and 31 s on average for the same recordings, and the slowest took about two minutes. One cause is that PyTorch prepared its attention anew for every new input length; 1.0.1 switches that attention backend off at load.

## Long recordings and recordings without speech

The 11 test sets above have no recordings longer than 43 s and none without speech. These separate measurements cover both cases. Clips of one test set were joined at their original levels: with 0.3 s pauses for the 160 recordings, and with pauses of 0.3 to 1.5 s for the others. The 300 s set has three recordings each from `fleurs_kk`, `fleurs_ru` and `fleurs_en`.

Word error rate on long recordings, lower is better. "Server" means `python -m quraq.serve_bridge`:

| Model | Recording | 1.0.0 | 1.0.1 (cut at pauses) | Clip by clip (reference) |
|---|---|---:|---:|---:|
| Quraq-Stream-0.6B | 160 recordings, 87 s on average | 89.1% (chunked decoding, called directly on all 160) | 17.5% (server) | 16.1% |
| Quraq-Stream-0.6B | 300 s, 9 recordings | 90.2% (server) | 15.4% (server) | not measured |
| Quraq-1.7B | 160 recordings, 87 s on average | not measured | 9.8% (server) | 8.8% |
| Quraq-1.7B | 300 s, 9 recordings | 78.3% (server); 79.2% (README call, whole recording) | 7.6% (server) | not measured |

Cutting still costs a little: joined recordings are +1.37 pp worse for Quraq-Stream-0.6B and +1.00 pp for Quraq-1.7B than clip-by-clip decoding. Quraq-Stream-0.6B pieces are at most 12 s because, against clip by clip on the 160 recordings, pieces of 16 s cost +2.1 pp, 20 s +3.9 to +5.6 pp and 28 s +9.2 pp (a second set of recordings gave +2.2 pp at 20 s). Clips with less than 0.2 s of detected speech return empty text. The 120 s figure of the 1.7B in 1.0.0 (43.8%) comes from 12 recordings, the 300 s figure from nine.

For Quraq-Stream-0.6B a single pass already loses words from about 30 s: 24.1% at 30 s and 26.8% at 44 s, against 17.6% and 14.1% clip by clip. Quraq-1.7B outputs stopped early on long Kazakh recordings because of the limit of 512 new tokens.

Through the 1.0.0 server, joined recordings of 46 s and longer gave these WERs against the same clips decoded one by one:

| Recording | Quraq-Stream-0.6B | Quraq-1.7B |
|---|---:|---:|
| 46 s | 88.9% against 15.6% | +4.8 pp |
| 60 s | 89.0% against 14.7% | +8.4 pp |
| 120 s | 88.4% against 15.3% | +44 pp |

In the usage example of 1.0.0, Quraq-Stream-0.6B gave 41.8% WER on stereo files at 16 kHz, against 13.9% for the same files in mono.

Clips without speech: 300 clips of 2 to 20 s with white, pink and brown noise, mains hum, ring tones, silence with clicks, and background taken from real recordings.

| | Text written (1.0.0) | Text written (1.0.1 server) |
|---|---:|---:|
| Quraq-1.7B | 300 of 300 | 7 of 300 |
| Qwen3-ASR-1.7B (base model) | 7 of 300 | not measured |
| Quraq-Stream-0.6B | words in 235 of 300 (some output for all 300) | words in 5 of 300 |

The speech check needs 0.2 s of detected speech. It emptied 2 of the 5,873 test clips, both short phrases, one from `sova_ru` and one from `open_calls_ru`. On 400 clips without speech (the 300 above and 100 more, including music and environmental sounds) text was still written for 8 clips by Quraq-1.7B and 5 by Quraq-Stream-0.6B. Clips of up to 28 s (Stream) or 35 s (1.7B) reach the models unchanged.

**Pauses inside a recording.** Two FLEURS phrases were joined with 60 s of silence or music between them and sent through the 1.0.1 gateway, 120 recordings of each kind. Extra words appeared in the gap in 10 of 120 recordings with music (three tracks) and in 2 of 120 with silence. With music the WER of the recording was 5.5 to 6.0 pp higher than for the two phrases sent one by one. Cut music out of a recording before you send it if you can.

Through the 1.0.1 server the suites give:

| Test set | Quraq-1.7B | Quraq-Stream-0.6B |
|---|---:|---:|
| `fleurs_kk` | 11.41% (11.40) | 17.10% (17.21) |
| `fleurs_ru` | 7.08% (7.1) | 12.24% (12.28) |
| `open_calls_ru` | 30.84% (30.66) | 35.74% (36.01) |
| `sova_ru` | 18.21% (18.08) | 21.08% (21.25) |

The published 1.0.0 value is in brackets. Differences of up to 0.4 pp come from rounding, batching and the attention backend, and stay within the confidence intervals.

A few test clips are longer than 28 s. On the 24 in `fleurs_kk` (up to 43 s), the 1.0.1 server is slightly worse than the 1.0.0 server: 18.26% against 17.05% for Quraq-Stream-0.6B, and 12.21% against 11.49% for Quraq-1.7B, which cuts only the 8 clips above 35 s. With 24 clips these differences are rough.

## Test sets

| Name | Source | Clips | What it is |
|---|---|---:|---|
| `fleurs_kk`, `fleurs_ru`, `fleurs_en` | `google/fleurs`, test | 856, 775, 647 | Read sentences |
| `tel8k_fleurs_kk`, `tel8k_fleurs_ru`, `tel8k_tim2190_cs` | the sets above and below | 856, 775, 31 | The same clips through an 8 kHz phone codec with noise; some also get echo or packet loss |
| `tim2190_cs` | `Tim2190/kazakh-codeswitch-asr` | 31 | Kazakh and Russian mixed |
| `aralas_test_disjoint` | `InflexionLab/Aralas`, test | 402 | Podcasts with mixed speech; references are machine-made |
| `farabi_kk` | `farabi-lab/kazakh-stt`, test | 500 | Kazakh recorded on mobile phones |
| `sova_ru` | `bond005/sova_rudevices`, test | 500 | Russian on noisy devices |
| `open_calls_ru` | `Joarnixon/open-stt-calls` | 500 | Real Russian phone calls |

## Protocol

- **Language:** every model detects it. No language hint, no prompt.
- **Decoding:** greedy. Speech-LLM and Whisper models generate at most 256 tokens; Quraq-Stream uses greedy CTC.
- **Scoring:** corpus-level WER and CER after Unicode clean-up, lower case and removal of punctuation. `15` and `пятнадцать` count as different. An English word written in Cyrillic counts as an error.
- **Intervals:** bootstrap over clips, 1,000 resamples ([`scripts/bootstrap_wer.py`](../scripts/bootstrap_wer.py)). Comparisons with Whisper use a paired bootstrap.
- **Base model:** `Qwen/Qwen3-ASR-1.7B` was run on five sets only. It does not support Kazakh.

### Overlap between training and test data

- Test texts do not match training texts word for word, with one exception: a three-word phrase in `open_calls_ru`. Near-copies of short texts cannot be ruled out: 30% of the `sova_ru` clips and 36% of the `open_calls_ru` clips have fewer than five words.
- KSC2 test clips are in the training data: 3,017 of 6,703 clips that [`meetkai/kazakh-asr-eval`](https://huggingface.co/datasets/meetkai/kazakh-asr-eval) samples from the KSC2 test set match training rows by text and duration (see [TRAINING.md](TRAINING.md#ksc2-test-clips-are-in-the-training-data)). We publish no KSC2 test result. Do not evaluate Quraq 1.0 on the KSC2 test set or on the KSC2 parts of that dataset.
- `farabi_kk`: no recording is in both the test and the training part. The speakers are not separated. The dataset has no speaker field, but judging by the speaker number in the file name, 31 of the 333 test speakers also occur in training (303 training clips, 0.8 h), which affects 41 of the 500 test clips. Quraq-1.7B has a WER of 12.5% on those 41 clips and 12.4% on the other 459.
- `sova_ru`: the [dataset card](https://huggingface.co/datasets/bond005/sova_rudevices) says that "audio recordings of the same speakers can be in different splits at the same time", so test speakers may also be in training. Two test clips are identical to training clips.
- `open_calls_ru`: `Joarnixon/open-stt-calls` was not a training source, but 8 of the 500 clips are the same recordings as clips in the SOVA training part (the ends differ by 10 to 30 ms). We do not know whether the call recordings are part of SOVA or the calls set re-uses SOVA audio. The tables above include these clips. Without them, and without the two `sova_ru` clips above, the WER of Quraq-1.7B changes by less than 0.1 pp.
- `InflexionLab/Aralas` was never used for training. Clips from Aralas speakers that also occur in its train or dev part were removed from the test.
- Earlier training stages used other subsets. There, two of the 500 `farabi_kk` sentences and some very short phrases from `sova_ru` and `open_calls_ru` also occur as text in other recordings.
- The `tel8k` sets are made with the same augmentation code as the training clips (`src/quraq/data/augment.py`). They show robustness to a simulated phone line like the one used in training, not to an unseen channel. `open_calls_ru` is the only set with real calls.
- Training stages and the weights for averaging were compared on these same test sets, so the results may be slightly optimistic.

## Run it yourself

```bash
# FLEURS and tim2190_cs; the flag adds the Aralas test
uv run quraq data prepare-eval --output eval --include-rd-only-aralas

# sova_ru; the flag adds the phone calls
uv run quraq data prepare-telephony-eval --output eval/telephony --include-rd-only-calls

uv run quraq benchmark \
  --manifest eval/clean/fleurs_kk.jsonl --audio-root eval/clean \
  --model unbatch/quraq-1.7b --backend qwen3_asr \
  --batch-size 16 --max-new-tokens 256 --output results/fleurs_kk

uv run python scripts/bootstrap_wer.py results/fleurs_kk/predictions.jsonl
```

- The 8 kHz copies are made with `prepare-telephony-eval --degrade-manifest`.
- `farabi_kk` has no builder. Its 500 clip IDs are in [`configs/eval_farabi_kk_ids.txt`](../configs/eval_farabi_kk_ids.txt); access to the dataset is by request.
- The list of sets is in [`configs/eval_suite.yaml`](../configs/eval_suite.yaml).
- `quraq benchmark` does not cut recordings or check for speech. Use clips of at most 28 s with it; longer recordings get the errors described above.
