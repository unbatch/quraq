"""WER with 95% confidence intervals and error types from `quraq benchmark` predictions.

    python scripts/bootstrap_wer.py results/fleurs_kk/predictions.jsonl
    python scripts/bootstrap_wer.py results/fleurs_kk/predictions.jsonl \
        --baseline whisper/fleurs_kk/predictions.jsonl

With --baseline, both files must hold the same clips; the difference is tested with a
paired bootstrap over clips.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from quraq.eval.alignment import align_sequences
from quraq.eval.call_eval import detect_repetition_loop
from quraq.eval.metrics import EvalSample, compute_pc_f1, normalize_for_eval
from quraq.orthography.clean_speech import clean_speech


def load(path: Path) -> dict[str, dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    by_id = {row["sample_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise SystemExit(f"{path}: clip IDs repeat.")
    if any(not tokens(row["ref_text"]) for row in rows):
        raise SystemExit(f"{path}: some references have no words.")
    return by_id


def tokens(text: str) -> list[str]:
    return normalize_for_eval(text, script_agnostic=False)


def word_errors(rows: dict[str, dict[str, Any]]) -> dict[str, tuple[int, int]]:
    result = {}
    for key, row in rows.items():
        aligned = align_sequences(tokens(row["ref_text"]), tokens(row["hyp_text"]))
        result[key] = (aligned.distance, aligned.ref_len)
    return result


def interval(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    return ordered[int(0.025 * len(ordered))], ordered[int(0.975 * len(ordered)) - 1]


def summarize(rows: dict[str, dict[str, Any]], resamples: int, seed: int) -> dict[str, Any]:
    subs = dels = ins = words = char_errors = chars = clean_errors = 0
    empty = loops = cut_short = 0
    for row in rows.values():
        ref, hyp = tokens(row["ref_text"]), tokens(row["hyp_text"])
        aligned = align_sequences(ref, hyp)
        subs += aligned.substitutions
        dels += aligned.deletions
        ins += aligned.insertions
        words += aligned.ref_len
        by_char = align_sequences(list(" ".join(ref)), list(" ".join(hyp)))
        char_errors += by_char.distance
        chars += by_char.ref_len
        clean_errors += align_sequences(ref, tokens(clean_speech(row["hyp_text"]))).distance
        empty += not hyp
        loops += detect_repetition_loop(row["hyp_text"])
        cut_short += len(ref) >= 8 and len(hyp) < 0.5 * len(ref)

    pairs = list(word_errors(rows).values())
    rng = random.Random(seed)  # noqa: S311
    draws = []
    for _ in range(resamples):
        sample = rng.choices(pairs, k=len(pairs))
        draws.append(sum(e for e, _ in sample) / sum(n for _, n in sample))
    low, high = interval(draws)
    punctuation = compute_pc_f1(
        [
            EvalSample(sample_id=key, ref_text=row["ref_text"], hyp_text=row["hyp_text"])
            for key, row in rows.items()
        ]
    )
    return {
        "clips": len(rows),
        "ref_words": words,
        "wer": (subs + dels + ins) / words,
        "wer_low": low,
        "wer_high": high,
        "cer": char_errors / chars,
        "substitutions": subs / words,
        "deletions": dels / words,
        "insertions": ins / words,
        "empty": empty,
        "repeats": loops,
        "cut_short": cut_short,
        "wer_clean_speech": clean_errors / words,
        "punctuation_casing_f1": punctuation.combined_f1,
    }


def compare(
    rows: dict[str, dict[str, Any]], baseline: dict[str, dict[str, Any]], resamples: int, seed: int
) -> dict[str, Any]:
    if rows.keys() != baseline.keys():
        raise SystemExit("The two files hold different clips.")
    keys = sorted(rows)
    if any(tokens(rows[key]["ref_text"]) != tokens(baseline[key]["ref_text"]) for key in keys):
        raise SystemExit("The two files hold different references.")
    ours, theirs = word_errors(rows), word_errors(baseline)
    triples = [(ours[key][0] - theirs[key][0], ours[key][1]) for key in keys]
    rng = random.Random(seed)  # noqa: S311
    draws = []
    for _ in range(resamples):
        sample = rng.choices(triples, k=len(triples))
        draws.append(sum(d for d, _ in sample) / sum(n for _, n in sample))
    low, high = interval(draws)
    return {
        "wer_difference": sum(d for d, _ in triples) / sum(n for _, n in triples),
        "difference_low": low,
        "difference_high": high,
        "significant": low > 0 or high < 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = load(args.predictions)
    report = summarize(rows, args.resamples, args.seed)
    if args.baseline is not None:
        report["baseline"] = compare(rows, load(args.baseline), args.resamples, args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
