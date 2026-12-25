"""Pure-Python audit engine for Aralas-schema code-switching corpora.

Computes exact cross-split speaker overlap (verifying the n2 + 2*n3 identity and general
multi-split algebra), speaker-disjoint evaluation filters, (channel, speaker) connected
components, window duration percentiles, fixed-batch padding waste, language distributions,
switch-point counts, and intra-word morphology breakdowns.
"""

from __future__ import annotations

import importlib
import math
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quraq.data.manifest import AudioManifestEntry, WordSpan

RecordLike = AudioManifestEntry | Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class SpeakerOverlapReport:
    """Exact cross-split speaker overlap counts and n1/n2/n3/... multiplicity algebra."""

    speakers_per_split: dict[str, int]
    unique_speakers_total: int
    split_speaker_sum: int
    n1_single_split: int
    n2_two_splits: int
    n3_three_splits: int
    split_multiplicity_counts: dict[int, int]
    unique_multi_split_speakers: int
    excess_split_occurrences: int
    train_dev_overlap: tuple[str, ...]
    train_test_overlap: tuple[str, ...]
    dev_test_overlap: tuple[str, ...]
    train_dev_test_overlap: tuple[str, ...]
    leaked_eval_speakers: tuple[str, ...]

    def verify_algebra(self) -> bool:
        """Verify exact multiplicity identities across any number of splits."""
        total_from_mult = sum(self.split_multiplicity_counts.values())
        excess_from_mult = sum(
            (k - 1) * count for k, count in self.split_multiplicity_counts.items()
        )
        multi_from_mult = sum(
            count for k, count in self.split_multiplicity_counts.items() if k >= 2
        )
        return (
            total_from_mult == self.unique_speakers_total
            and excess_from_mult == self.excess_split_occurrences
            and multi_from_mult == self.unique_multi_split_speakers
            and self.n1_single_split == self.split_multiplicity_counts.get(1, 0)
            and self.n2_two_splits == self.split_multiplicity_counts.get(2, 0)
            and self.n3_three_splits == self.split_multiplicity_counts.get(3, 0)
        )


@dataclass(frozen=True, slots=True)
class SpeakerDisjointSelection:
    """Result of filtering dev/test windows to remove speakers seen in train."""

    train_speaker_count: int
    leaked_speakers: tuple[str, ...]
    kept_ids_by_split: dict[str, tuple[str, ...]]
    dropped_ids_by_split: dict[str, tuple[str, ...]]
    retention_rate_by_split: dict[str, float]


@dataclass(frozen=True, slots=True)
class ConnectedComponent:
    """Connected component in the (channel, speaker) bipartite graph."""

    component_id: int
    channels: tuple[str, ...]
    speakers: tuple[str, ...]
    record_ids: tuple[str, ...]
    total_duration_s: float


@dataclass(frozen=True, slots=True)
class DurationPercentiles:
    """Window duration summary statistics."""

    count: int
    min_s: float
    p5_s: float
    p25_s: float
    p50_s: float
    p75_s: float
    p95_s: float
    max_s: float
    mean_s: float
    over_28s_count: int
    over_30s_count: int


@dataclass(frozen=True, slots=True)
class AralasAuditReport:
    """Comprehensive diagnostic report over an Aralas-compatible corpus."""

    total_records: int
    total_duration_s: float
    split_counts: dict[str, int]
    speaker_overlap: SpeakerOverlapReport
    duration_percentiles: DurationPercentiles
    batch_size: int
    padding_waste_pct: float
    worst_batch_padding_waste_pct: float
    language_counts: dict[str, int]
    language_shares: dict[str, float]
    switch_point_counts: dict[str, int]
    total_switch_points: int
    morph_type_counts: dict[str, int]
    channel_speaker_component_count: int


def _extract_id(record: RecordLike, fallback_idx: int) -> str:
    if isinstance(record, AudioManifestEntry):
        return record.id
    raw = record.get("id")
    return str(raw) if raw is not None else f"row_{fallback_idx}"


def _extract_split(record: RecordLike) -> str:
    if isinstance(record, AudioManifestEntry):
        return record.split
    raw = record.get("split", "train")
    if raw is None or not str(raw).strip():
        return "train"
    return str(raw).strip()


def _extract_duration(record: RecordLike) -> float:
    if isinstance(record, AudioManifestEntry):
        return record.duration_s
    val = record.get("duration_s", record.get("duration"))
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Record has missing or invalid duration: {val!r}")
    dur = float(val)
    if not math.isfinite(dur) or dur < 0.0:
        raise ValueError(f"Record duration must be finite and >= 0.0, got {dur!r}")
    return dur


def _extract_words(record: RecordLike) -> Sequence[WordSpan | Mapping[str, Any]]:
    if isinstance(record, AudioManifestEntry):
        return record.words
    raw = record.get("words")
    if isinstance(raw, (list, tuple)):
        return raw
    return ()


def _word_field(word: WordSpan | Mapping[str, Any], name: str, default: Any = None) -> Any:
    if isinstance(word, WordSpan):
        return getattr(word, name, default)
    return word.get(name, default)


def _extract_speakers(record: RecordLike) -> tuple[str, ...]:
    if isinstance(record, AudioManifestEntry):
        if record.speakers:
            return tuple(dict.fromkeys(s.strip() for s in record.speakers if s.strip()))
        return tuple(
            dict.fromkeys(
                w.speaker.strip() for w in record.words if w.speaker and w.speaker.strip()
            )
        )
    raw = record.get("speakers")
    if isinstance(raw, (list, tuple)):
        cleaned = tuple(
            dict.fromkeys(str(s).strip() for s in raw if s is not None and str(s).strip())
        )
        if cleaned:
            return cleaned
    # Fallback to words[].speaker for Mapping records, mirroring AudioManifestEntry.
    word_spks: list[str] = []
    for w in _extract_words(record):
        w_spk = _word_field(w, "speaker", None)
        if w_spk is not None and str(w_spk).strip():
            word_spks.append(str(w_spk).strip())
    return tuple(dict.fromkeys(word_spks))


def _extract_channel(record: RecordLike) -> str | None:
    if isinstance(record, AudioManifestEntry):
        return record.channel or record.video_id
    ch = record.get("channel") or record.get("video_id")
    return str(ch).strip() if ch is not None and str(ch).strip() else None


def _percentile_linear(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    return float(sorted_values[low] * (1.0 - frac) + sorted_values[high] * frac)


def compute_padding_waste(
    durations_s: Sequence[float],
    *,
    batch_size: int = 32,
) -> tuple[float, float]:
    """Compute overall and worst-batch padding waste percentages at fixed ``batch_size``.

    Returns:
        ``(overall_waste_pct, worst_batch_waste_pct)`` in ``[0.0, 100.0]``.
    """
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")
    if not durations_s:
        return 0.0, 0.0

    validated: list[float] = []
    for idx, val in enumerate(durations_s):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"durations_s[{idx}] must be a finite number, got {val!r}.")
        if val < 0.0:
            raise ValueError(f"durations_s[{idx}] must be >= 0.0, got {val!r}.")
        validated.append(float(val))

    total_real = 0.0
    total_padded = 0.0
    worst_waste = 0.0

    for offset in range(0, len(validated), batch_size):
        batch = validated[offset : offset + batch_size]
        batch_real = sum(batch)
        batch_max = max(batch)
        batch_padded = batch_max * len(batch)
        total_real += batch_real
        total_padded += batch_padded
        if batch_padded > 0.0:
            batch_waste = 100.0 * (batch_padded - batch_real) / batch_padded
            if batch_waste > worst_waste:
                worst_waste = batch_waste

    overall_waste = (
        100.0 * (total_padded - total_real) / total_padded if total_padded > 0.0 else 0.0
    )
    return round(overall_waste, 4), round(worst_waste, 4)


def compute_speaker_overlap(
    records: Iterable[RecordLike],
    *,
    train_split: str = "train",
    dev_split: str = "dev",
    test_split: str = "test",
) -> SpeakerOverlapReport:
    """Compute exact cross-split speaker overlap and verify multiplicity algebra."""
    split_speakers: dict[str, set[str]] = defaultdict(set)
    speaker_to_splits: dict[str, set[str]] = defaultdict(set)

    for rec in records:
        split = _extract_split(rec)
        for spk in _extract_speakers(rec):
            split_speakers[split].add(spk)
            speaker_to_splits[spk].add(split)

    canonical_splits = (train_split, dev_split, test_split)
    for sp in canonical_splits:
        split_speakers.setdefault(sp, set())

    train_set = split_speakers[train_split]
    dev_set = split_speakers[dev_split]
    test_set = split_speakers[test_split]

    non_train_union: set[str] = set()
    for split_name, spk_set in split_speakers.items():
        if split_name != train_split:
            non_train_union.update(spk_set)

    train_dev = tuple(sorted(train_set & dev_set))
    train_test = tuple(sorted(train_set & test_set))
    dev_test = tuple(sorted(dev_set & test_set))
    all_three = tuple(sorted(train_set & dev_set & test_set))
    leaked_eval = tuple(sorted(train_set & non_train_union))

    multiplicity: Counter[int] = Counter(len(sp_set) for sp_set in speaker_to_splits.values())
    mult_dict = dict(sorted(multiplicity.items()))

    n1 = mult_dict.get(1, 0)
    n2 = mult_dict.get(2, 0)
    n3 = mult_dict.get(3, 0)
    unique_multi = sum(count for k, count in mult_dict.items() if k >= 2)

    unique_total = len(speaker_to_splits)
    split_sum = sum(len(s) for s in split_speakers.values())
    excess = split_sum - unique_total

    return SpeakerOverlapReport(
        speakers_per_split={k: len(v) for k, v in sorted(split_speakers.items())},
        unique_speakers_total=unique_total,
        split_speaker_sum=split_sum,
        n1_single_split=n1,
        n2_two_splits=n2,
        n3_three_splits=n3,
        split_multiplicity_counts=mult_dict,
        unique_multi_split_speakers=unique_multi,
        excess_split_occurrences=excess,
        train_dev_overlap=train_dev,
        train_test_overlap=train_test,
        dev_test_overlap=dev_test,
        train_dev_test_overlap=all_three,
        leaked_eval_speakers=leaked_eval,
    )


def build_speaker_disjoint_eval_ids(
    records: Iterable[RecordLike],
    *,
    train_split: str = "train",
    eval_splits: Collection[str] = ("dev", "test"),
) -> SpeakerDisjointSelection:
    """Filter ``dev``/``test`` record IDs to remove any utterance containing a ``train`` speaker."""
    materialized = list(records)
    eval_set = set(eval_splits)

    train_speakers: set[str] = set()
    for rec in materialized:
        if _extract_split(rec) == train_split:
            train_speakers.update(_extract_speakers(rec))

    kept_by_split: dict[str, list[str]] = {sp: [] for sp in eval_set}
    dropped_by_split: dict[str, list[str]] = {sp: [] for sp in eval_set}
    leaked_speakers: set[str] = set()

    for idx, rec in enumerate(materialized):
        split = _extract_split(rec)
        if split not in eval_set:
            continue
        rec_id = _extract_id(rec, idx)
        rec_speakers = set(_extract_speakers(rec))
        overlap = rec_speakers & train_speakers
        if overlap:
            dropped_by_split[split].append(rec_id)
            leaked_speakers.update(overlap)
        else:
            kept_by_split[split].append(rec_id)

    retention: dict[str, float] = {}
    for sp in sorted(eval_set):
        kept_count = len(kept_by_split[sp])
        total_sp = kept_count + len(dropped_by_split[sp])
        retention[sp] = round(kept_count / total_sp, 6) if total_sp > 0 else 1.0

    return SpeakerDisjointSelection(
        train_speaker_count=len(train_speakers),
        leaked_speakers=tuple(sorted(leaked_speakers)),
        kept_ids_by_split={sp: tuple(kept_by_split[sp]) for sp in sorted(eval_set)},
        dropped_ids_by_split={sp: tuple(dropped_by_split[sp]) for sp in sorted(eval_set)},
        retention_rate_by_split=retention,
    )


def build_channel_speaker_components(
    records: Iterable[RecordLike],
) -> list[ConnectedComponent]:
    """Group records into connected components over ``(channel, speakers)`` for clean re-splits."""
    materialized = list(records)
    parent: dict[str, str] = {}

    def _find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    rec_nodes: list[tuple[str, str | None, tuple[str, ...], float]] = []
    for idx, rec in enumerate(materialized):
        rec_id = _extract_id(rec, idx)
        channel = _extract_channel(rec)
        speakers = _extract_speakers(rec)
        dur = _extract_duration(rec)

        r_node = f"rec:{rec_id}"
        parent.setdefault(r_node, r_node)
        if channel is not None:
            c_node = f"ch:{channel}"
            parent.setdefault(c_node, c_node)
            _union(r_node, c_node)
        for spk in speakers:
            s_node = f"spk:{spk}"
            parent.setdefault(s_node, s_node)
            _union(r_node, s_node)

        rec_nodes.append((rec_id, channel, speakers, dur))

    comp_channels: dict[str, set[str]] = defaultdict(set)
    comp_speakers: dict[str, set[str]] = defaultdict(set)
    comp_records: dict[str, list[str]] = defaultdict(list)
    comp_durations: dict[str, float] = defaultdict(float)

    for rec_id, channel, speakers, dur in rec_nodes:
        root = _find(f"rec:{rec_id}")
        comp_records[root].append(rec_id)
        comp_durations[root] += dur
        if channel is not None:
            comp_channels[root].add(channel)
        comp_speakers[root].update(speakers)

    components: list[ConnectedComponent] = []
    for comp_idx, root in enumerate(sorted(comp_records.keys())):
        components.append(
            ConnectedComponent(
                component_id=comp_idx,
                channels=tuple(sorted(comp_channels[root])),
                speakers=tuple(sorted(comp_speakers[root])),
                record_ids=tuple(comp_records[root]),
                total_duration_s=round(comp_durations[root], 6),
            )
        )
    return components


def audit_aralas_corpus(
    records: Iterable[RecordLike],
    *,
    batch_size: int = 32,
) -> AralasAuditReport:
    """Run full diagnostic audit over an Aralas-schema record stream."""
    materialized = list(records)
    split_counts: Counter[str] = Counter()
    durations: list[float] = []
    lang_counts: Counter[str] = Counter()
    switch_counts: Counter[str] = Counter()
    morph_counts: Counter[str] = Counter()

    for rec in materialized:
        split_counts[_extract_split(rec)] += 1
        durations.append(_extract_duration(rec))

        prev_cs_lang: str | None = None
        for word in _extract_words(rec):
            raw_lang = _word_field(word, "lang", None)
            lang_key = (
                str(raw_lang).strip()
                if raw_lang is not None and str(raw_lang).strip()
                else "unlabelled"
            )
            lang_counts[lang_key] += 1

            raw_morph = _word_field(word, "morph_type", None)
            if raw_morph is not None and str(raw_morph).strip():
                morph_counts[str(raw_morph).strip()] += 1

            cs_active = bool(_word_field(word, "cs_active", False))
            if cs_active and raw_lang is not None and str(raw_lang).strip():
                curr_lang = str(raw_lang).strip()
                if prev_cs_lang is not None and curr_lang != prev_cs_lang:
                    switch_counts[f"{prev_cs_lang}->{curr_lang}"] += 1
                prev_cs_lang = curr_lang

    sorted_durations = sorted(durations)
    total_dur = sum(durations)
    dur_stats = DurationPercentiles(
        count=len(durations),
        min_s=round(sorted_durations[0], 4) if sorted_durations else 0.0,
        p5_s=round(_percentile_linear(sorted_durations, 5.0), 4),
        p25_s=round(_percentile_linear(sorted_durations, 25.0), 4),
        p50_s=round(_percentile_linear(sorted_durations, 50.0), 4),
        p75_s=round(_percentile_linear(sorted_durations, 75.0), 4),
        p95_s=round(_percentile_linear(sorted_durations, 95.0), 4),
        max_s=round(sorted_durations[-1], 4) if sorted_durations else 0.0,
        mean_s=round(total_dur / len(durations), 4) if durations else 0.0,
        over_28s_count=sum(1 for d in durations if d > 28.0),
        over_30s_count=sum(1 for d in durations if d > 30.0),
    )

    overall_waste, worst_waste = compute_padding_waste(durations, batch_size=batch_size)
    speaker_overlap = compute_speaker_overlap(materialized)
    components = build_channel_speaker_components(materialized)

    total_words = sum(lang_counts.values())
    lang_shares = {
        k: round(v / total_words, 6) if total_words > 0 else 0.0
        for k, v in sorted(lang_counts.items())
    }

    return AralasAuditReport(
        total_records=len(materialized),
        total_duration_s=round(total_dur, 4),
        split_counts=dict(sorted(split_counts.items())),
        speaker_overlap=speaker_overlap,
        duration_percentiles=dur_stats,
        batch_size=batch_size,
        padding_waste_pct=overall_waste,
        worst_batch_padding_waste_pct=worst_waste,
        language_counts=dict(sorted(lang_counts.items())),
        language_shares=lang_shares,
        switch_point_counts=dict(sorted(switch_counts.items())),
        total_switch_points=sum(switch_counts.values()),
        morph_type_counts=dict(sorted(morph_counts.items())),
        channel_speaker_component_count=len(components),
    )


def iter_hf_parquet_rows(
    parquet_paths: Sequence[Path | str],
    *,
    columns: Sequence[str] | None = None,
    batch_size: int = 4096,
) -> Iterator[dict[str, Any]]:
    """Lazily stream rows from Hugging Face Parquet shards using bounded record batches."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    try:
        pq: Any = importlib.import_module("pyarrow.parquet")
    except ImportError as exc:
        raise RuntimeError(
            "Optional dependency 'pyarrow' is required to read Parquet shards directly."
        ) from exc

    selected = list(columns) if columns is not None else None
    for shard_path in parquet_paths:
        pf = pq.ParquetFile(Path(shard_path))
        for record_batch in pf.iter_batches(batch_size=batch_size, columns=selected):
            for row in record_batch.to_pylist():
                if isinstance(row, dict):
                    yield row
