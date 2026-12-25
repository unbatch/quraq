"""Deterministic anti-shortcut planner for MFA splice code-switching augmentation.

Enforces:
- Mandatory >= 1:1 monolingual negative controls (KK_A+KK_B, RU_A+RU_B, EN_A+EN_B) through the
  exact same splice/LUFS/RIR/noise pipeline so speaker timbre jumps never act as CS shortcuts.
- Per-language negative control coverage: CS splices are only emitted for language pairs where
  BOTH constituent languages have valid monolingual negative controls.
- Donor acoustic matching by gender, median F0 distance, and speaking rate ratio.
- Two mutually exclusive boundary modes: 'natural_pause' OR 'cross_fade' (never mixed).
- Explicit cs_scope='inter_or_intra_sentential' tagging (never claiming intra-word coverage).
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from typing import Literal

from quraq.data.manifest import validate_safe_audio_path


class SplicePlanningError(ValueError):
    """Raised when splice planning cannot satisfy mandatory anti-shortcut invariants."""


class BoundaryMode(StrEnum):
    """Mutually exclusive acoustic splice boundary synthesis modes."""

    NATURAL_PAUSE = "natural_pause"
    CROSS_FADE = "cross_fade"


def _is_finite_float(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _normalize_gender(gender: str) -> str:
    norm = gender.strip().lower()
    if norm in ("f", "female"):
        return "female"
    if norm in ("m", "male"):
        return "male"
    if not norm:
        raise ValueError("DonorClip gender must be non-empty.")
    return norm


@dataclass(frozen=True, slots=True)
class DonorClip:
    """Acoustic and textual metadata for a candidate MFA-aligned splice donor clip."""

    clip_id: str
    audio_path: str
    language: str
    speaker_id: str
    gender: str
    median_f0_hz: float
    speaking_rate_wps: float
    duration_s: float
    text: str
    dataset: str | None = None

    def __post_init__(self) -> None:
        if not self.clip_id.strip():
            raise ValueError("DonorClip.clip_id must be non-empty.")
        validate_safe_audio_path(self.audio_path)
        if not self.language.strip():
            raise ValueError("DonorClip.language must be non-empty.")
        if not self.speaker_id.strip():
            raise ValueError("DonorClip.speaker_id must be non-empty.")
        _normalize_gender(self.gender)
        if not _is_finite_float(self.median_f0_hz) or self.median_f0_hz <= 0.0:
            raise ValueError("DonorClip.median_f0_hz must be finite and > 0.")
        if not _is_finite_float(self.speaking_rate_wps) or self.speaking_rate_wps <= 0.0:
            raise ValueError("DonorClip.speaking_rate_wps must be finite and > 0.")
        if not _is_finite_float(self.duration_s) or self.duration_s <= 0.0:
            raise ValueError("DonorClip.duration_s must be finite and > 0.")
        if not self.text.strip():
            raise ValueError("DonorClip.text must be non-empty.")

    @property
    def normalized_gender(self) -> str:
        return _normalize_gender(self.gender)


@dataclass(frozen=True, slots=True)
class BoundarySpec:
    """Concrete splice boundary parameters enforcing mutual exclusivity of modes."""

    mode: BoundaryMode
    fade_out_ms: float = 0.0
    room_tone_ms: float = 0.0
    fade_in_ms: float = 0.0
    cross_fade_ms: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.mode, BoundaryMode):
            if isinstance(self.mode, str):
                object.__setattr__(self, "mode", BoundaryMode(self.mode.strip().lower()))
            else:
                raise ValueError(f"Unsupported boundary mode: {self.mode!r}")

        for name, val in (
            ("fade_out_ms", self.fade_out_ms),
            ("room_tone_ms", self.room_tone_ms),
            ("fade_in_ms", self.fade_in_ms),
            ("cross_fade_ms", self.cross_fade_ms),
        ):
            if not _is_finite_float(val):
                raise ValueError(f"BoundarySpec.{name} must be finite.")

        if self.mode is BoundaryMode.NATURAL_PAUSE:
            if self.cross_fade_ms != 0.0:
                raise ValueError(
                    "BoundaryMode.NATURAL_PAUSE is mutually exclusive with cross_fade_ms > 0."
                )
            if not (50.0 <= self.room_tone_ms <= 120.0):
                raise ValueError(
                    f"NATURAL_PAUSE room_tone_ms must be in [50.0, 120.0], got {self.room_tone_ms}."
                )
            if not (10.0 <= self.fade_out_ms <= 15.0) or not (10.0 <= self.fade_in_ms <= 15.0):
                raise ValueError(
                    "NATURAL_PAUSE fade_out_ms and fade_in_ms must be in [10.0, 15.0]."
                )
        elif self.mode is BoundaryMode.CROSS_FADE:
            if self.room_tone_ms != 0.0 or self.fade_out_ms != 0.0 or self.fade_in_ms != 0.0:
                raise ValueError(
                    "BoundaryMode.CROSS_FADE is mutually exclusive with room_tone_ms "
                    "or fade_in/out."
                )
            if not (15.0 <= self.cross_fade_ms <= 30.0):
                raise ValueError(
                    f"CROSS_FADE cross_fade_ms must be in [15.0, 30.0], got {self.cross_fade_ms}."
                )


DEFAULT_BIDIRECTIONAL_LANGUAGE_PAIRS: tuple[tuple[str, str], ...] = (
    ("kk", "ru"),
    ("ru", "kk"),
    ("kk", "en"),
    ("en", "kk"),
    ("ru", "en"),
    ("en", "ru"),
)


@dataclass(frozen=True, slots=True)
class SplicePlanConfig:
    """Configuration for deterministic anti-shortcut splice augmentation planning."""

    seed: int = 42
    target_cs_pairs: int = 100
    min_mono_to_cs_ratio: float = 1.0
    max_f0_diff_hz: float = 20.0
    max_rate_ratio: float = 1.15
    require_same_gender: bool = True
    require_distinct_speakers: bool = True
    boundary_mode: BoundaryMode = BoundaryMode.NATURAL_PAUSE
    room_tone_ms_range: tuple[float, float] = (50.0, 120.0)
    fade_ms_range: tuple[float, float] = (10.0, 15.0)
    cross_fade_ms_range: tuple[float, float] = (15.0, 30.0)
    target_lufs: float = -23.0
    apply_shared_rir: bool = True
    apply_shared_noise: bool = True
    language_pairs: tuple[tuple[str, str], ...] = DEFAULT_BIDIRECTIONAL_LANGUAGE_PAIRS
    max_candidates_per_bucket: int = 20_000

    def __post_init__(self) -> None:
        if not isinstance(self.boundary_mode, BoundaryMode):
            if isinstance(self.boundary_mode, str):
                try:
                    coerced = BoundaryMode(self.boundary_mode.strip().lower())
                except ValueError as exc:
                    raise ValueError(f"Unsupported boundary_mode: {self.boundary_mode!r}") from exc
                object.__setattr__(self, "boundary_mode", coerced)
            else:
                raise ValueError(f"Unsupported boundary_mode: {self.boundary_mode!r}")

        if (
            not isinstance(self.target_cs_pairs, int)
            or isinstance(self.target_cs_pairs, bool)
            or self.target_cs_pairs <= 0
        ):
            raise ValueError("target_cs_pairs must be a positive integer.")
        if (
            not isinstance(self.max_candidates_per_bucket, int)
            or isinstance(self.max_candidates_per_bucket, bool)
            or self.max_candidates_per_bucket <= 0
        ):
            raise ValueError("max_candidates_per_bucket must be a positive integer.")

        if not _is_finite_float(self.min_mono_to_cs_ratio) or self.min_mono_to_cs_ratio < 1.0:
            raise ValueError(
                "min_mono_to_cs_ratio must be >= 1.0 "
                "(mandatory >=1:1 monolingual negative controls)."
            )
        if not _is_finite_float(self.max_f0_diff_hz) or self.max_f0_diff_hz <= 0.0:
            raise ValueError("max_f0_diff_hz must be finite and > 0.")
        if not _is_finite_float(self.max_rate_ratio) or self.max_rate_ratio < 1.0:
            raise ValueError("max_rate_ratio must be finite and >= 1.0.")
        if not _is_finite_float(self.target_lufs):
            raise ValueError("target_lufs must be finite.")

        rt_lo, rt_hi = self.room_tone_ms_range
        if (
            not _is_finite_float(rt_lo)
            or not _is_finite_float(rt_hi)
            or rt_lo < 50.0
            or rt_hi > 120.0
            or rt_lo > rt_hi
        ):
            raise ValueError("room_tone_ms_range must be finite and lie within [50.0, 120.0].")
        fd_lo, fd_hi = self.fade_ms_range
        if (
            not _is_finite_float(fd_lo)
            or not _is_finite_float(fd_hi)
            or fd_lo < 10.0
            or fd_hi > 15.0
            or fd_lo > fd_hi
        ):
            raise ValueError("fade_ms_range must be finite and lie within [10.0, 15.0].")
        cf_lo, cf_hi = self.cross_fade_ms_range
        if (
            not _is_finite_float(cf_lo)
            or not _is_finite_float(cf_hi)
            or cf_lo < 15.0
            or cf_hi > 30.0
            or cf_lo > cf_hi
        ):
            raise ValueError("cross_fade_ms_range must be finite and lie within [15.0, 30.0].")

        # Normalize and deduplicate language_pairs while rejecting empty/self pairs.
        deduped_pairs: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for pair in self.language_pairs:
            if len(pair) != 2:
                raise ValueError(f"Each language pair must have 2 elements, got {pair!r}.")
            la, lb = pair[0].strip().lower(), pair[1].strip().lower()
            if not la or not lb or la == lb:
                raise ValueError(
                    f"Language pair must contain two distinct non-empty codes, got {pair!r}."
                )
            norm_pair = (la, lb)
            if norm_pair not in seen:
                seen.add(norm_pair)
                deduped_pairs.append(norm_pair)
        if not deduped_pairs:
            raise ValueError("language_pairs must contain at least one distinct language pair.")
        object.__setattr__(self, "language_pairs", tuple(deduped_pairs))


@dataclass(frozen=True, slots=True)
class SpliceRecipe:
    """Single executable splice instruction (either CS splice or monolingual negative control)."""

    recipe_id: str
    kind: Literal["cs_splice", "mono_control"]
    donor_a_id: str
    donor_b_id: str
    lang_a: str
    lang_b: str
    speaker_a: str
    speaker_b: str
    gender: str
    f0_diff_hz: float
    rate_ratio: float
    boundary: BoundarySpec
    target_lufs: float
    apply_shared_rir: bool
    apply_shared_noise: bool
    combined_text: str
    cs_scope: Literal["inter_or_intra_sentential"] = "inter_or_intra_sentential"


@dataclass(frozen=True, slots=True)
class SplicePlan:
    """Complete deterministic splice plan with validated anti-shortcut guarantees."""

    recipes: tuple[SpliceRecipe, ...]
    cs_count: int
    mono_control_count: int
    mono_to_cs_ratio: float
    boundary_mode: BoundaryMode
    seed: int

    def validate(self, config: SplicePlanConfig) -> None:
        """Verify all anti-shortcut, per-language control, acoustic, and boundary invariants."""
        cs_recipes = [r for r in self.recipes if r.kind == "cs_splice"]
        mono_recipes = [r for r in self.recipes if r.kind == "mono_control"]

        if len(cs_recipes) != self.cs_count or len(mono_recipes) != self.mono_control_count:
            raise SplicePlanningError("SplicePlan counts do not match recipe contents.")

        ratio_frac = Fraction(str(config.min_mono_to_cs_ratio))
        required_mono = math.ceil(self.cs_count * ratio_frac)
        if self.mono_control_count < required_mono:
            raise SplicePlanningError(
                f"Anti-shortcut violation: mono_control_count ({self.mono_control_count}) < "
                f"required ({required_mono}) for cs_count={self.cs_count}."
            )

        cs_langs = {r.lang_a for r in cs_recipes} | {r.lang_b for r in cs_recipes}
        mono_langs = {r.lang_a for r in mono_recipes}
        missing_mono_langs = cs_langs - mono_langs
        if missing_mono_langs:
            raise SplicePlanningError(
                "Anti-shortcut violation: missing monolingual negative controls for CS "
                f"languages: {sorted(missing_mono_langs)}."
            )

        for recipe in self.recipes:
            if recipe.cs_scope != "inter_or_intra_sentential":
                raise SplicePlanningError(
                    f"Recipe {recipe.recipe_id} has invalid cs_scope={recipe.cs_scope!r}."
                )
            if recipe.boundary.mode is not config.boundary_mode:
                raise SplicePlanningError(
                    f"Recipe {recipe.recipe_id} boundary mode mismatch: "
                    f"{recipe.boundary.mode} != {config.boundary_mode}."
                )
            if recipe.f0_diff_hz > config.max_f0_diff_hz + 1e-9:
                raise SplicePlanningError(
                    f"Recipe {recipe.recipe_id} exceeds max_f0_diff_hz ({recipe.f0_diff_hz})."
                )
            if recipe.rate_ratio > config.max_rate_ratio + 1e-9:
                raise SplicePlanningError(
                    f"Recipe {recipe.recipe_id} exceeds max_rate_ratio ({recipe.rate_ratio})."
                )
            if recipe.target_lufs != config.target_lufs:
                raise SplicePlanningError(
                    f"Recipe {recipe.recipe_id} uses inconsistent LUFS normalization."
                )
            if recipe.apply_shared_rir != config.apply_shared_rir:
                raise SplicePlanningError(
                    f"Recipe {recipe.recipe_id} uses inconsistent shared RIR setting."
                )
            if recipe.apply_shared_noise != config.apply_shared_noise:
                raise SplicePlanningError(
                    f"Recipe {recipe.recipe_id} uses inconsistent shared noise setting."
                )
            if recipe.kind == "cs_splice" and recipe.lang_a == recipe.lang_b:
                raise SplicePlanningError(
                    f"CS splice {recipe.recipe_id} must combine two distinct languages."
                )
            if recipe.kind == "mono_control" and recipe.lang_a != recipe.lang_b:
                raise SplicePlanningError(
                    f"Monolingual control {recipe.recipe_id} must combine identical languages."
                )
            if config.require_distinct_speakers and recipe.speaker_a == recipe.speaker_b:
                raise SplicePlanningError(
                    f"Recipe {recipe.recipe_id} violates require_distinct_speakers."
                )


def _speaking_rate_ratio(a: DonorClip, b: DonorClip) -> float:
    hi = max(a.speaking_rate_wps, b.speaking_rate_wps)
    lo = min(a.speaking_rate_wps, b.speaking_rate_wps)
    return hi / lo


def _donors_compatible(a: DonorClip, b: DonorClip, config: SplicePlanConfig) -> bool:
    if a.clip_id == b.clip_id:
        return False
    if config.require_distinct_speakers and a.speaker_id == b.speaker_id:
        return False
    if config.require_same_gender and a.normalized_gender != b.normalized_gender:
        return False
    if abs(a.median_f0_hz - b.median_f0_hz) > config.max_f0_diff_hz:
        return False
    return _speaking_rate_ratio(a, b) <= config.max_rate_ratio


def _sample_boundary(rng: random.Random, config: SplicePlanConfig) -> BoundarySpec:
    if config.boundary_mode is BoundaryMode.NATURAL_PAUSE:
        rt_lo, rt_hi = config.room_tone_ms_range
        fd_lo, fd_hi = config.fade_ms_range
        return BoundarySpec(
            mode=BoundaryMode.NATURAL_PAUSE,
            fade_out_ms=round(rng.uniform(fd_lo, fd_hi), 3),
            room_tone_ms=round(rng.uniform(rt_lo, rt_hi), 3),
            fade_in_ms=round(rng.uniform(fd_lo, fd_hi), 3),
            cross_fade_ms=0.0,
        )
    cf_lo, cf_hi = config.cross_fade_ms_range
    return BoundarySpec(
        mode=BoundaryMode.CROSS_FADE,
        fade_out_ms=0.0,
        room_tone_ms=0.0,
        fade_in_ms=0.0,
        cross_fade_ms=round(rng.uniform(cf_lo, cf_hi), 3),
    )


def _round_robin_take(
    buckets: dict[str, list[tuple[DonorClip, DonorClip]]],
    limit: int,
) -> list[tuple[DonorClip, DonorClip]]:
    """Deterministically interleave pairs across language buckets up to ``limit``."""
    selected: list[tuple[DonorClip, DonorClip]] = []
    keys = sorted(buckets.keys())
    cursors = dict.fromkeys(keys, 0)
    while len(selected) < limit:
        progressed = False
        for key in keys:
            if len(selected) >= limit:
                break
            idx = cursors[key]
            bucket = buckets[key]
            if idx < len(bucket):
                selected.append(bucket[idx])
                cursors[key] = idx + 1
                progressed = True
        if not progressed:
            break
    return selected


def plan_splices(
    donors: Sequence[DonorClip],
    config: SplicePlanConfig | None = None,
) -> SplicePlan:
    """Plan deterministic CS splices paired with >= 1:1 per-language monolingual controls."""
    cfg = config or SplicePlanConfig()
    rng = random.Random(cfg.seed)  # noqa: S311

    active_langs = {lang for pair in cfg.language_pairs for lang in pair}
    by_lang: dict[str, list[DonorClip]] = defaultdict(list)
    for clip in sorted(donors, key=lambda c: c.clip_id):
        lang = clip.language.strip().lower()
        if lang in active_langs:
            by_lang[lang].append(clip)

    # Shuffle per-language pools deterministically before bounded pairing (prevents O(N^2) blowup).
    for lang in sorted(by_lang.keys()):
        rng.shuffle(by_lang[lang])

    bucket_cap = cfg.max_candidates_per_bucket

    # Build monolingual negative control candidate buckets ONLY for configured languages.
    mono_buckets: dict[str, list[tuple[DonorClip, DonorClip]]] = defaultdict(list)
    for lang in sorted(active_langs):
        clips = by_lang.get(lang, [])
        bucket = mono_buckets[lang]
        for i in range(len(clips)):
            if len(bucket) >= bucket_cap:
                break
            for j in range(i + 1, len(clips)):
                if _donors_compatible(clips[i], clips[j], cfg):
                    bucket.append((clips[i], clips[j]))
                    if len(bucket) >= bucket_cap:
                        break
        if not bucket:
            del mono_buckets[lang]

    if not mono_buckets:
        raise SplicePlanningError(
            "No compatible monolingual negative control pairs found; cannot satisfy >= 1:1 "
            "anti-shortcut invariant."
        )

    # Build CS candidate pair buckets ONLY for language pairs where BOTH languages have
    # valid monolingual negative controls (eliminating single-speaker-language shortcuts).
    cs_buckets: dict[str, list[tuple[DonorClip, DonorClip]]] = defaultdict(list)
    for lang_a, lang_b in cfg.language_pairs:
        if lang_a not in mono_buckets or lang_b not in mono_buckets:
            continue
        clips_a = by_lang.get(lang_a, [])
        clips_b = by_lang.get(lang_b, [])
        bucket_key = f"{lang_a}_{lang_b}"
        bucket = cs_buckets[bucket_key]
        for ca in clips_a:
            if len(bucket) >= bucket_cap:
                break
            for cb in clips_b:
                if _donors_compatible(ca, cb, cfg):
                    bucket.append((ca, cb))
                    if len(bucket) >= bucket_cap:
                        break
        if not bucket:
            del cs_buckets[bucket_key]

    if not cs_buckets:
        raise SplicePlanningError(
            "No acoustically compatible cross-lingual donor pairs found whose constituent "
            "languages both have monolingual negative controls."
        )

    for key in sorted(cs_buckets.keys()):
        rng.shuffle(cs_buckets[key])
    for key in sorted(mono_buckets.keys()):
        rng.shuffle(mono_buckets[key])

    total_cs_available = sum(len(v) for v in cs_buckets.values())

    # Only count monolingual controls for languages actually represented in eligible CS pairs.
    eligible_cs_langs = {
        lang
        for bucket in cs_buckets.values()
        for ca, cb in bucket
        for lang in (ca.language.strip().lower(), cb.language.strip().lower())
    }
    active_mono_buckets = {k: v for k, v in mono_buckets.items() if k in eligible_cs_langs}
    total_mono_available = sum(len(v) for v in active_mono_buckets.values())

    # Exact rational arithmetic prevents IEEE-754 ceil overflow (e.g. 187 * 1.1).
    ratio_frac = Fraction(str(cfg.min_mono_to_cs_ratio))
    max_cs_supported_by_mono = int(total_mono_available // ratio_frac)
    actual_cs_count = min(cfg.target_cs_pairs, total_cs_available, max_cs_supported_by_mono)
    while actual_cs_count > 0 and math.ceil(actual_cs_count * ratio_frac) > total_mono_available:
        actual_cs_count -= 1

    if actual_cs_count <= 0:
        raise SplicePlanningError(
            f"Insufficient monolingual controls ({total_mono_available}) for "
            f"min_mono_to_cs_ratio={cfg.min_mono_to_cs_ratio}."
        )

    selected_cs = _round_robin_take(cs_buckets, actual_cs_count)
    used_cs_langs = {
        lang
        for ca, cb in selected_cs
        for lang in (ca.language.strip().lower(), cb.language.strip().lower())
    }
    used_mono_buckets = {k: v for k, v in active_mono_buckets.items() if k in used_cs_langs}
    used_mono_available = sum(len(v) for v in used_mono_buckets.values())

    # Ensure every language appearing in selected_cs gets at least 1 negative control
    # while keeping mono_control_count >= ceil(cs_count * min_mono_to_cs_ratio).
    required_mono = max(math.ceil(len(selected_cs) * ratio_frac), len(used_cs_langs))
    while len(selected_cs) > 0 and required_mono > used_mono_available:
        selected_cs.pop()
        used_cs_langs = {
            lang
            for ca, cb in selected_cs
            for lang in (ca.language.strip().lower(), cb.language.strip().lower())
        }
        used_mono_buckets = {k: v for k, v in active_mono_buckets.items() if k in used_cs_langs}
        used_mono_available = sum(len(v) for v in used_mono_buckets.values())
        required_mono = max(math.ceil(len(selected_cs) * ratio_frac), len(used_cs_langs))

    if not selected_cs:
        raise SplicePlanningError(
            "Unable to satisfy per-language monolingual negative control coverage."
        )

    selected_mono = _round_robin_take(used_mono_buckets, required_mono)

    recipes: list[SpliceRecipe] = []

    def _make_recipe(
        idx: int,
        kind: Literal["cs_splice", "mono_control"],
        clip_a: DonorClip,
        clip_b: DonorClip,
    ) -> SpliceRecipe:
        boundary = _sample_boundary(rng, cfg)
        prefix = "cs" if kind == "cs_splice" else "mono"
        ga, gb = clip_a.normalized_gender, clip_b.normalized_gender
        gender_label = ga if ga == gb else f"{ga}+{gb}"
        return SpliceRecipe(
            recipe_id=f"splice_{prefix}_{idx:06d}",
            kind=kind,
            donor_a_id=clip_a.clip_id,
            donor_b_id=clip_b.clip_id,
            lang_a=clip_a.language.strip().lower(),
            lang_b=clip_b.language.strip().lower(),
            speaker_a=clip_a.speaker_id,
            speaker_b=clip_b.speaker_id,
            gender=gender_label,
            f0_diff_hz=round(abs(clip_a.median_f0_hz - clip_b.median_f0_hz), 4),
            rate_ratio=round(_speaking_rate_ratio(clip_a, clip_b), 4),
            boundary=boundary,
            target_lufs=cfg.target_lufs,
            apply_shared_rir=cfg.apply_shared_rir,
            apply_shared_noise=cfg.apply_shared_noise,
            combined_text=f"{clip_a.text.strip()} {clip_b.text.strip()}",
            cs_scope="inter_or_intra_sentential",
        )

    for idx, (ca, cb) in enumerate(selected_cs):
        recipes.append(_make_recipe(idx, "cs_splice", ca, cb))
    for idx, (ca, cb) in enumerate(selected_mono):
        recipes.append(_make_recipe(idx, "mono_control", ca, cb))

    plan = SplicePlan(
        recipes=tuple(recipes),
        cs_count=len(selected_cs),
        mono_control_count=len(selected_mono),
        mono_to_cs_ratio=round(len(selected_mono) / len(selected_cs), 6),
        boundary_mode=cfg.boundary_mode,
        seed=cfg.seed,
    )
    plan.validate(cfg)
    return plan
