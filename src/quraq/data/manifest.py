"""Typed manifest schema, path safety checks, Lhotse adapters, and streaming JSONL I/O."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import InitVar, dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, TypeGuard

MAX_MANIFEST_LINE_BYTES: int = 1_048_576  # 1 MiB anti-DoS cap per JSONL line
DEFAULT_SAMPLE_RATE_HZ: int = 16_000
DEFAULT_TIMESTAMP_TOLERANCE_S: float = 0.05


class ManifestValidationError(ValueError):
    """Raised when a manifest record or JSONL stream fails strict validation."""


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_utf8_text(value: Any, field_name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ManifestValidationError(f"Field '{field_name}' must be a string.")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ManifestValidationError(f"Field '{field_name}' is not valid UTF-8.") from exc
    if "\x00" in value:
        raise ManifestValidationError(f"Field '{field_name}' must not contain null bytes.")
    if not allow_empty and not value.strip():
        raise ManifestValidationError(f"Field '{field_name}' must be non-empty.")
    return value


def validate_safe_audio_path(
    audio_path: str,
    *,
    allowed_root: Path | None = None,
) -> Path:
    """Validate an audio file path against traversal, control chars, ADS, and root escapes.

    Args:
        audio_path: Raw path string from a manifest entry.
        allowed_root: Optional directory root that the resolved path must reside under.

    Returns:
        Validated ``Path`` object (resolved if ``allowed_root`` is provided).

    Raises:
        ManifestValidationError: If the path fails UTF-8 validation, contains leading/trailing
            whitespace, control characters, UNC/device prefixes, Windows drive-relative paths,
            NTFS Alternate Data Stream colons, parent-directory traversal components (``..``),
            or escapes ``allowed_root``.
    """
    _validate_utf8_text(audio_path, "audio_path")

    if audio_path != audio_path.strip():
        raise ManifestValidationError(
            f"Field 'audio_path' must not have leading or trailing whitespace: {audio_path!r}"
        )

    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in audio_path):
        raise ManifestValidationError(
            "Field 'audio_path' contains forbidden ASCII control characters."
        )

    # Normalize slashes BEFORE checking UNC/device prefixes to block mixed-slash UNC (/\\, \\/).
    norm = audio_path.replace("\\", "/")
    if norm.startswith("//"):
        raise ManifestValidationError(
            f"Field 'audio_path' must not use UNC or device path prefixes: {audio_path!r}"
        )

    win_path = PureWindowsPath(audio_path)
    if win_path.drive.startswith("\\\\"):
        raise ManifestValidationError(
            f"Field 'audio_path' must not use UNC or device drives: {audio_path!r}"
        )
    if bool(win_path.drive) and not bool(win_path.root):
        raise ManifestValidationError(
            f"Windows drive-relative paths are forbidden in audio_path: {audio_path!r}"
        )

    # Reject NTFS Alternate Data Streams (e.g., 'clip.wav:hidden', 'C:\\a\\clip.wav:$DATA').
    for idx, part in enumerate(win_path.parts):
        if idx == 0 and win_path.drive:
            # Anchor like 'C:\\' is allowed to have exactly one colon at index 1.
            if part.count(":") != 1 or len(win_path.drive) != 2 or win_path.drive[1] != ":":
                raise ManifestValidationError(f"Invalid drive syntax in audio_path: {audio_path!r}")
        elif ":" in part:
            raise ManifestValidationError(
                f"Colon / NTFS Alternate Data Stream is forbidden in audio_path: {audio_path!r}"
            )

    # Check both POSIX and Windows path splitting so traversal is blocked cross-platform.
    posix_parts = PurePosixPath(norm).parts
    win_parts = win_path.parts
    if ".." in posix_parts or ".." in win_parts:
        raise ManifestValidationError(
            f"Path traversal component '..' is forbidden in audio_path: {audio_path!r}"
        )

    raw_path = Path(audio_path)
    if allowed_root is not None:
        root_resolved = allowed_root.resolve()
        candidate = (
            raw_path.resolve() if raw_path.is_absolute() else (root_resolved / raw_path).resolve()
        )
        if not candidate.is_relative_to(root_resolved):
            raise ManifestValidationError(
                f"Resolved audio_path {str(candidate)!r} escapes allowed_root "
                f"{str(root_resolved)!r}."
            )
        return candidate

    return raw_path


@dataclass(frozen=True, slots=True)
class WordSpan:
    """Word-level alignment span with optional code-switching and morphology tags."""

    text: str
    start: float
    end: float
    lang: str | None = None
    cs_active: bool = False
    morph_type: str | None = None
    speaker: str | None = None
    token_type: str = "word"  # noqa: S105
    parent_start: float | None = None
    parent_end: float | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate word span invariants."""
        _validate_utf8_text(self.text, "words[].text")
        if not _is_finite_number(self.start) or not _is_finite_number(self.end):
            raise ManifestValidationError("WordSpan 'start' and 'end' must be finite numbers.")
        if self.start < 0.0:
            raise ManifestValidationError(f"WordSpan 'start' must be >= 0.0, got {self.start}.")
        if self.start > self.end:
            raise ManifestValidationError(
                f"WordSpan 'start' ({self.start}) must be <= 'end' ({self.end})."
            )
        if not isinstance(self.cs_active, bool):
            raise ManifestValidationError("WordSpan 'cs_active' must be a boolean.")
        if self.lang is not None:
            _validate_utf8_text(self.lang, "words[].lang")
        if self.morph_type is not None:
            _validate_utf8_text(self.morph_type, "words[].morph_type")
        if self.speaker is not None:
            _validate_utf8_text(self.speaker, "words[].speaker")
        _validate_utf8_text(self.token_type, "words[].token_type")
        if self.parent_start is not None and (
            not _is_finite_number(self.parent_start) or self.parent_start < 0.0
        ):
            raise ManifestValidationError("WordSpan 'parent_start' must be finite and >= 0.0.")
        if self.parent_end is not None and (
            not _is_finite_number(self.parent_end) or self.parent_end < 0.0
        ):
            raise ManifestValidationError("WordSpan 'parent_end' must be finite and >= 0.0.")
        if (
            self.parent_start is not None
            and self.parent_end is not None
            and self.parent_start > self.parent_end
        ):
            raise ManifestValidationError(
                f"WordSpan 'parent_start' ({self.parent_start}) must be <= 'parent_end' "
                f"({self.parent_end})."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "text": self.text,
            "start": float(self.start),
            "end": float(self.end),
            "cs_active": self.cs_active,
            "token_type": self.token_type,
        }
        if self.lang is not None:
            out["lang"] = self.lang
        if self.morph_type is not None:
            out["morph_type"] = self.morph_type
        if self.speaker is not None:
            out["speaker"] = self.speaker
        if self.parent_start is not None:
            out["parent_start"] = float(self.parent_start)
        if self.parent_end is not None:
            out["parent_end"] = float(self.parent_end)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WordSpan:
        """Deserialize and strictly validate a ``WordSpan``."""
        if not isinstance(data, Mapping):
            raise ManifestValidationError("WordSpan entry must be a mapping.")
        start_val = data.get("start")
        end_val = data.get("end")
        if not _is_finite_number(start_val) or not _is_finite_number(end_val):
            raise ManifestValidationError("WordSpan requires finite numeric 'start' and 'end'.")

        parent_start_raw = data.get("parent_start")
        if parent_start_raw is None:
            parent_start = None
        elif _is_finite_number(parent_start_raw):
            parent_start = float(parent_start_raw)
        else:
            raise ManifestValidationError("WordSpan 'parent_start' must be a finite number.")

        parent_end_raw = data.get("parent_end")
        if parent_end_raw is None:
            parent_end = None
        elif _is_finite_number(parent_end_raw):
            parent_end = float(parent_end_raw)
        else:
            raise ManifestValidationError("WordSpan 'parent_end' must be a finite number.")

        cs_active_raw = data.get("cs_active", False)
        if not isinstance(cs_active_raw, bool):
            raise ManifestValidationError("WordSpan 'cs_active' must be a boolean.")

        if "token_type" in data:
            token_type_raw = data["token_type"]
            if not isinstance(token_type_raw, str):
                raise ManifestValidationError("WordSpan 'token_type' must be a string.")
            token_type = token_type_raw
        else:
            token_type = "word"  # noqa: S105

        return cls(
            text=data.get("text", ""),
            start=float(start_val),
            end=float(end_val),
            lang=data.get("lang"),
            cs_active=cs_active_raw,
            morph_type=data.get("morph_type"),
            speaker=data.get("speaker"),
            token_type=token_type,
            parent_start=parent_start,
            parent_end=parent_end,
        )


@dataclass(frozen=True, slots=True)
class AudioManifestEntry:
    """Validated audio utterance manifest entry convertible to Lhotse Cuts/Supervisions."""

    id: str
    audio_path: str
    duration_s: float
    text: str
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ
    split: str = "train"
    dataset: str | None = None
    language: str | None = None
    speakers: tuple[str, ...] = ()
    words: tuple[WordSpan, ...] = ()
    speech_start_s: float | None = None
    speech_end_s: float | None = None
    parent_id: str | None = None
    parent_start_s: float | None = None
    parent_end_s: float | None = None
    video_id: str | None = None
    channel: str | None = None
    audio_offset_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    _validate_on_init: InitVar[bool] = True

    def __post_init__(self, _validate_on_init: bool) -> None:
        if _validate_on_init:
            self.validate()

    def validate(
        self,
        *,
        allowed_root: Path | None = None,
        timestamp_tolerance_s: float = DEFAULT_TIMESTAMP_TOLERANCE_S,
        overlap_tolerance_s: float = 0.0,
    ) -> None:
        """Validate all schema, timestamp monotonicity, and path safety invariants."""
        _validate_utf8_text(self.id, "id")
        validate_safe_audio_path(self.audio_path, allowed_root=allowed_root)

        if not _is_finite_number(self.duration_s) or self.duration_s <= 0.0:
            raise ManifestValidationError(
                f"Field 'duration_s' must be a finite number > 0, got {self.duration_s!r}."
            )
        if not _is_finite_number(self.audio_offset_s) or self.audio_offset_s < 0.0:
            raise ManifestValidationError(
                f"Field 'audio_offset_s' must be a finite number >= 0, got {self.audio_offset_s!r}."
            )
        if (
            not isinstance(self.sample_rate_hz, int)
            or isinstance(self.sample_rate_hz, bool)
            or self.sample_rate_hz <= 0
        ):
            raise ManifestValidationError(
                f"Field 'sample_rate_hz' must be a positive integer, got {self.sample_rate_hz!r}."
            )

        _validate_utf8_text(self.text, "text")
        _validate_utf8_text(self.split, "split")

        if self.dataset is not None:
            _validate_utf8_text(self.dataset, "dataset")
        if self.language is not None:
            _validate_utf8_text(self.language, "language")
        if self.parent_id is not None:
            _validate_utf8_text(self.parent_id, "parent_id")
        if self.video_id is not None:
            _validate_utf8_text(self.video_id, "video_id")
        if self.channel is not None:
            _validate_utf8_text(self.channel, "channel")

        for spk in self.speakers:
            _validate_utf8_text(spk, "speakers[]")

        if not _is_finite_number(timestamp_tolerance_s) or timestamp_tolerance_s < 0.0:
            raise ManifestValidationError("timestamp_tolerance_s must be finite and >= 0.")
        if not _is_finite_number(overlap_tolerance_s) or overlap_tolerance_s < 0.0:
            raise ManifestValidationError("overlap_tolerance_s must be finite and >= 0.")

        upper_bound = self.duration_s + timestamp_tolerance_s

        if self.speech_start_s is not None and (
            not _is_finite_number(self.speech_start_s)
            or self.speech_start_s < 0.0
            or self.speech_start_s > upper_bound
        ):
            raise ManifestValidationError(
                f"speech_start_s ({self.speech_start_s}) out of bounds [0, {upper_bound}]."
            )
        if self.speech_end_s is not None and (
            not _is_finite_number(self.speech_end_s)
            or self.speech_end_s < 0.0
            or self.speech_end_s > upper_bound
        ):
            raise ManifestValidationError(
                f"speech_end_s ({self.speech_end_s}) out of bounds [0, {upper_bound}]."
            )
        if (
            self.speech_start_s is not None
            and self.speech_end_s is not None
            and self.speech_start_s > self.speech_end_s
        ):
            raise ManifestValidationError(
                f"speech_start_s ({self.speech_start_s}) must be <= speech_end_s "
                f"({self.speech_end_s})."
            )

        if self.parent_start_s is not None and (
            not _is_finite_number(self.parent_start_s) or self.parent_start_s < 0.0
        ):
            raise ManifestValidationError("parent_start_s must be finite and >= 0.")
        if self.parent_end_s is not None and (
            not _is_finite_number(self.parent_end_s) or self.parent_end_s < 0.0
        ):
            raise ManifestValidationError("parent_end_s must be finite and >= 0.")
        if (
            self.parent_start_s is not None
            and self.parent_end_s is not None
            and self.parent_start_s > self.parent_end_s
        ):
            raise ManifestValidationError("parent_start_s must be <= parent_end_s.")

        prev_word: WordSpan | None = None
        for idx, word in enumerate(self.words):
            if not isinstance(word, WordSpan):
                raise ManifestValidationError(f"words[{idx}] must be a WordSpan instance.")
            word.validate()
            if word.end > upper_bound:
                raise ManifestValidationError(
                    f"words[{idx}].end ({word.end}) exceeds duration_s + tolerance ({upper_bound})."
                )
            if prev_word is not None:
                if word.start < prev_word.start:
                    raise ManifestValidationError(
                        f"words[{idx}].start ({word.start}) is not monotonic relative to "
                        f"words[{idx - 1}].start ({prev_word.start})."
                    )
                if word.start < prev_word.end - overlap_tolerance_s:
                    raise ManifestValidationError(
                        f"words[{idx}].start ({word.start}) overlaps previous word end "
                        f"({prev_word.end}) beyond tolerance ({overlap_tolerance_s})."
                    )
            prev_word = word

    def to_dict(self) -> dict[str, Any]:
        """Serialize manifest entry to a deterministic JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "id": self.id,
            "audio_path": self.audio_path,
            "duration_s": float(self.duration_s),
            "sample_rate_hz": self.sample_rate_hz,
            "text": self.text,
            "split": self.split,
        }
        if self.audio_offset_s != 0.0:
            out["audio_offset_s"] = float(self.audio_offset_s)
        if self.dataset is not None:
            out["dataset"] = self.dataset
        if self.language is not None:
            out["language"] = self.language
        if self.speakers:
            out["speakers"] = list(self.speakers)
        if self.words:
            out["words"] = [w.to_dict() for w in self.words]
        if self.speech_start_s is not None:
            out["speech_start_s"] = float(self.speech_start_s)
        if self.speech_end_s is not None:
            out["speech_end_s"] = float(self.speech_end_s)
        if self.parent_id is not None:
            out["parent_id"] = self.parent_id
        if self.parent_start_s is not None:
            out["parent_start_s"] = float(self.parent_start_s)
        if self.parent_end_s is not None:
            out["parent_end_s"] = float(self.parent_end_s)
        if self.video_id is not None:
            out["video_id"] = self.video_id
        if self.channel is not None:
            out["channel"] = self.channel
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        allowed_root: Path | None = None,
        timestamp_tolerance_s: float = DEFAULT_TIMESTAMP_TOLERANCE_S,
        overlap_tolerance_s: float = 0.0,
    ) -> AudioManifestEntry:
        """Deserialize and validate an ``AudioManifestEntry`` from a mapping."""
        if not isinstance(data, Mapping):
            raise ManifestValidationError("Manifest entry must be a JSON object.")

        duration_raw = data.get("duration_s", data.get("duration"))
        if not _is_finite_number(duration_raw):
            raise ManifestValidationError("Manifest entry requires finite numeric 'duration_s'.")

        offset_raw = data.get("audio_offset_s", 0.0)
        if not _is_finite_number(offset_raw):
            raise ManifestValidationError("Field 'audio_offset_s' must be a finite number.")

        sr_raw = data.get("sample_rate_hz", DEFAULT_SAMPLE_RATE_HZ)
        if not isinstance(sr_raw, int) or isinstance(sr_raw, bool):
            raise ManifestValidationError("Field 'sample_rate_hz' must be an integer.")

        speakers_raw = data.get("speakers", ())
        if not isinstance(speakers_raw, (list, tuple)):
            raise ManifestValidationError("Field 'speakers' must be a list of strings.")
        speakers_list: list[str] = []
        for idx, spk in enumerate(speakers_raw):
            if not isinstance(spk, str):
                raise ManifestValidationError(
                    f"Field 'speakers[{idx}]' must be a string, got {type(spk).__name__}."
                )
            speakers_list.append(spk)
        speakers = tuple(speakers_list)

        words_raw = data.get("words", ())
        if not isinstance(words_raw, (list, tuple)):
            raise ManifestValidationError("Field 'words' must be a list of word span objects.")
        words = tuple(WordSpan.from_dict(w) for w in words_raw)

        meta_raw = data.get("metadata", {})
        if not isinstance(meta_raw, Mapping):
            raise ManifestValidationError("Field 'metadata' must be a JSON object.")

        def _opt_float(key: str, alt_key: str | None = None) -> float | None:
            val = data.get(key)
            if val is None and alt_key is not None:
                val = data.get(alt_key)
            if val is None:
                return None
            if not _is_finite_number(val):
                raise ManifestValidationError(f"Field '{key}' must be a finite number.")
            return float(val)

        # Defer validation until after construction so caller-supplied tolerances apply.
        entry = cls(
            id=data.get("id", ""),
            audio_path=data.get("audio_path", ""),
            duration_s=float(duration_raw),
            text=data.get("text", ""),
            sample_rate_hz=sr_raw,
            split=data.get("split", "train"),
            dataset=data.get("dataset"),
            language=data.get("language"),
            speakers=speakers,
            words=words,
            speech_start_s=_opt_float("speech_start_s", "speech_start"),
            speech_end_s=_opt_float("speech_end_s", "speech_end"),
            parent_id=data.get("parent_id"),
            parent_start_s=_opt_float("parent_start_s", "parent_start"),
            parent_end_s=_opt_float("parent_end_s", "parent_end"),
            video_id=data.get("video_id"),
            channel=data.get("channel"),
            audio_offset_s=float(offset_raw),
            metadata=dict(meta_raw),
            _validate_on_init=False,
        )
        entry.validate(
            allowed_root=allowed_root,
            timestamp_tolerance_s=timestamp_tolerance_s,
            overlap_tolerance_s=overlap_tolerance_s,
        )
        return entry

    def to_lhotse_supervision_dict(self) -> dict[str, Any]:
        """Convert entry metadata into a Lhotse ``SupervisionSegment`` dictionary."""
        custom: dict[str, Any] = {
            "split": self.split,
        }
        if self.dataset is not None:
            custom["dataset"] = self.dataset
        if self.speakers:
            custom["speakers"] = list(self.speakers)
        if self.words:
            custom["words"] = [w.to_dict() for w in self.words]
        if self.parent_id is not None:
            custom["parent_id"] = self.parent_id
        if self.parent_start_s is not None:
            custom["parent_start_s"] = self.parent_start_s
        if self.parent_end_s is not None:
            custom["parent_end_s"] = self.parent_end_s
        if self.video_id is not None:
            custom["video_id"] = self.video_id
        if self.channel is not None:
            custom["channel"] = self.channel
        if self.metadata:
            custom["metadata"] = dict(self.metadata)

        return {
            "id": self.id,
            "recording_id": self.parent_id or self.id,
            "start": 0.0,
            "duration": float(self.duration_s),
            "channel": 0,
            "text": self.text,
            "language": self.language,
            "speaker": self.speakers[0] if self.speakers else None,
            "custom": custom,
        }

    def to_lhotse_cut_dict(self) -> dict[str, Any]:
        """Convert entry metadata into a Lhotse ``MonoCut`` JSON dictionary."""
        recording_duration_s = float(self.audio_offset_s + self.duration_s)
        num_samples = max(1, round(recording_duration_s * self.sample_rate_hz))
        recording_id = self.parent_id or self.id
        return {
            "id": self.id,
            "start": float(self.audio_offset_s),
            "duration": float(self.duration_s),
            "channel": 0,
            "type": "MonoCut",
            "recording": {
                "id": recording_id,
                "sources": [
                    {
                        "type": "file",
                        "channels": [0],
                        "source": self.audio_path,
                    }
                ],
                "sampling_rate": self.sample_rate_hz,
                "num_samples": num_samples,
                "duration": recording_duration_s,
                "channel_ids": [0],
            },
            "supervisions": [self.to_lhotse_supervision_dict()],
            "custom": {
                "split": self.split,
                "dataset": self.dataset,
            },
        }


def read_manifest_jsonl(
    path: Path | str,
    *,
    allowed_root: Path | None = None,
    max_line_bytes: int = MAX_MANIFEST_LINE_BYTES,
    timestamp_tolerance_s: float = DEFAULT_TIMESTAMP_TOLERANCE_S,
    overlap_tolerance_s: float = 0.0,
) -> Iterator[AudioManifestEntry]:
    """Stream-read and validate ``AudioManifestEntry`` objects from a UTF-8 JSONL file.

    Enforces a strict per-line byte limit before UTF-8 decoding or JSON parsing to prevent
    denial-of-service via unbounded single lines.
    """
    if max_line_bytes <= 0:
        raise ValueError("max_line_bytes must be positive.")

    manifest_path = Path(path)
    with manifest_path.open("rb") as fh:
        line_no = 0
        while True:
            raw_line = fh.readline(max_line_bytes + 1)
            if not raw_line:
                break
            line_no += 1
            if len(raw_line) > max_line_bytes:
                raise ManifestValidationError(
                    f"Line {line_no} in {manifest_path} exceeds max_line_bytes ({max_line_bytes})."
                )
            if not raw_line.strip():
                continue
            try:
                decoded = raw_line.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise ManifestValidationError(
                    f"Line {line_no} in {manifest_path} is not valid UTF-8."
                ) from exc
            try:
                parsed = json.loads(decoded)
            except json.JSONDecodeError as exc:
                raise ManifestValidationError(
                    f"Line {line_no} in {manifest_path} is not valid JSON: {exc}"
                ) from exc
            yield AudioManifestEntry.from_dict(
                parsed,
                allowed_root=allowed_root,
                timestamp_tolerance_s=timestamp_tolerance_s,
                overlap_tolerance_s=overlap_tolerance_s,
            )


def write_manifest_jsonl(
    entries: Iterable[AudioManifestEntry],
    path: Path | str,
    *,
    allowed_root: Path | None = None,
    timestamp_tolerance_s: float = DEFAULT_TIMESTAMP_TOLERANCE_S,
) -> int:
    """Validate and stream-write manifest entries to deterministic UTF-8 JSONL."""
    manifest_path = Path(path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        for entry in entries:
            entry.validate(
                allowed_root=allowed_root,
                timestamp_tolerance_s=timestamp_tolerance_s,
            )
            line = json.dumps(entry.to_dict(), ensure_ascii=False, sort_keys=True)
            fh.write(line)
            fh.write("\n")
            count += 1
    return count
