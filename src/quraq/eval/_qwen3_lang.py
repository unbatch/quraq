"""Shared Qwen3-ASR language normalization and checkpoint allowlist registration helpers.

Zero heavy dependencies (Python standard library only) so both ``quraq.serve_bridge``
and ``quraq.eval.gpu_eval`` can share identical language normalization and upstream
``qwen_asr`` allowlist registration without introducing top-level ML imports.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import sys
import threading
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

logger = logging.getLogger(__name__)

_SUPPORTED_LANGUAGES_LOCK = threading.Lock()

_QWEN3_LANGUAGE_ALIASES: Mapping[str, str] = {
    "kk": "Kazakh",
    "kaz": "Kazakh",
    "kazakh": "Kazakh",
    "kk-kz": "Kazakh",
    "kk_kz": "Kazakh",
    "қазақша": "Kazakh",
    "казахский": "Kazakh",
    "ru": "Russian",
    "rus": "Russian",
    "russian": "Russian",
    "ru-ru": "Russian",
    "ru_ru": "Russian",
    "русский": "Russian",
    "en": "English",
    "eng": "English",
    "english": "English",
    "en-us": "English",
    "en_us": "English",
    "en-gb": "English",
    "en_gb": "English",
    "английский": "English",
}

_QWEN3_AUTO_LID_TAGS: frozenset[str] = frozenset(
    {
        "auto",
        "cs",
        "code-switch",
        "code_switch",
        "codeswitch",
        "mixed",
        "multilingual",
        "kk-ru",
        "kk_ru",
        "ru-kk",
        "ru_kk",
        "kk-en",
        "kk_en",
        "en-kk",
        "en_kk",
        "ru-en",
        "ru_en",
        "en-ru",
        "en_ru",
        "kk-ru-en",
        "kk_ru_en",
    }
)


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def _normalize_qwen3_asr_language(language: str | None) -> str | None:
    """Normalize ISO-639 / BCP-47 / localized language hints to Qwen3-ASR canonical names.

    Returns ``None`` (auto-LID) for ``None``, blank strings, ``"auto"``, and
    code-switching/multilingual tags (e.g. ``"kk-ru"``, ``"kk-ru-en"``, ``"cs"``,
    ``"mixed"``, ``"multilingual"``).
    """
    if language is None:
        return None
    if not isinstance(language, str):
        raise ValueError("language must be a string or None")
    if _has_control_chars(language):
        raise ValueError("language must not contain control characters")
    stripped = language.strip()
    if not stripped:
        return None
    lowered = stripped.lower()
    if lowered in _QWEN3_AUTO_LID_TAGS:
        return None
    alias = _QWEN3_LANGUAGE_ALIASES.get(lowered)
    if alias is not None:
        return alias
    if stripped.isascii() and all(ch.isalpha() or ch in (" ", "-") for ch in stripped):
        return stripped.title()
    return stripped


def _collect_string_items(sources: Sequence[Any]) -> list[str]:
    languages: list[str] = []
    seen: set[str] = set()
    for raw in sources:
        if isinstance(raw, (str, bytes, bytearray, Mapping)) or not isinstance(raw, Iterable):
            continue
        items: Iterable[Any] = (
            sorted(item for item in raw if isinstance(item, str))
            if isinstance(raw, (set, frozenset))
            else raw
        )
        for item in items:
            if not isinstance(item, str):
                continue
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                languages.append(cleaned)
    return languages


def _extract_model_supported_languages(model: Any) -> list[str]:
    """Extract declared ``support_languages`` from a loaded Qwen3-ASR model/checkpoint.

    When a fine-tuned Quraq checkpoint does not declare ``config.support_languages``
    and only stock ``model.get_supported_languages()`` is available, ``"Kazakh"`` is
    included so stock allowlists never exclude Quraq Kazakh decoding.
    """
    config_sources: list[Any] = [
        getattr(getattr(getattr(model, "model", None), "config", None), "support_languages", None),
        getattr(getattr(model, "config", None), "support_languages", None),
    ]
    config_langs = _collect_string_items(config_sources)

    method_sources: list[Any] = []
    get_supported = getattr(model, "get_supported_languages", None)
    if callable(get_supported):
        with contextlib.suppress(Exception):
            method_sources.append(get_supported())
    method_langs = _collect_string_items(method_sources)

    combined: list[str] = []
    seen: set[str] = set()
    for lang in (*config_langs, *method_langs):
        if lang not in seen:
            seen.add(lang)
            combined.append(lang)

    if not config_langs and method_langs and not any(lang.lower() == "kazakh" for lang in combined):
        combined.append("Kazakh")

    return combined


def _update_language_collection(
    container: Any,
    attr_name: str,
    languages: Sequence[str],
    *,
    is_mapping: bool = False,
) -> bool:
    """Update a ``SUPPORTED_LANGUAGES`` collection in-place or by rebinding."""
    supported = container.get(attr_name) if is_mapping else getattr(container, attr_name, None)
    if supported is None:
        return False

    if isinstance(supported, list):
        for lang in languages:
            if lang not in supported:
                supported.append(lang)
        return True
    if isinstance(supported, set):
        supported.update(languages)
        return True
    if isinstance(supported, tuple):
        missing = tuple(lang for lang in languages if lang not in supported)
        if missing:
            updated = supported + missing
            if is_mapping:
                container[attr_name] = updated
            else:
                container.SUPPORTED_LANGUAGES = updated
        return True
    if isinstance(supported, frozenset):
        updated_fs = supported.union(languages)
        if updated_fs != supported:
            if is_mapping:
                container[attr_name] = updated_fs
            else:
                container.SUPPORTED_LANGUAGES = updated_fs
        return True
    return False


def _register_qwen3_asr_supported_languages(languages: Sequence[str]) -> int:
    """Register checkpoint-declared languages into ``qwen_asr``'s global allowlists.

    Thread-safe via ``_SUPPORTED_LANGUAGES_LOCK``. Scans both known ``qwen_asr``
    inference modules and every loaded ``qwen_asr.*`` module in ``sys.modules``
    (plus ``validate_language.__globals__`` if present) so modules that imported
    ``SUPPORTED_LANGUAGES`` by value are also updated.
    """
    if not languages:
        return 0

    with _SUPPORTED_LANGUAGES_LOCK:
        candidate_names: list[str] = [
            "qwen_asr.inference.utils",
            "qwen_asr.inference.qwen3_asr",
            "qwen_asr",
        ]
        for loaded_name in list(sys.modules):
            if (
                loaded_name == "qwen_asr" or loaded_name.startswith("qwen_asr.")
            ) and loaded_name not in candidate_names:
                candidate_names.append(loaded_name)

        updated_targets = 0
        seen_mods: set[int] = set()
        for mod_name in candidate_names:
            mod: Any = sys.modules.get(mod_name)
            if mod is None:
                try:
                    mod = importlib.import_module(mod_name)
                except ImportError as exc:
                    logger.debug(
                        "qwen3_asr_supported_languages_module_skip module=%s error_type=%s",
                        mod_name,
                        type(exc).__name__,
                    )
                    continue
            if mod is None or id(mod) in seen_mods:
                continue
            seen_mods.add(id(mod))

            try:
                if _update_language_collection(mod, "SUPPORTED_LANGUAGES", languages):
                    updated_targets += 1
            except Exception as exc:  # noqa: BLE001 - log instead of swallowing silently
                logger.warning(
                    "qwen3_asr_supported_languages_update_failed module=%s error_type=%s",
                    mod_name,
                    type(exc).__name__,
                )

            validate_fn = getattr(mod, "validate_language", None)
            fn_globals = getattr(validate_fn, "__globals__", None)
            if isinstance(fn_globals, dict) and fn_globals is not getattr(mod, "__dict__", None):
                try:
                    if _update_language_collection(
                        fn_globals, "SUPPORTED_LANGUAGES", languages, is_mapping=True
                    ):
                        updated_targets += 1
                except Exception as exc:  # noqa: BLE001 - log instead of swallowing silently
                    logger.warning(
                        "qwen3_asr_validate_globals_update_failed module=%s error_type=%s",
                        mod_name,
                        type(exc).__name__,
                    )

    if updated_targets == 0:
        logger.warning(
            "qwen3_asr_supported_languages_not_found declared_count=%d",
            len(languages),
        )
    else:
        logger.debug(
            "qwen3_asr_supported_languages_registered targets=%d declared_count=%d",
            updated_targets,
            len(languages),
        )
    return updated_targets


__all__ = [
    "_extract_model_supported_languages",
    "_normalize_qwen3_asr_language",
    "_register_qwen3_asr_supported_languages",
]
