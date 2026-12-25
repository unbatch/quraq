"""Quraq — Trilingual KK/RU/EN Code-Switching Speech-to-Text by Unbatch."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from quraq import data, export, native, orthography, release, serve_bridge, training
    from quraq import eval as evaluation

__version__ = "1.0.1"

_LAZY_SUBMODULES: dict[str, str] = {
    "data": "quraq.data",
    "evaluation": "quraq.eval",
    "export": "quraq.export",
    "native": "quraq.native",
    "orthography": "quraq.orthography",
    "release": "quraq.release",
    "serve_bridge": "quraq.serve_bridge",
    "training": "quraq.training",
}

__all__ = [
    "__version__",
    "data",
    "evaluation",
    "export",
    "native",
    "orthography",
    "release",
    "serve_bridge",
    "training",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_SUBMODULES.get(name)
    if target is not None:
        module = importlib.import_module(target)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
