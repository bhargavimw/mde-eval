"""Model registry: maps registry names to wrapper classes and config entries.

Disabled entries remain registered but are not instantiated.
"""

from __future__ import annotations

from typing import Any

from .base import DepthModel

_REGISTRY: dict[str, type[DepthModel]] = {}


def register(name: str) -> Any:
    """Decorator to register a model wrapper class under ``name``."""

    def deco(cls: type[DepthModel]) -> type[DepthModel]:
        _REGISTRY[name] = cls
        return cls

    return deco


def get(name: str) -> type[DepthModel]:
    """Return the registered wrapper class for ``name``."""
    if name not in _REGISTRY:
        raise KeyError(f"Model '{name}' not registered. Available: {list(_REGISTRY)}")
    return _REGISTRY[name]


def list_models() -> list[str]:
    """Return all registered model names."""
    return sorted(_REGISTRY.keys())


__all__ = ["register", "get", "list_models"]
