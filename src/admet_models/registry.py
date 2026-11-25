"""Simple name -> Predictor-factory registry."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from admet_models.base import Predictor


_registry: dict[str, Callable[..., Predictor]] = {}


def register(name: str, factory: Callable[..., Predictor]) -> None:
    """Register a Predictor factory under a name."""
    _registry[name] = factory


def get(name: str) -> Callable[..., Predictor]:
    """Retrieve a Predictor factory by name.

    Raises KeyError if the name is not registered.
    """
    return _registry[name]


def available() -> list[str]:
    """Return the names of all registered Predictors."""
    return sorted(_registry.keys())
