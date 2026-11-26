"""Core types for ADMET prediction models."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


class TaskType(StrEnum):
    """Task type for an endpoint."""

    BINARY = "binary"
    REGRESSION = "regression"


@dataclass(frozen=True)
class Endpoint:
    """An ADMET property to predict.

    Per GLOSSARY.md: one predicted ADMET property with a task type, unit, and primary metric.
    """

    name: str
    task_type: TaskType
    unit: str
    primary_metric: str


@dataclass(frozen=True)
class Prediction:
    """A single prediction with calibrated uncertainty.

    Per docs/SPEC.md non-negotiable 2: every predicted endpoint ships an uncertainty estimate
    and a conformal interval or set with a stated target coverage.
    """

    value: float
    uncertainty: float
    conformal_set: frozenset[int] | None
    conformal_interval: tuple[float, float] | None
    in_domain: bool
    endpoint: str
    model_version: str
