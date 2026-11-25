"""Risk-coverage curves for selective screening.

Phase 2 implementation per PLAN.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from trustbioeval.types import MetricValue

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


class RiskCoverageCurve:
    """A risk-coverage curve: error as a function of prediction coverage."""

    def __init__(
        self,
        coverages: Sequence[float],
        risks: Sequence[float],
    ) -> None:
        self.coverages = list(coverages)
        self.risks = list(risks)


def risk_coverage_curve(
    errors: NDArray[Any],
    confidences: NDArray[Any],
) -> RiskCoverageCurve:
    """Compute the risk-coverage curve.

    Sorts by confidence descending, then computes cumulative error at each coverage level.

    Phase 2: sort and accumulate.
    """
    raise NotImplementedError("Phase 2: risk_coverage_curve()")


def error_at_coverage(
    curve: RiskCoverageCurve,
    coverage: float,
) -> MetricValue:
    """Return the error at a specific coverage level.

    Phase 2: interpolate or nearest-neighbour lookup.
    """
    raise NotImplementedError("Phase 2: error_at_coverage()")
