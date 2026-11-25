"""Risk-coverage curves for selective screening.

Phase 2 per PLAN.md.  SPEC.md §5 makes this a user-facing product feature: a chemist
picks a coverage and sees the error they are accepting.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from trustbioeval.bootstrap import bootstrap_ci
from trustbioeval.types import MetricValue

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


class RiskCoverageCurve:
    """A risk-coverage curve: error as a function of prediction coverage.

    Holds the arrays a caller needs to plot it: ``coverages`` ascending from 0.0 to 1.0
    and the matching ``risks``.  ``coverages[0] == 0.0`` with ``risks[0] == 0.0`` (nothing
    predicted, no error) and ``coverages[-1] == 1.0`` with ``risks[-1]`` equal to the
    error over the whole set.
    """

    def __init__(
        self,
        coverages: Sequence[float],
        risks: Sequence[float],
    ) -> None:
        if len(coverages) != len(risks):
            raise ValueError("coverages and risks must have the same length")
        self.coverages = list(coverages)
        self.risks = list(risks)


def risk_coverage_curve(
    errors: NDArray[Any],
    confidences: NDArray[Any],
) -> RiskCoverageCurve:
    """Compute the risk-coverage curve.

    Sorts by confidence descending, then computes cumulative error at each coverage level.
    Ties in confidence are broken by original row order, so the curve is deterministic.

    Coverage 0 is defined as risk 0.0 (nothing predicted, nothing wrong) and coverage 1 as
    the mean error over every row; both anchors are always present so the curve can be
    plotted and interpolated without special cases.
    """
    e = np.asarray(errors, dtype=np.float64)
    c = np.asarray(confidences, dtype=np.float64)
    if e.ndim != 1 or c.ndim != 1:
        raise ValueError("errors and confidences must be 1-D")
    if e.shape != c.shape:
        raise ValueError(f"length mismatch: {e.shape} errors vs {c.shape} confidences")
    if e.size == 0:
        raise ValueError("cannot build a risk-coverage curve on zero rows")

    order = np.argsort(-c, kind="stable")
    e_sorted = e[order]
    cumulative = np.cumsum(e_sorted) / np.arange(1, e.size + 1)

    # Coverage 0 is the empty prediction set (risk 0); coverage i/n is the cumulative
    # error over the i most-confident rows.
    coverages = [0.0, *(i / e.size for i in range(1, e.size + 1))]
    risks = [0.0, *cumulative.tolist()]
    return RiskCoverageCurve(coverages=coverages, risks=risks)


def error_at_coverage(
    curve: RiskCoverageCurve,
    coverage: float,
    *,
    errors: NDArray[Any] | None = None,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Return the error at a specific coverage level, with a bootstrap CI.

    Linear interpolation between the two bracketing points of the curve; outside
    ``[0, 1]`` raises ``ValueError``.

    A CI needs the per-row data, which the curve deliberately does not retain (it holds
    only what a caller plots).  Pass ``errors`` — the same per-row error array the curve
    was built from — to get a real bootstrap CI: rows are resampled, the curve is rebuilt
    from the resampled errors and the caller's confidences, and the interpolated error is
    recomputed.  Omitting ``errors`` raises ``ValueError``: a metric without a CI must be
    unrepresentable (AGENTS.md non-negotiable 3), not defaulted.
    """
    if not 0.0 <= coverage <= 1.0:
        raise ValueError(f"coverage must be in [0, 1], got {coverage}")
    cov: NDArray[Any] = np.asarray(curve.coverages, dtype=np.float64)
    risk: NDArray[Any] = np.asarray(curve.risks, dtype=np.float64)
    if cov.shape != risk.shape:
        raise ValueError("curve coverages and risks must have the same length")
    value = float(np.interp(coverage, cov, risk))

    if errors is None:
        raise ValueError(
            "error_at_coverage needs the per-row errors to bootstrap a CI; "
            "pass errors=... (AGENTS.md non-negotiable 3: no metric without a CI)"
        )
    e = np.asarray(errors, dtype=np.float64)
    if e.ndim != 1:
        raise ValueError("errors must be 1-D")
    if e.size != cov.size - 1:
        raise ValueError(
            f"errors has {e.size} rows but the curve covers {cov.size - 1}; "
            "pass the same per-row errors used to build the curve"
        )

    def stat(resampled: NDArray[Any]) -> float:
        cumulative = np.cumsum(resampled) / np.arange(1, resampled.size + 1)
        c = np.concatenate(([0.0], np.arange(1, resampled.size + 1) / resampled.size))
        return float(np.interp(coverage, c, np.concatenate(([0.0], cumulative))))

    ci_low, ci_high = bootstrap_ci(stat, e, n_bootstrap=n_bootstrap, seed=seed)
    return MetricValue(
        name="error_at_coverage",
        value=value,
        ci_low=ci_low,
        ci_high=ci_high,
        n_bootstrap=n_bootstrap,
    )
