"""Risk-coverage curves for selective screening.

Phase 2.  SPEC.md §5 makes this a user-facing product feature: a chemist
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


def confidence_from_uncertainty(uncertainty: NDArray[Any]) -> NDArray[Any]:
    """Turn an uncertainty (bigger = worse) into a confidence (bigger = better).

    ``risk_coverage_curve`` sorts by confidence *descending*, so handing it an
    uncertainty inverts the curve silently: it then reports the error of the rows the
    model was least sure about and calls that the error at the highest coverage.  The
    number stays plausible, which is what makes the mistake expensive -- it was shipped
    in ``admet_campaign.runner`` while ``admet_api.screening`` converted correctly, so
    the campaign and the product disagreed about what confidence meant.

    ``1 / (1 + u)`` is order-reversing for ``u >= 0``, which is all the curve needs;
    negative uncertainties are clamped to 0 rather than allowed to flip the ordering
    back.
    """
    u = np.asarray(uncertainty, dtype=np.float64)
    return 1.0 / (1.0 + np.maximum(u, 0.0))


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
    confidences: NDArray[Any] | None = None,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Return the error at a specific coverage level, with a bootstrap CI.

    Linear interpolation between the two bracketing points of the curve; outside
    ``[0, 1]`` raises ``ValueError``.

    A CI needs the per-row data, which the curve deliberately does not retain (it holds
    only what a caller plots).  Pass ``errors`` and ``confidences`` — the same two arrays
    the curve was built from — to get a real bootstrap CI: rows are resampled *in pairs*,
    the curve is rebuilt from the resampled errors ranked by the resampled confidences,
    and the interpolated error is recomputed.  Omitting either raises ``ValueError``: a
    metric without a CI must be unrepresentable (docs/SPEC.md non-negotiable 3), not
    defaulted.

    Resampling the errors alone is wrong and was the original defect here.  Dropping the
    confidences breaks the pairing, so the statistic becomes the mean error of a random
    60% of rows -- the overall error rate -- rather than the error over the rows the
    model was most confident about.  The interval then brackets a different quantity
    than the point estimate, which is visible as a CI that does not contain its own
    value.
    """
    if not 0.0 <= coverage <= 1.0:
        raise ValueError(f"coverage must be in [0, 1], got {coverage}")
    cov: NDArray[Any] = np.asarray(curve.coverages, dtype=np.float64)
    risk: NDArray[Any] = np.asarray(curve.risks, dtype=np.float64)
    if cov.shape != risk.shape:
        raise ValueError("curve coverages and risks must have the same length")
    value = float(np.interp(coverage, cov, risk))

    if errors is None or confidences is None:
        raise ValueError(
            "error_at_coverage needs the per-row errors and confidences to bootstrap a "
            "CI; pass errors=... and confidences=... (docs/SPEC.md non-negotiable 3: no "
            "metric without a CI)"
        )
    e = np.asarray(errors, dtype=np.float64)
    c_in = np.asarray(confidences, dtype=np.float64)
    if e.ndim != 1:
        raise ValueError("errors must be 1-D")
    if e.shape != c_in.shape:
        raise ValueError(
            f"length mismatch: {e.shape} errors vs {c_in.shape} confidences; "
            "pass the same pair used to build the curve"
        )
    if e.size != cov.size - 1:
        raise ValueError(
            f"errors has {e.size} rows but the curve covers {cov.size - 1}; "
            "pass the same per-row errors used to build the curve"
        )

    def stat(resampled_errors: NDArray[Any], resampled_conf: NDArray[Any]) -> float:
        # Rank the resampled rows the way the curve does, so the statistic stays "error
        # over the most confident rows" rather than "error over an arbitrary subset".
        order = np.argsort(-resampled_conf, kind="stable")
        ranked = resampled_errors[order]
        cumulative = np.cumsum(ranked) / np.arange(1, ranked.size + 1)
        c = np.concatenate(([0.0], np.arange(1, ranked.size + 1) / ranked.size))
        return float(np.interp(coverage, c, np.concatenate(([0.0], cumulative))))

    ci_low, ci_high = bootstrap_ci(stat, e, c_in, n_bootstrap=n_bootstrap, seed=seed)
    return MetricValue(
        name="error_at_coverage",
        value=value,
        ci_low=ci_low,
        ci_high=ci_high,
        n_bootstrap=n_bootstrap,
    )
