"""Evaluation metrics. Each returns a MetricValue with bootstrap CIs.

No metric without a confidence interval (AGENTS.md non-negotiable 3).
Phase 2 implementation per PLAN.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from trustbioeval.types import MetricValue

if TYPE_CHECKING:
    from numpy.typing import NDArray


def auroc(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    *,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute AUROC with bootstrap CI.

    Phase 2: sklearn roc_auc_score + bootstrap.
    """
    raise NotImplementedError("Phase 2: auroc()")


def auprc(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    *,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute AUPRC with bootstrap CI.

    Phase 2: sklearn average_precision_score + bootstrap.
    """
    raise NotImplementedError("Phase 2: auprc()")


def brier(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    *,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute Brier score with bootstrap CI.

    Phase 2: mean squared error of probability predictions.
    """
    raise NotImplementedError("Phase 2: brier()")


def expected_calibration_error(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    *,
    n_bins: int = 10,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute Expected Calibration Error with bootstrap CI.

    10-bin ECE per ADR-0003.

    Phase 2: bin predictions, compute weighted average gap.
    """
    raise NotImplementedError("Phase 2: expected_calibration_error()")


def mae(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    *,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute Mean Absolute Error with bootstrap CI.

    Phase 2: mean absolute difference.
    """
    raise NotImplementedError("Phase 2: mae()")


def rmse(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    *,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute Root Mean Squared Error with bootstrap CI.

    Phase 2: sqrt of mean squared error.
    """
    raise NotImplementedError("Phase 2: rmse()")


def spearman(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    *,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute Spearman rank correlation with bootstrap CI.

    Phase 2: scipy.stats.spearmanr + bootstrap.
    """
    raise NotImplementedError("Phase 2: spearman()")


def interval_score(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    lower: NDArray[Any],
    upper: NDArray[Any],
    *,
    alpha: float = 0.1,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute the 90% interval score with bootstrap CI.

    Phase 2: standard interval score formula.
    """
    raise NotImplementedError("Phase 2: interval_score()")


def coverage_error(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    lower: NDArray[Any],
    upper: NDArray[Any],
    *,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute absolute coverage error with bootstrap CI.

    Phase 2: |empirical_coverage - nominal_coverage|.
    """
    raise NotImplementedError("Phase 2: coverage_error()")
