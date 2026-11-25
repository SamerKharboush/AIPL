"""Mondrian conformal prediction: class/bin-conditional coverage.

Per ADR-0003 §Decision 2: Mondrian (not marginal) because ADMET classes are imbalanced.
Phase 2 implementation per PLAN.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from numpy.typing import NDArray


class MondrianConformalClassifier:
    """Mondrian conformal classifier for binary endpoints.

    Provides class-conditional coverage guarantees.  Calibrated on a dedicated
    held-out set never used for training or model selection (ADR-0003).
    """

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha

    def fit(
        self,
        calibration_scores: NDArray[Any],
        groups: NDArray[Any],
    ) -> None:
        """Fit the conformal calibrator on calibration scores and class labels.

        Phase 2: store per-class score quantiles.
        """
        raise NotImplementedError("Phase 2: MondrianConformalClassifier.fit()")

    def predict_set(
        self,
        scores: NDArray[Any],
        groups: NDArray[Any],
    ) -> list[set[int]]:
        """Predict conformal sets for each sample.

        Phase 2: compare scores to per-class thresholds.
        """
        raise NotImplementedError("Phase 2: MondrianConformalClassifier.predict_set()")

    def empirical_coverage(
        self,
        predictions: NDArray[Any],
        labels: NDArray[Any],
    ) -> NDArray[Any]:
        """Compute empirical coverage per class.

        Phase 2: fraction of true labels in conformal sets, grouped by class.
        """
        raise NotImplementedError("Phase 2: MondrianConformalClassifier.empirical_coverage()")


class MondrianConformalRegressor:
    """Mondrian conformal regressor for regression endpoints.

    Provides bin-conditional coverage guarantees via nonconformity scores.
    """

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha

    def fit(
        self,
        calibration_scores: NDArray[Any],
        groups: NDArray[Any],
    ) -> None:
        """Fit the conformal calibrator on calibration nonconformity scores and bins.

        Phase 2: store per-bin score quantiles.
        """
        raise NotImplementedError("Phase 2: MondrianConformalRegressor.fit()")

    def predict_interval(
        self,
        predictions: NDArray[Any],
        groups: NDArray[Any],
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Predict conformal intervals (lower, upper) for each sample.

        Phase 2: add/subtract per-bin quantile from point predictions.
        """
        raise NotImplementedError("Phase 2: MondrianConformalRegressor.predict_interval()")

    def empirical_coverage(
        self,
        predictions: NDArray[Any],
        labels: NDArray[Any],
        lower: NDArray[Any],
        upper: NDArray[Any],
    ) -> NDArray[Any]:
        """Compute empirical coverage per bin.

        Phase 2: fraction of true values in intervals, grouped by bin.
        """
        raise NotImplementedError("Phase 2: MondrianConformalRegressor.empirical_coverage()")
