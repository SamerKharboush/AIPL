"""Mondrian conformal prediction: class/bin-conditional coverage.

Per ADR-0003 §Decision 2: Mondrian (not marginal) because ADMET classes are imbalanced.
Phase 2 per PLAN.md.  No chemistry: this module sees scores, groups and labels only.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

# A group with fewer calibration points than this cannot support alpha=0.1 under the
# finite-sample correction; see _conformal_quantile.
_MIN_CALIBRATION_POINTS = 9


def _conformal_quantile(scores: NDArray[Any], alpha: float) -> float:
    """Split-conformal quantile with the finite-sample correction.

    The level is ``ceil((n + 1) * (1 - alpha)) / n``: the ``+1`` is the test point's own
    rank, and taking the ceiling makes the resulting set conservative rather than
    approximate.  Without the ``+1`` the empirical coverage falls below nominal by
    roughly ``1/n``.  This is the difference between a guarantee and an approximation.

    Returns ``+inf`` when the corrected rank exceeds ``n``, which is the correct
    conservative answer (an empty/complete prediction set) but is never reached here
    because :meth:`_group_quantiles` rejects such a group up front.
    """
    n = scores.size
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        return float("inf")
    return float(np.sort(scores)[rank - 1])


def _group_quantiles(
    scores: NDArray[Any], groups: NDArray[Any], alpha: float, what: str
) -> dict[Any, float]:
    """Per-group conformal quantiles, rejecting groups too small for the requested alpha."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups)
    if s.ndim != 1 or g.ndim != 1:
        raise ValueError("scores and groups must be 1-D")
    if s.shape != g.shape:
        raise ValueError(f"length mismatch: {s.shape} scores vs {g.shape} groups")
    if s.size == 0:
        raise ValueError(f"cannot fit conformal {what} on zero calibration points")

    needed = math.ceil((1.0 - alpha) / alpha)
    out: dict[Any, float] = {}
    for group in sorted(set(g.tolist()), key=repr):
        gs = s[g == group]
        if gs.size < needed:
            raise ValueError(
                f"group {group!r} has {gs.size} calibration point(s); alpha={alpha} needs at "
                f"least {needed} per group (finite-sample correction "
                f"ceil((n+1)(1-alpha)) <= n). Pool groups or collect more calibration data."
            )
        out[group] = _conformal_quantile(gs, alpha)
    return out


def _require_fitted(quantiles: dict[Any, float] | None, name: str) -> dict[Any, float]:
    if quantiles is None:
        raise RuntimeError(f"{name} must be fitted before use")
    return quantiles


class MondrianConformalClassifier:
    """Mondrian conformal classifier for binary endpoints.

    Provides class-conditional coverage guarantees.  Calibrated on a dedicated held-out
    set never used for training or model selection (ADR-0003).

    ``scores`` are nonconformity scores where **higher means less conforming** — for a
    binary endpoint the usual choice is ``1 - p_truelabel``.
    """

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self._quantiles: dict[Any, float] | None = None

    def fit(
        self,
        calibration_scores: NDArray[Any],
        groups: NDArray[Any],
    ) -> None:
        """Fit the conformal calibrator on calibration scores and class labels.

        Stores one conformal quantile per class using the finite-sample correction
        ``ceil((n_g + 1)(1 - alpha)) / n_g`` (see :func:`_conformal_quantile`).  A class
        with too few calibration points for the requested ``alpha`` raises ``ValueError``
        naming the class and the minimum; it is never silently pooled.
        """
        self._quantiles = _group_quantiles(calibration_scores, groups, self.alpha, "classifier")

    def predict_set(
        self,
        scores: NDArray[Any],
        candidates: NDArray[Any],
    ) -> list[set[int]]:
        """Predict conformal sets for each sample.

        ``scores`` is ``(n_rows, n_labels)``: ``scores[i, j]`` is the nonconformity of
        assigning row ``i`` to the label in ``candidates[j]``.  ``candidates`` is the
        ordered label list the columns correspond to (e.g. ``[0, 1]`` for a binary
        endpoint); it is required because the column order is the caller's, not ours.

        Row ``i`` gets ``{candidates[j] : scores[i, j] <= q[candidates[j]]}``.  Both the
        empty set and the full set are legitimate conformal outputs and are returned as
        such.
        """
        q = _require_fitted(self._quantiles, "MondrianConformalClassifier")
        s = np.asarray(scores, dtype=np.float64)
        cand = np.asarray(candidates)
        if s.ndim != 2:
            raise ValueError("scores must be 2-D (n_rows, n_labels)")
        if cand.ndim != 1 or cand.size != s.shape[1]:
            raise ValueError("candidates must be 1-D with one entry per score column")
        missing = set(cand.tolist()) - set(q)
        if missing:
            raise ValueError(f"unfitted groups at prediction time: {sorted(missing, key=repr)}")
        return [
            {int(cand[j]) for j in range(s.shape[1]) if s[i, j] <= q[cand[j]]}
            for i in range(s.shape[0])
        ]

    def empirical_coverage(
        self,
        predictions: NDArray[Any],
        labels: NDArray[Any],
    ) -> NDArray[Any]:
        """Compute empirical coverage overall and per class.

        ``predictions`` is a sequence of conformal sets, one per row (the output of
        :meth:`predict_set`).  Returns a ``(1 + n_classes,)`` array: overall coverage
        first, then per-class coverage in sorted class order.  Per-class coverage is the
        whole reason for Mondrian (ADR-0003), so it is never collapsed into the marginal
        number.
        """
        sets = list(predictions)
        y = np.asarray(labels)
        if len(sets) != y.shape[0]:
            raise ValueError("one conformal set per label is required")
        overall = float(np.mean([int(y[i]) in sets[i] for i in range(y.size)]))
        classes = sorted(set(y.tolist()))
        per_class = [
            float(np.mean([int(y[i]) in sets[i] for i in range(y.size) if y[i] == c]))
            for c in classes
        ]
        return np.array([overall, *per_class], dtype=np.float64)


class MondrianConformalRegressor:
    """Mondrian conformal regressor for regression endpoints.

    Provides bin-conditional coverage guarantees via nonconformity scores.  ``scores``
    are absolute residuals ``|y - yhat|`` on the calibration set; the interval is
    ``yhat +/- q[bin]``.
    """

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self._quantiles: dict[Any, float] | None = None

    def fit(
        self,
        calibration_scores: NDArray[Any],
        groups: NDArray[Any],
    ) -> None:
        """Fit the conformal calibrator on calibration nonconformity scores and bins.

        Stores ``q[bin]`` with the same finite-sample correction as the classifier.  A bin
        with too few calibration points raises ``ValueError`` naming the bin.
        """
        self._quantiles = _group_quantiles(calibration_scores, groups, self.alpha, "regressor")

    def predict_interval(
        self,
        predictions: NDArray[Any],
        groups: NDArray[Any],
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Predict conformal intervals (lower, upper) for each sample.

        ``lower = yhat - q[bin]``, ``upper = yhat + q[bin]``.
        """
        q = _require_fitted(self._quantiles, "MondrianConformalRegressor")
        yhat = np.asarray(predictions, dtype=np.float64)
        g = np.asarray(groups)
        if yhat.ndim != 1 or g.ndim != 1 or yhat.shape != g.shape:
            raise ValueError("predictions and groups must be 1-D of equal length")
        missing = set(np.unique(g).tolist()) - set(q)
        if missing:
            raise ValueError(f"unfitted bins at prediction time: {sorted(missing, key=repr)}")
        half = np.array([q[group] for group in g.tolist()], dtype=np.float64)
        return yhat - half, yhat + half

    def empirical_coverage(
        self,
        predictions: NDArray[Any],
        labels: NDArray[Any],
        lower: NDArray[Any],
        upper: NDArray[Any],
    ) -> NDArray[Any]:
        """Compute empirical coverage per bin, plus the overall figure.

        ``predictions`` supplies the bin assignment (one per row).  Returns
        ``(1 + n_bins,)``: overall coverage first, then per-bin coverage in sorted bin
        order.  Per-bin coverage is the Mondrian guarantee (ADR-0003).
        """
        groups = np.asarray(predictions)
        y = np.asarray(labels, dtype=np.float64)
        lo = np.asarray(lower, dtype=np.float64)
        hi = np.asarray(upper, dtype=np.float64)
        if not (y.shape == lo.shape == hi.shape == groups.shape):
            raise ValueError("labels, lower, upper and groups must have equal length")
        covered = (y >= lo) & (y <= hi)
        overall = float(covered.mean())
        bins = sorted(set(groups.tolist()), key=repr)
        per_bin = [float(covered[groups == b].mean()) for b in bins]
        return np.array([overall, *per_bin], dtype=np.float64)
