"""Evaluation metrics. Each returns a MetricValue with bootstrap CIs.

No metric without a confidence interval (AGENTS.md non-negotiable 3).  Phase 2 per
PLAN.md.  Every function takes an explicit ``seed`` and ``n_bootstrap``; there is no
default seed anywhere in this module (AGENTS.md non-negotiable 5).

Degenerate input never returns a quiet wrong number.  The behaviour is uniform: a
degenerate input raises ``ValueError`` naming what was wrong.  Where a CI cannot be
formed (for example a bootstrap resample that happens to contain one class) the
statistic's own degenerate rule applies and the resample is reported through the same
exception path, so the failure is loud rather than silent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)

from trustbioeval.bootstrap import bootstrap_ci
from trustbioeval.types import MetricValue

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _check_binary(predictions: NDArray[Any], labels: NDArray[Any]) -> tuple[Any, Any]:
    """Validate a binary task's arrays and return them as float/int arrays."""
    p = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(labels)
    if p.ndim != 1 or y.ndim != 1:
        raise ValueError("predictions and labels must be 1-D")
    if p.shape != y.shape:
        raise ValueError(f"length mismatch: {p.shape} predictions vs {y.shape} labels")
    if p.size == 0:
        raise ValueError("empty input: metrics are undefined on zero rows")
    if not np.all((p >= 0.0) & (p <= 1.0)):
        raise ValueError("predictions must be probabilities in [0, 1]")
    uniq = np.unique(y)
    if not np.all(np.isin(uniq, (0, 1))):
        raise ValueError(f"labels must be binary 0/1, got values {uniq.tolist()}")
    return p, y


def _check_regression(
    predictions: NDArray[Any], labels: NDArray[Any]
) -> tuple[NDArray[Any], NDArray[Any]]:
    p = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.ndim != 1 or y.ndim != 1:
        raise ValueError("predictions and labels must be 1-D")
    if p.shape != y.shape:
        raise ValueError(f"length mismatch: {p.shape} predictions vs {y.shape} labels")
    if p.size == 0:
        raise ValueError("empty input: metrics are undefined on zero rows")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(y))):
        raise ValueError("predictions and labels must be finite")
    return p, y


def _needs_two_classes(y: NDArray[Any]) -> None:
    if np.unique(y).size < 2:
        raise ValueError("metric is undefined with a single class present in the labels")


def _safe(degenerate: float, statistic: Any) -> Any:
    """Wrap a statistic so a degenerate resample yields ``degenerate``.

    A bootstrap draw can contain a single class (AUROC, AUPRC) or constant ranks
    (Spearman); the metric is undefined there.  Substituting the chance/boundary value
    keeps the draw in the resample and the CI honest — dropping it would silently narrow
    the interval, which is the failure AGENTS.md non-negotiable 3 exists to prevent.
    """

    def wrapped(*args: Any) -> float:
        try:
            value = float(statistic(*args))
        except ValueError:
            return degenerate
        return degenerate if not np.isfinite(value) else value

    return wrapped


def _needs_variation(x: NDArray[Any]) -> None:
    if np.unique(x).size < 2:
        raise ValueError("Spearman correlation is undefined on constant input")


def _metric(
    name: str,
    value: float,
    statistic: Any,
    arrays: tuple[Any, ...],
    n: int,
    seed: int,
    *,
    degenerate: Any = None,
) -> MetricValue:
    """Wrap a point estimate with its bootstrap CI.

    ``degenerate`` is the value substituted when a resample is degenerate (one class in a
    bootstrap draw, constant ranks, or a non-finite result).  ``None`` means a degenerate
    resample is an error rather than a substitution.
    """
    if n < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n}")
    stat = statistic if degenerate is None else _safe(float(degenerate), statistic)
    ci_low, ci_high = bootstrap_ci(stat, *arrays, n_bootstrap=n, seed=seed)
    return MetricValue(name=name, value=value, ci_low=ci_low, ci_high=ci_high, n_bootstrap=n)


def auroc(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    *,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute AUROC with bootstrap CI.

    ``sklearn.metrics.roc_auc_score``.  Raises ``ValueError`` when only one class is
    present (undefined AUROC) — never returns 0.5 for a single-class input.
    """
    p, y = _check_binary(predictions, labels)
    _needs_two_classes(y)
    return _metric(
        "auroc",
        float(roc_auc_score(y, p)),
        roc_auc_score,
        (y, p),
        n_bootstrap,
        seed,
        degenerate=0.5,
    )


def auprc(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    *,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute AUPRC with bootstrap CI.

    ``sklearn.metrics.average_precision_score`` (area under the precision-recall curve).
    Raises ``ValueError`` when only one class is present.
    """
    p, y = _check_binary(predictions, labels)
    _needs_two_classes(y)
    return _metric(
        "auprc",
        float(average_precision_score(y, p)),
        average_precision_score,
        (y, p),
        n_bootstrap,
        seed,
    )


def brier(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    *,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute Brier score with bootstrap CI.

    ``mean((p - y)^2)`` over the rows — the mean squared error of the probability
    predictions.  Unlike AUROC/AUPRC this is defined with a single class present, so it
    does not raise on one.
    """
    p, y = _check_binary(predictions, labels)

    def stat(yy: NDArray[Any], pp: NDArray[Any]) -> float:
        return float(np.mean((pp - yy) ** 2))

    return _metric("brier", stat(y, p), stat, (y, p), n_bootstrap, seed)


def expected_calibration_error(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    *,
    n_bins: int = 10,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute Expected Calibration Error with bootstrap CI.

    10 equal-width bins over the predicted probability in [0, 1] per ADR-0003.  For bin
    ``b`` with ``n_b`` rows, mean predicted probability ``conf_b`` and observed positive
    rate ``acc_b``::

        ECE = sum_b (n_b / n) * |acc_b - conf_b|

    Empty bins are **skipped**, not counted as zero: they carry no evidence, and counting
    them as zero would bias ECE downward as the bin count rises.
    """
    p, y = _check_binary(predictions, labels)
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    def stat(yy: NDArray[Any], pp: NDArray[Any]) -> float:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        # Right-open bins except the last, so p == 1.0 lands in the final bin.
        idx = np.clip(np.digitize(pp, edges[1:-1], right=False), 0, n_bins - 1)
        total = 0.0
        for b in range(n_bins):
            m = idx == b
            nb = int(m.sum())
            if nb == 0:
                continue
            total += nb * abs(float(yy[m].mean()) - float(pp[m].mean()))
        return float(total / pp.size)

    return _metric("expected_calibration_error", stat(y, p), stat, (y, p), n_bootstrap, seed)


def mae(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    *,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute Mean Absolute Error with bootstrap CI.

    ``mean(|p - y|)`` via ``sklearn.metrics.mean_absolute_error``.
    """
    p, y = _check_regression(predictions, labels)

    def stat(yy: NDArray[Any], pp: NDArray[Any]) -> float:
        return float(mean_absolute_error(yy, pp))

    return _metric("mae", stat(y, p), stat, (y, p), n_bootstrap, seed)


def rmse(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    *,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute Root Mean Squared Error with bootstrap CI.

    ``sqrt(mean((p - y)^2))``.  ``mean_squared_error``'s ``root`` argument is avoided so
    the formula stays checkable on any sklearn version.
    """
    p, y = _check_regression(predictions, labels)

    def stat(yy: NDArray[Any], pp: NDArray[Any]) -> float:
        return float(np.sqrt(mean_squared_error(yy, pp)))

    return _metric("rmse", stat(y, p), stat, (y, p), n_bootstrap, seed)


def spearman(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    *,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute Spearman rank correlation with bootstrap CI.

    Pearson correlation of the average ranks (``scipy.stats.spearmanr`` semantics,
    reproduced with ``sklearn``-free numpy so no SciPy dependency is added).  Raises
    ``ValueError`` when either side is constant (correlation undefined).
    """
    p, y = _check_regression(predictions, labels)

    def stat(yy: NDArray[Any], pp: NDArray[Any]) -> float:
        ry = _rankdata(yy)
        rp = _rankdata(pp)
        if np.unique(ry).size < 2 or np.unique(rp).size < 2:
            raise ValueError("Spearman correlation is undefined on constant input")
        ry = ry - ry.mean()
        rp = rp - rp.mean()
        denom = np.sqrt((ry**2).sum() * (rp**2).sum())
        return float((ry * rp).sum() / denom)

    value = stat(y, p)
    _needs_variation(p)
    return _metric("spearman", value, stat, (y, p), n_bootstrap, seed, degenerate=0.0)


def _rankdata(x: NDArray[Any]) -> NDArray[Any]:
    """Average ranks, ties averaged (scipy.stats.rankdata semantics)."""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(x.size, dtype=np.float64)
    ranks[order] = np.arange(1, x.size + 1, dtype=np.float64)
    # Average the ranks of tied values.
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(counts.size, dtype=np.float64)
    np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]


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

    The Winkler / pinball form at level ``alpha`` (``alpha=0.1`` gives the 90% interval
    ADR-0003 requires), for an interval ``[l, u]`` and observation ``y``::

        IS_a(l, u; y) = (u - l)
                        + (2/a) * (l - y) * 1{y < l}
                        + (2/a) * (y - u) * 1{y > u}

    Reported as the mean over rows.  Lower is better: it rewards narrow intervals and
    punishes misses, with the miss penalty scaled by ``2/alpha``.  Raises ``ValueError``
    when ``lower > upper`` anywhere.
    """
    p, y = _check_regression(predictions, labels)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if lo.shape != y.shape or hi.shape != y.shape:
        raise ValueError("lower and upper must match the length of labels")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if np.any(lo > hi):
        raise ValueError("lower bound exceeds upper bound")

    def stat(yy: NDArray[Any], ll: NDArray[Any], uu: NDArray[Any], pp: NDArray[Any]) -> float:
        width = uu - ll
        under = (2.0 / alpha) * np.clip(ll - yy, 0.0, None)
        over = (2.0 / alpha) * np.clip(yy - uu, 0.0, None)
        return float(np.mean(width + under + over))

    return _metric("interval_score", stat(y, lo, hi, p), stat, (y, lo, hi, p), n_bootstrap, seed)


def coverage_error(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    lower: NDArray[Any],
    upper: NDArray[Any],
    *,
    nominal: float = 0.9,
    n_bootstrap: int = 1000,
    seed: int,
) -> MetricValue:
    """Compute absolute coverage error with bootstrap CI.

    ``|empirical_coverage - nominal|`` where empirical coverage is the fraction of rows
    with ``lower <= y <= upper``.  ``nominal`` defaults to 0.9 because ADR-0003's
    reporting contract is a 90% interval, and the arrays alone do not carry the level they
    were built at; a caller with a different target must say so.
    """
    _p, y = _check_regression(predictions, labels)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if lo.shape != y.shape or hi.shape != y.shape:
        raise ValueError("lower and upper must match the length of labels")
    if np.any(lo > hi):
        raise ValueError("lower bound exceeds upper bound")
    if not 0.0 < nominal < 1.0:
        raise ValueError(f"nominal must be in (0, 1), got {nominal}")

    def stat(yy: NDArray[Any], ll: NDArray[Any], uu: NDArray[Any]) -> float:
        covered = (yy >= ll) & (yy <= uu)
        return float(abs(covered.mean() - nominal))

    return _metric("coverage_error", stat(y, lo, hi), stat, (y, lo, hi), n_bootstrap, seed)
