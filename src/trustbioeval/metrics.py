"""Evaluation metrics. Each returns a MetricValue with bootstrap CIs.

No metric without a confidence interval (AGENTS.md non-negotiable 3).  Phase 2 per
PLAN.md.  Every function takes an explicit ``seed`` and ``n_bootstrap``; there is no
default seed anywhere in this module (AGENTS.md non-negotiable 5).

Degenerate input never returns a quiet wrong number.  The behaviour is uniform: a
degenerate input raises ``ValueError`` naming what was wrong.

A degenerate *bootstrap resample* is different from a degenerate input, and the two are
handled differently on purpose.  The input is guarded up front (``_needs_two_classes``)
and a single-class input raises.  A resample, though, can be single-class purely by
sampling noise — with 2 positives in 12 rows, 52 of 400 resamples were.  Substituting a
value there (the old ``degenerate=0.5``) pinned ``ci_low`` to exactly 0.5, an artefact
of the substitution rather than a property of the data, on exactly the imbalanced
endpoints (dili, herg, most toxicity sets) where it is the normal case.  So an undefined
resample is **discarded and counted**, never scored; the count is reported on the
``MetricValue`` (``n_degenerate``); and if too many resamples are discarded the metric is
**refused** with ``TooManyDegenerateResamplesError`` rather than reported from a
handful of draws.  Nothing is suppressed with a warnings filter: the undefined resamples
are no longer passed to the statistic, so there is nothing left to warn about.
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


def _auroc_stat(yy: NDArray[Any], pp: NDArray[Any]) -> float:
    """AUROC, raising ``ValueError`` on a single-class resample so it is discarded.

    ``roc_auc_score`` itself raises on one class, but only after emitting an
    ``UndefinedMetricWarning``; the guard runs first so nothing is scored and nothing
    warns.
    """
    if np.unique(yy).size < 2:
        raise ValueError("AUROC is undefined with a single class present in the resample")
    return float(roc_auc_score(yy, pp))


def _auprc_stat(yy: NDArray[Any], pp: NDArray[Any]) -> float:
    """AUPRC, raising ``ValueError`` on a single-class resample so it is discarded.

    ``average_precision_score`` does **not** raise on a single-class resample — it warns
    and returns a value (recall set to 1), which is precisely the silent substitution
    item 0 removes.  The guard makes the resample undefined and therefore discarded.
    """
    if np.unique(yy).size < 2:
        raise ValueError("AUPRC is undefined with a single class present in the resample")
    return float(average_precision_score(yy, pp))


def _needs_variation(x: NDArray[Any]) -> None:
    if np.unique(x).size < 2:
        raise ValueError("Spearman correlation is undefined on constant input")


MIN_SURVIVING_RESAMPLES = 20
"""Fewest resamples a percentile interval may be computed from.

Public because it is part of this module's contract: a caller choosing ``n_bootstrap``
needs to know the floor it will be held to, and can then validate its own configuration
up front instead of discovering the refusal after an expensive fit.

Applied twice, to two different causes: up front against ``n_bootstrap`` itself (a
caller asking for too few draws) and after the loop against the survivors (too many
draws discarded as undefined).  Keeping them separate keeps each diagnostic truthful.
"""

_MAX_DEGENERATE_FRACTION = 0.5
"""Refuse a CI when more than this fraction of resamples had to be discarded.

Half is the point at which the surviving draws are a minority of the resample and the
percentile interval stops being a statement about the data: with a 2-of-12 positive
rate, 52/400 = 13% are discarded and the interval is still meaningful; at 50% the
interval is an artefact of which draws happened to survive.  A caller who needs a
usable interval on a more imbalanced endpoint must collect more data, not lower this.
"""


class TooManyDegenerateResamplesError(ValueError):
    """Raised when too few bootstrap resamples survived to form an honest CI.

    A refusal, not a guess: the metric is not reported at all rather than reported from
    a handful of draws.  Subclasses ``ValueError`` so existing ``except ValueError``
    handling still catches it.
    """


def _bootstrap_ci_discarding(
    statistic: Any,
    *arrays: NDArray[Any],
    n_bootstrap: int,
    seed: int,
    name: str,
    alpha: float = 0.05,
) -> tuple[float, float, int]:
    """Bootstrap CI that discards undefined resamples and counts them.

    A resample the statistic cannot score (single class for AUROC/AUPRC, constant ranks
    for Spearman) is dropped and tallied; the percentile interval is taken over the
    survivors.  If the survivors are fewer than ``1 - _MAX_DEGENERATE_FRACTION`` of the
    draws, or fewer than 20 in absolute terms, the metric is refused with
    :class:`TooManyDegenerateResamplesError` naming the counts.

    The statistic is called inside ``try`` but the degenerate resamples never reach the
    percentile array, so nothing is scored twice and no warning is emitted by the
    underlying library — the warning disappears because the call is not made.
    """
    if n_bootstrap < MIN_SURVIVING_RESAMPLES:
        # A caller error, not a property of the data: distinguished from the degenerate
        # refusal below so the diagnostic names the real cause.  Reporting "0/10
        # resamples were undefined and discarded" for a too-small n_bootstrap sends the
        # reader after data problems that do not exist.
        raise ValueError(
            f"n_bootstrap must be >= {MIN_SURVIVING_RESAMPLES} to form a percentile CI, "
            f"got {n_bootstrap}"
        )
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    kept: list[float] = []
    n_degenerate = 0
    for _ in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        resampled = [arr[indices] for arr in arrays]
        try:
            value = float(statistic(*resampled))
        except ValueError:
            n_degenerate += 1
            continue
        if not np.isfinite(value):
            n_degenerate += 1
            continue
        kept.append(value)

    n_kept = len(kept)
    if n_kept < MIN_SURVIVING_RESAMPLES or n_degenerate > _MAX_DEGENERATE_FRACTION * n_bootstrap:
        raise TooManyDegenerateResamplesError(
            f"{name}: {n_degenerate}/{n_bootstrap} bootstrap resamples were undefined and "
            f"discarded, leaving {n_kept}; refusing to report a CI from that few draws "
            f"(need >= {MIN_SURVIVING_RESAMPLES} survivors and "
            f"<= {_MAX_DEGENERATE_FRACTION:.0%} discarded). "
            "Collect more data or rebalance the sample; do not lower the threshold."
        )
    values: NDArray[Any] = np.asarray(kept, dtype=np.float64)
    return (
        float(np.percentile(values, 100 * alpha / 2)),
        float(np.percentile(values, 100 * (1 - alpha / 2))),
        n_degenerate,
    )


def _metric(
    name: str,
    value: float,
    statistic: Any,
    arrays: tuple[Any, ...],
    n: int,
    seed: int,
) -> MetricValue:
    """Wrap a point estimate with a bootstrap CI that discards undefined resamples.

    ``statistic`` must raise ``ValueError`` on a resample it cannot score; such a
    resample is discarded and counted (``MetricValue.n_degenerate``), never replaced by
    a constant.  Too many discards raises :class:`TooManyDegenerateResamplesError`
    rather than reporting an interval built from a minority of draws.
    """
    ci_low, ci_high, n_degenerate = _bootstrap_ci_discarding(
        statistic, *arrays, n_bootstrap=n, seed=seed, name=name
    )
    return MetricValue(
        name=name,
        value=value,
        ci_low=ci_low,
        ci_high=ci_high,
        n_bootstrap=n,
        n_degenerate=n_degenerate,
    )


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
        _auroc_stat,
        (y, p),
        n_bootstrap,
        seed,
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
        _auprc_stat,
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
    return _metric("spearman", value, stat, (y, p), n_bootstrap, seed)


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
