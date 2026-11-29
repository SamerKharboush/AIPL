"""The gate: evaluate predictions, refuse if leakage is present.

This is the architectural centrepiece of the platform.  metrics are not emitted
for a Split whose Leakage Audit has findings.  See SPEC.md §3 and ADR-0001 §Decision 4.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from trustbioeval.bootstrap import bootstrap_ci
from trustbioeval.metrics import (
    auprc,
    auroc,
    brier,
    coverage_error,
    expected_calibration_error,
    interval_score,
    mae,
    rmse,
    spearman,
)
from trustbioeval.risk_coverage import error_at_coverage, risk_coverage_curve
from trustbioeval.types import (
    EvaluationResult,
    LeakageAuditError,
    LeakageFinding,
    LeakageReport,
    MetricValue,
    Severity,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from trustbioeval.types import DatasetDigest

_TASK_BINARY = "binary"
_TASK_REGRESSION = "regression"


def evaluate(
    predictions: NDArray[Any],
    labels: NDArray[Any],
    *,
    split: object,
    leakage_report: LeakageReport,
    digest: DatasetDigest,
    split_kind: str,
    seed: int,
    model_version: str,
    task: str,
    n_bootstrap: int = 1000,
    max_severity: Severity = Severity.WARNING,
    lower: NDArray[Any] | None = None,
    upper: NDArray[Any] | None = None,
    conformal_sets: list[set[int]] | None = None,
    conformal_groups: NDArray[Any] | None = None,
    confidences: NDArray[Any] | None = None,
) -> EvaluationResult:
    """Evaluate predictions on a Split, refusing if leakage is present.

    This function **raises LeakageAuditError** when:
    - `leakage_report` is absent (None) — a Split without an audit is invalid.
    - `leakage_report` has findings at or above `max_severity`.

    This refusal is the architectural claim of the platform.  It must be a test, not a
    convention (exit test).

    Parameters
    ----------
    predictions : NDArray[Any]
        Model predictions.
    labels : NDArray[Any]
        Ground truth labels.
    split : object
        The Split being evaluated.  Must have a LeakageReport.
    leakage_report : LeakageReport
        The audit result for this Split.  Must be provided — None is rejected.
    digest : DatasetDigest
        Content hash of the evaluation dataset.
    split_kind : str
        Kind of split (random, scaffold, temporal).  Required: a result without its
        split kind is not reproducible provenance (docs/SPEC.md non-negotiable 5).
    seed : int
        Random seed.  Required and never defaulted — docs/SPEC.md non-negotiable 5 and
        ADR-0003 both forbid an implicit seed.
    model_version : str
        Version identifier for the model.  Required for provenance.
    task : str
        ``"binary"`` or ``"regression"``; selects the metric set (ADR-0003 reporting
        contract).  Required and never defaulted.
    n_bootstrap : int
        Bootstrap resamples behind every CI.
    max_severity : Severity
        Maximum allowed severity.  Findings at or above this level cause refusal.
    lower, upper : NDArray[Any] | None
        Conformal interval bounds (regression).  Supplied -> empirical coverage error is
        added to the metrics; absent -> an ``INFO`` finding records that it was not
        supplied, so the result cannot be mistaken for a fully-reported one.
    conformal_sets, conformal_groups : optional
        Mondrian conformal sets and their groups (binary).  Supplied -> per-group
        empirical coverage is added; absent -> the same visible-absence rule.
    confidences : NDArray[Any] | None
        Per-row confidences.  Supplied -> the risk-coverage curve and the error at 60%
        coverage are added (SPEC.md §5.1's quotable claim).

    Returns
    -------
    EvaluationResult
        Metrics with CIs, digest, leakage report, and provenance.

    Raises
    ------
    LeakageAuditError
        If leakage_report is None, or if any finding meets or exceeds max_severity.
    ValueError
        If ``task`` is not a known task type, or the optional uncertainty inputs are
        supplied in an incomplete combination.
    """
    if leakage_report is None:
        raise LeakageAuditError(
            "Cannot evaluate without a LeakageReport. "
            "Every Split must be audited before metrics are emitted (ADR-0001 §4)."
        )

    if not leakage_report.is_clean(max_severity):
        blocking = [
            f for f in leakage_report.findings if _severity_at_or_above(f.severity, max_severity)
        ]
        details = "; ".join(f"[{f.severity.value}] {f.message}" for f in blocking)
        raise LeakageAuditError(
            f"Split has leakage findings at or above {max_severity.value}: {details}"
        )

    if task not in (_TASK_BINARY, _TASK_REGRESSION):
        raise ValueError(f"task must be {_TASK_BINARY!r} or {_TASK_REGRESSION!r}, got {task!r}")

    extra_findings: list[LeakageFinding] = []
    computed: list[MetricValue] = []

    if task == _TASK_BINARY:
        computed = _binary_metrics(predictions, labels, n_bootstrap, seed)
        if conformal_sets is not None and conformal_groups is not None:
            computed += _coverage_metrics(conformal_sets, conformal_groups, n_bootstrap, seed)
        else:
            extra_findings.append(_absent("conformal coverage", "binary conformal sets"))
    else:
        # Point metrics are always computable; the interval metrics are added only when
        # the bounds are supplied, and their absence is recorded rather than hidden.
        computed = _regression_point_metrics(predictions, labels, n_bootstrap, seed)
        if lower is None and upper is None:
            extra_findings.append(
                _absent("empirical coverage", "regression conformal interval bounds")
            )
        elif lower is None or upper is None:
            raise ValueError("lower and upper must be supplied together")
        else:
            computed += _regression_interval_metrics(
                predictions, labels, lower, upper, n_bootstrap, seed
            )

    if confidences is not None:
        curve = risk_coverage_curve(_per_row_error(predictions, labels), confidences)
        computed.append(
            error_at_coverage(
                curve,
                0.6,
                errors=_per_row_error(predictions, labels),
                confidences=confidences,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
        )
    else:
        extra_findings.append(_absent("risk-coverage curve", "per-row confidences"))

    report = leakage_report
    if extra_findings:
        report = LeakageReport(
            findings=[*leakage_report.findings, *extra_findings],
            checks_run=leakage_report.checks_run,
        )
    return EvaluationResult(
        metrics=computed,
        digest=digest,
        leakage_report=report,
        split_kind=split_kind,
        seed=seed,
        model_version=model_version,
    )


def _absent(what: str, why: str) -> LeakageFinding:
    """Record an optional reporting input that was not supplied (never a silent gap)."""
    return LeakageFinding(
        kind=f"{what.replace(' ', '_').replace('-', '_')}_not_supplied",
        severity=Severity.INFO,
        message=f"{what} not reported: {why} not supplied",
        count=0,
    )


def _coverage_metrics(
    conformal_sets: Sequence[set[int]],
    labels: NDArray[Any],
    n_bootstrap: int,
    seed: int,
) -> list[MetricValue]:
    """Empirical conformal coverage: overall, then one MetricValue per class.

    Coverage is the mean of a 0/1 indicator (was the true label in the conformal set?),
    so it bootstraps directly and every figure carries a real confidence interval, per
    docs/SPEC.md non-negotiable 3.

    Per-class coverage is reported as a **separate metric per class**, never collapsed
    into a range.  ADR-0003 chose Mondrian conformal precisely because marginal coverage
    hides minority-class under-coverage: a reader has to be able to see *which* class
    missed its target, which a min/max summary destroys.
    """
    import numpy as np

    y = np.asarray(labels)
    sets = list(conformal_sets)
    if len(sets) != y.shape[0]:
        raise ValueError("one conformal set per label is required")
    covered = np.array([int(int(y[i]) in sets[i]) for i in range(y.shape[0])], dtype=np.float64)

    def _mean(a: NDArray[Any]) -> float:
        return float(np.mean(a))

    out: list[MetricValue] = []
    lo, hi = bootstrap_ci(_mean, covered, n_bootstrap=n_bootstrap, seed=seed)
    out.append(
        MetricValue(
            name="conformal_coverage",
            value=_mean(covered),
            ci_low=lo,
            ci_high=hi,
            n_bootstrap=n_bootstrap,
        )
    )
    for cls in sorted({int(v) for v in y.tolist()}):
        mask = y == cls
        group = covered[mask]
        if group.size == 0:
            continue
        g_lo, g_hi = bootstrap_ci(_mean, group, n_bootstrap=n_bootstrap, seed=seed)
        out.append(
            MetricValue(
                name=f"conformal_coverage[class={cls}]",
                value=_mean(group),
                ci_low=g_lo,
                ci_high=g_hi,
                n_bootstrap=n_bootstrap,
            )
        )
    return out


def _per_row_error(predictions: Any, labels: Any) -> Any:
    import numpy as np

    p = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    return np.abs(p - y)


def _binary_metrics(
    predictions: Any, labels: Any, n_bootstrap: int, seed: int
) -> list[MetricValue]:
    return [
        auroc(predictions, labels, n_bootstrap=n_bootstrap, seed=seed),
        auprc(predictions, labels, n_bootstrap=n_bootstrap, seed=seed),
        brier(predictions, labels, n_bootstrap=n_bootstrap, seed=seed),
        expected_calibration_error(predictions, labels, n_bootstrap=n_bootstrap, seed=seed),
    ]


def _regression_point_metrics(
    predictions: Any, labels: Any, n_bootstrap: int, seed: int
) -> list[MetricValue]:
    """MAE, RMSE and Spearman: computable without any interval."""
    return [
        mae(predictions, labels, n_bootstrap=n_bootstrap, seed=seed),
        rmse(predictions, labels, n_bootstrap=n_bootstrap, seed=seed),
        spearman(predictions, labels, n_bootstrap=n_bootstrap, seed=seed),
    ]


def _regression_interval_metrics(
    predictions: Any,
    labels: Any,
    lower: Any,
    upper: Any,
    n_bootstrap: int,
    seed: int,
) -> list[MetricValue]:
    """90% interval score and absolute coverage error: need the conformal bounds."""
    return [
        interval_score(predictions, labels, lower, upper, n_bootstrap=n_bootstrap, seed=seed),
        coverage_error(predictions, labels, lower, upper, n_bootstrap=n_bootstrap, seed=seed),
    ]


def _severity_at_or_above(sev: Severity, threshold: Severity) -> bool:
    order = [Severity.INFO, Severity.WARNING, Severity.CRITICAL]
    return order.index(sev) >= order.index(threshold)
