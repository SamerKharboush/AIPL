"""The gate: evaluate predictions, refuse if leakage is present.

This is the architectural centrepiece of the platform.  metrics are not emitted
for a Split whose Leakage Audit has findings.  See SPEC.md §3 and ADR-0001 §Decision 4.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from trustbioeval.types import (
    EvaluationResult,
    LeakageAuditError,
    LeakageReport,
    Severity,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from trustbioeval.types import DatasetDigest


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
    max_severity: Severity = Severity.WARNING,
) -> EvaluationResult:
    """Evaluate predictions on a Split, refusing if leakage is present.

    This function **raises LeakageAuditError** when:
    - `leakage_report` is absent (None) — a Split without an audit is invalid.
    - `leakage_report` has findings at or above `max_severity`.

    This refusal is the architectural claim of the platform.  It must be a test, not a
    convention (PLAN.md Phase 2 exit test).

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
        split kind is not reproducible provenance (AGENTS.md non-negotiable 5).
    seed : int
        Random seed.  Required and never defaulted — AGENTS.md non-negotiable 5 and
        ADR-0003 both forbid an implicit seed.
    model_version : str
        Version identifier for the model.  Required for provenance.
    max_severity : Severity
        Maximum allowed severity.  Findings at or above this level cause refusal.

    Returns
    -------
    EvaluationResult
        Metrics with CIs, digest, leakage report, and provenance.

    Raises
    ------
    LeakageAuditError
        If leakage_report is None, or if any finding meets or exceeds max_severity.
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

    # Phase 2: compute metrics here once the gate passes.
    raise NotImplementedError(
        "Phase 2: compute metrics (auroc, auprc, brier, ECE, etc.) after gate passes"
    )


def _severity_at_or_above(sev: Severity, threshold: Severity) -> bool:
    order = [Severity.INFO, Severity.WARNING, Severity.CRITICAL]
    return order.index(sev) >= order.index(threshold)
