"""Core types for evaluation and audit.

No chemistry imports.  This package receives arrays, keys, and labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Severity(StrEnum):
    """Severity level for a leakage finding."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True)
class LeakageFinding:
    """A single leakage finding from the audit."""

    kind: str
    severity: Severity
    message: str
    count: int
    examples: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class LeakageReport:
    """The complete leakage audit report for a Split.

    A Split is invalid until its LeakageReport is clean at the configured threshold.
    """

    findings: list[LeakageFinding] = field(default_factory=list)
    checks_run: tuple[str, ...] = ()
    """Kinds of check that actually executed, in the order they ran.

    A finding with kind ``"<check>_not_run"`` and severity ``INFO`` is emitted for every
    check whose inputs were not supplied, so a reader can always tell "checked and clean"
    from "never checked".  ``checks_run`` is the machine-readable half of the same fact.
    """

    def is_clean(self, threshold: Severity) -> bool:
        """Return True if no finding meets or exceeds the severity threshold.

        Per ADR-0001 §Decision 4: a Split is invalid until its Leakage Report is clean.
        """
        severity_order = [Severity.INFO, Severity.WARNING, Severity.CRITICAL]
        threshold_idx = severity_order.index(threshold)
        for finding in self.findings:
            finding_idx = severity_order.index(finding.severity)
            if finding_idx >= threshold_idx:
                return False
        return True


@dataclass(frozen=True)
class DatasetDigest:
    """Content hash pinning a dataset to a result.

    A reported metric without a Dataset Digest is not a result (docs/SPEC.md non-negotiable 4).
    """

    algorithm: str
    hexdigest: str
    n_rows: int


@dataclass(frozen=True)
class MetricValue:
    """A metric value with its bootstrap confidence interval.

    A metric without a CI must be unrepresentable — no default of None for CI bounds.
    This enforces docs/SPEC.md non-negotiable 3: no metric without a confidence interval.
    """

    name: str
    value: float
    ci_low: float
    ci_high: float
    n_bootstrap: int
    n_degenerate: int = 0
    """Bootstrap resamples discarded as undefined (e.g. single-class draws for AUROC).

    A metric whose CI rests on too few surviving resamples is refused, not reported
    (see ``trustbioeval.metrics``); this field is how a reader sees the discard rate
    that the reported interval was built from.  Defaults to 0 so every existing
    construction site keeps working.
    """


@dataclass(frozen=True)
class EvaluationResult:
    """The result of evaluating predictions on a Split.

    Every result carries a Dataset Digest, a Leakage Report, and metrics with CIs.
    """

    metrics: list[MetricValue]
    digest: DatasetDigest
    leakage_report: LeakageReport
    split_kind: str
    seed: int
    model_version: str


class LeakageAuditError(Exception):
    """Raised by the gate when a Split's leakage report is not clean.

    This refusal must be implemented for real — it is the architectural centrepiece.
    """
