"""The most important test file: the gate's refusal logic.

Per PLAN.md Phase 2 exit test: evaluate() refuses when leakage is present.
"""

import pytest

from trustbioeval.gate import evaluate
from trustbioeval.types import (
    DatasetDigest,
    LeakageAuditError,
    LeakageFinding,
    LeakageReport,
    Severity,
)


def _make_clean_report() -> LeakageReport:
    return LeakageReport(findings=[])


def _make_warning_report() -> LeakageReport:
    return LeakageReport(
        findings=[
            LeakageFinding(
                kind="near_duplicate",
                severity=Severity.WARNING,
                message="ECFP Tanimoto 0.87 between train[3] and test[12]",
                count=1,
                examples=["train[3] vs test[12]"],
            )
        ]
    )


def _make_critical_report() -> LeakageReport:
    return LeakageReport(
        findings=[
            LeakageFinding(
                kind="structure_key_crossing",
                severity=Severity.CRITICAL,
                message="Structure Key BSYNRYMUTXBXS found in both train and test",
                count=1,
                examples=["BSYNRYMUTXBXS-UHFFFAOYSA-N"],
            )
        ]
    )


def _make_digest() -> DatasetDigest:
    return DatasetDigest(algorithm="sha256", hexdigest="abc123", n_rows=100)


class TestGateRefusal:
    """evaluate() must raise LeakageAuditError for dirty reports."""

    def test_raises_on_critical_finding(self) -> None:
        report = _make_critical_report()
        with pytest.raises(LeakageAuditError, match="critical"):
            evaluate(
                predictions=[],
                labels=[],
                split=object(),
                leakage_report=report,
                digest=_make_digest(),
                split_kind="scaffold",
                seed=7,
                model_version="test",
            )

    def test_raises_on_warning_at_default_threshold(self) -> None:
        """Default max_severity is WARNING, so WARNING findings cause refusal."""
        report = _make_warning_report()
        with pytest.raises(LeakageAuditError, match="warning"):
            evaluate(
                predictions=[],
                labels=[],
                split=object(),
                leakage_report=report,
                digest=_make_digest(),
                split_kind="scaffold",
                seed=7,
                model_version="test",
                # max_severity defaults to Severity.WARNING
            )

    def test_succeeds_on_clean_report(self) -> None:
        """A clean report passes the gate.  Metrics computation is Phase 2 stubbed."""
        report = _make_clean_report()
        with pytest.raises(NotImplementedError, match="Phase 2"):
            evaluate(
                predictions=[],
                labels=[],
                split=object(),
                leakage_report=report,
                digest=_make_digest(),
                split_kind="scaffold",
                seed=7,
                model_version="test",
            )

    def test_raises_when_leakage_report_omitted(self) -> None:
        """evaluate() must raise if leakage_report is not provided."""
        with pytest.raises(LeakageAuditError, match="without a LeakageReport"):
            evaluate(
                predictions=[],
                labels=[],
                split=object(),
                leakage_report=None,  # type: ignore[arg-type]
                digest=_make_digest(),
                split_kind="scaffold",
                seed=7,
                model_version="test",
            )

    def test_raises_on_info_when_threshold_is_info(self) -> None:
        """If threshold is lowered to INFO, INFO findings also block."""
        report = LeakageReport(
            findings=[
                LeakageFinding(
                    kind="scaffold_overlap",
                    severity=Severity.INFO,
                    message="Minor scaffold overlap detected",
                    count=1,
                )
            ]
        )
        with pytest.raises(LeakageAuditError, match="info"):
            evaluate(
                predictions=[],
                labels=[],
                split=object(),
                leakage_report=report,
                digest=_make_digest(),
                split_kind="scaffold",
                seed=7,
                model_version="test",
                max_severity=Severity.INFO,
            )

    def test_warning_passes_when_threshold_is_critical(self) -> None:
        """WARNING findings pass when max_severity is CRITICAL."""
        report = _make_warning_report()
        with pytest.raises(NotImplementedError, match="Phase 2"):
            evaluate(
                predictions=[],
                labels=[],
                split=object(),
                leakage_report=report,
                digest=_make_digest(),
                split_kind="scaffold",
                seed=7,
                model_version="test",
                max_severity=Severity.CRITICAL,
            )


class TestLeakageReportIsClean:
    """LeakageReport.is_clean threshold logic."""

    def test_empty_report_is_clean_at_any_threshold(self) -> None:
        report = LeakageReport(findings=[])
        assert report.is_clean(Severity.INFO)
        assert report.is_clean(Severity.WARNING)
        assert report.is_clean(Severity.CRITICAL)

    def test_info_not_clean_at_info_threshold(self) -> None:
        report = LeakageReport(
            findings=[LeakageFinding(kind="test", severity=Severity.INFO, message="info", count=1)]
        )
        assert not report.is_clean(Severity.INFO)

    def test_info_clean_at_warning_threshold(self) -> None:
        report = LeakageReport(
            findings=[LeakageFinding(kind="test", severity=Severity.INFO, message="info", count=1)]
        )
        assert report.is_clean(Severity.WARNING)

    def test_critical_never_clean(self) -> None:
        report = LeakageReport(
            findings=[
                LeakageFinding(kind="test", severity=Severity.CRITICAL, message="critical", count=1)
            ]
        )
        assert not report.is_clean(Severity.INFO)
        assert not report.is_clean(Severity.WARNING)
        assert not report.is_clean(Severity.CRITICAL)
