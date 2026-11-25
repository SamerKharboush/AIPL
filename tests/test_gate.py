"""The most important test file: the gate's refusal logic.

Per PLAN.md Phase 2 exit test: evaluate() refuses when leakage is present.
"""

import numpy as np
import pytest

from trustbioeval.gate import evaluate
from trustbioeval.types import (
    DatasetDigest,
    LeakageAuditError,
    LeakageFinding,
    LeakageReport,
    MetricValue,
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
                task="binary",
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
                task="binary",
                # max_severity defaults to Severity.WARNING
            )

    def test_succeeds_on_clean_report_with_binary_metrics(self) -> None:
        """A clean report passes the gate and returns a populated EvaluationResult."""
        report = _make_clean_report()
        result = evaluate(
            predictions=np.array([0.1, 0.4, 0.35, 0.8, 0.6, 0.9]),
            labels=np.array([0, 0, 1, 0, 1, 1]),
            split=object(),
            leakage_report=report,
            digest=_make_digest(),
            split_kind="scaffold",
            seed=7,
            model_version="test",
            task="binary",
            n_bootstrap=100,
        )
        assert {m.name for m in result.metrics} == {
            "auroc",
            "auprc",
            "brier",
            "expected_calibration_error",
        }
        assert all(m.n_bootstrap == 100 for m in result.metrics)
        assert all(m.ci_low <= m.value <= m.ci_high for m in result.metrics)
        assert result.split_kind == "scaffold"
        assert result.seed == 7
        assert result.model_version == "test"
        assert result.digest.hexdigest == "abc123"
        # The gate adds its own INFO findings for absent optional inputs, so the report is
        # the same object only when nothing was absent.
        assert result.leakage_report.findings[: len(report.findings)] == report.findings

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
                task="binary",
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
                task="binary",
                max_severity=Severity.INFO,
            )

    def test_warning_passes_when_threshold_is_critical(self) -> None:
        """WARNING findings pass when max_severity is CRITICAL."""
        report = _make_warning_report()
        result = evaluate(
            predictions=np.array([0.1, 0.4, 0.35, 0.8, 0.6, 0.9]),
            labels=np.array([0, 0, 1, 0, 1, 1]),
            split=object(),
            leakage_report=report,
            digest=_make_digest(),
            split_kind="scaffold",
            seed=7,
            model_version="test",
            task="binary",
            n_bootstrap=50,
            max_severity=Severity.CRITICAL,
        )
        assert result.metrics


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


# --- Phase 2: populated results, real CIs, visible absence -----------------------------------
BINARY_P = np.array([0.1, 0.4, 0.35, 0.8, 0.6, 0.9])
BINARY_Y = np.array([0, 0, 1, 0, 1, 1])
REG_Y = np.array([0.0, 10.0, 5.0, 20.0])
REG_P = np.array([1.0, 9.0, 4.0, 18.0])
REG_LO = REG_P - 1.0
REG_HI = REG_P + 1.0


def _evaluate(**kwargs: object) -> object:
    base: dict[str, object] = {
        "split": object(),
        "leakage_report": _make_clean_report(),
        "digest": _make_digest(),
        "split_kind": "temporal",
        "seed": 7,
        "model_version": "test",
        "n_bootstrap": 100,
    }
    base.update(kwargs)
    return evaluate(**base)  # type: ignore[arg-type]


class TestGatePopulatedResult:
    def test_binary_metrics_all_have_real_cis(self) -> None:
        result = _evaluate(predictions=BINARY_P, labels=BINARY_Y, task="binary")
        assert result.metrics
        for m in result.metrics:
            assert m.n_bootstrap == 100
            assert m.ci_low <= m.value <= m.ci_high, m
            assert (m.ci_low, m.ci_high) != (m.value, m.value), m

    def test_regression_metrics_all_have_real_cis(self) -> None:
        result = _evaluate(
            predictions=REG_P, labels=REG_Y, task="regression", lower=REG_LO, upper=REG_HI
        )
        assert {m.name for m in result.metrics} == {
            "mae",
            "rmse",
            "spearman",
            "interval_score",
            "coverage_error",
        }
        for m in result.metrics:
            assert m.n_bootstrap == 100
            assert m.ci_low <= m.value <= m.ci_high, m

    def test_digest_and_provenance_survive(self) -> None:
        result = _evaluate(predictions=BINARY_P, labels=BINARY_Y, task="binary")
        assert result.digest == _make_digest()
        assert result.digest.n_rows == 100
        assert result.split_kind == "temporal"
        assert result.seed == 7
        assert result.model_version == "test"

    def test_unknown_task_raises(self) -> None:
        with pytest.raises(ValueError, match="task must be"):
            _evaluate(predictions=BINARY_P, labels=BINARY_Y, task="multiclass")

    def test_absent_conformal_and_risk_coverage_are_visible(self) -> None:
        result = _evaluate(predictions=BINARY_P, labels=BINARY_Y, task="binary")
        kinds = {f.kind for f in result.leakage_report.findings}
        assert "conformal_coverage_not_supplied" in kinds
        assert "risk_coverage_curve_not_supplied" in kinds
        assert all(
            f.severity is Severity.INFO
            for f in result.leakage_report.findings
            if f.kind.endswith("_not_supplied")
        )

    def test_supplied_conformal_and_confidences_are_reported(self) -> None:
        sets = [set(), {1}, {1}, set(), {1}, {1}]
        result = _evaluate(
            predictions=BINARY_P,
            labels=BINARY_Y,
            task="binary",
            conformal_sets=sets,
            conformal_groups=BINARY_Y,
            confidences=BINARY_P,
        )
        names = {m.name for m in result.metrics}
        assert "conformal_coverage" in names
        assert "error_at_coverage" in names
        kinds = {f.kind for f in result.leakage_report.findings}
        assert "conformal_coverage_not_supplied" not in kinds
        assert "risk_coverage_curve_not_supplied" not in kinds

    def test_half_supplied_interval_raises(self) -> None:
        with pytest.raises(ValueError, match="together"):
            _evaluate(predictions=REG_P, labels=REG_Y, task="regression", lower=REG_LO)

    def test_regression_without_interval_records_absence(self) -> None:
        result = _evaluate(predictions=REG_P, labels=REG_Y, task="regression")
        kinds = {f.kind for f in result.leakage_report.findings}
        assert "empirical_coverage_not_supplied" in kinds
        assert {"mae", "rmse", "spearman"} <= {m.name for m in result.metrics}


class TestCoverageMetricsAreRealIntervals:
    """Every reported coverage figure carries a real bootstrap CI, per class.

    The first implementation packed per-class coverage into one MetricValue whose
    ci_low/ci_high were the min and max across classes, with n_bootstrap=0.  That passed
    the name check above while defeating the point of the type: MetricValue requires CI
    bounds precisely so that a metric without a confidence interval is unrepresentable
    (AGENTS.md non-negotiable 3), and a descriptive range smuggled through those fields
    is worse than a missing one.  It also hid *which* class under-covered, which is the
    whole reason ADR-0003 chose Mondrian over marginal conformal.
    """

    @staticmethod
    def _coverage_metrics() -> list[MetricValue]:
        sets = [set(), {1}, {1}, set(), {1}, {1}]
        result = _evaluate(
            predictions=BINARY_P,
            labels=BINARY_Y,
            task="binary",
            conformal_sets=sets,
            conformal_groups=BINARY_Y,
        )
        return [m for m in result.metrics if m.name.startswith("conformal_coverage")]

    def test_every_coverage_metric_was_bootstrapped(self) -> None:
        metrics = self._coverage_metrics()
        assert metrics, "no coverage metrics were reported"
        for m in metrics:
            assert m.n_bootstrap > 0, f"{m.name} carries n_bootstrap={m.n_bootstrap}"

    def test_per_class_coverage_is_reported_separately(self) -> None:
        names = {m.name for m in self._coverage_metrics()}
        assert "conformal_coverage" in names
        per_class = {n for n in names if n.startswith("conformal_coverage[class=")}
        assert len(per_class) >= 2, (
            f"per-class coverage must be one metric per class, not collapsed: {names}"
        )

    def test_intervals_bracket_their_point_estimate(self) -> None:
        for m in self._coverage_metrics():
            assert m.ci_low <= m.value <= m.ci_high, f"{m.name}: CI does not bracket the value"
