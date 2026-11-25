"""Evaluation, calibration, and audit. No chemistry imports allowed.

This package must NOT import chemops.  Enforced by tests/test_boundaries.py.
"""

from trustbioeval.applicability import KNNApplicabilityDomain
from trustbioeval.audit import (
    audit_split,
    check_near_duplicates,
    check_scaffold_overlap,
    check_structure_key_crossing,
    check_temporal_violations,
)
from trustbioeval.bootstrap import bootstrap_ci
from trustbioeval.conformal import (
    MondrianConformalClassifier,
    MondrianConformalRegressor,
)
from trustbioeval.digest import dataset_digest
from trustbioeval.gate import evaluate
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
from trustbioeval.nested_cv import NestedCVRunner
from trustbioeval.risk_coverage import error_at_coverage, risk_coverage_curve
from trustbioeval.types import (
    DatasetDigest,
    EvaluationResult,
    LeakageAuditError,
    LeakageFinding,
    LeakageReport,
    MetricValue,
    Severity,
)

__all__ = [
    "DatasetDigest",
    "EvaluationResult",
    "KNNApplicabilityDomain",
    "LeakageAuditError",
    "LeakageFinding",
    "LeakageReport",
    "MetricValue",
    "MondrianConformalClassifier",
    "MondrianConformalRegressor",
    "NestedCVRunner",
    "Severity",
    "audit_split",
    "auprc",
    "auroc",
    "bootstrap_ci",
    "brier",
    "check_near_duplicates",
    "check_scaffold_overlap",
    "check_structure_key_crossing",
    "check_temporal_violations",
    "coverage_error",
    "dataset_digest",
    "error_at_coverage",
    "evaluate",
    "expected_calibration_error",
    "interval_score",
    "mae",
    "risk_coverage_curve",
    "rmse",
    "spearman",
]
