"""CI leakage-audit job: a real split with a planted leak must be refused.

SPEC.md §4.1 requires the audit to run in CI and be able to fail the build.  This test is
the positive control for that job: it plants a full Structure Key crossing with real
molecules, runs the real ADR-0001 audit and the real gate, and asserts the refusal.  If
the audit is broken so it finds nothing, this test fails.
"""

from __future__ import annotations

import numpy as np
import pytest

from chemops.features import ecfp_counts
from chemops.identity import structure_key
from chemops.scaffolds import bemis_murcko_scaffold
from chemops.standardize import standardize
from chemops.types import StandardizedStructure
from trustbioeval.audit import audit_split
from trustbioeval.digest import dataset_digest
from trustbioeval.gate import evaluate
from trustbioeval.types import LeakageAuditError, LeakageReport, Severity

# Measured Structure Key fixture shared with tests/test_audit.py, not a leaderboard value.
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


def _standardize(smiles: str) -> StandardizedStructure:
    result = standardize(smiles)
    assert not hasattr(result, "reason"), f"fixture rejected: {result}"
    return result.structure


def _audit(train: list[StandardizedStructure], test: list[StandardizedStructure]) -> LeakageReport:
    return audit_split(
        [structure_key(structure) for structure in train],
        [structure_key(structure) for structure in test],
        train_fingerprints=ecfp_counts(train),
        test_fingerprints=ecfp_counts(test),
        scaffold_smiles_train=[bemis_murcko_scaffold(structure) for structure in train],
        scaffold_smiles_test=[bemis_murcko_scaffold(structure) for structure in test],
        train_dates=["2020-01-01"] * len(train),
        test_dates=["2024-01-01"] * len(test),
    )


def test_planted_structure_key_crossing_is_refused_by_the_gate() -> None:
    """The same molecule on both sides of the split: the danazol-class leakage case."""
    molecule = _standardize(ASPIRIN)
    report = _audit([molecule], [molecule])
    kinds = [finding.kind for finding in report.findings]
    assert "structure_key_crossing_full" in kinds
    assert any(finding.severity is Severity.CRITICAL for finding in report.findings)

    with pytest.raises(LeakageAuditError, match="Split has leakage findings"):
        evaluate(
            predictions=np.asarray([0.1]),
            labels=np.asarray([0]),
            split=object(),
            leakage_report=report,
            digest=dataset_digest([ASPIRIN]),
            split_kind="scaffold",
            seed=17,
            model_version="ci-leakage-control",
            task="binary",
            n_bootstrap=40,
        )
