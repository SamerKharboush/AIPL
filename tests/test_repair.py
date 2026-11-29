"""Tests for the opt-in leakage-repair pass and its campaign wiring."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from admet_campaign.runner import CampaignConfig, RepairTrace, run_endpoint
from admet_models.types import TaskType
from chemops.features import ecfp_counts
from chemops.scaffolds import bemis_murcko_scaffold
from chemops.splits import split_scaffold
from chemops.types import SplitKind
from scripts.benchmark import _repair_json, _scored_test_rows
from scripts.benchmark_report import _render
from tests.fixtures.lgbm_params import TEST_SCALE_LGBM_PARAMS
from tests.fixtures.synthetic_campaign import synthetic_corpus
from trustbioeval.audit import audit_split, check_near_duplicates
from trustbioeval.gate import LeakageAuditError
from trustbioeval.repair import RepairOutcome, repair_test_set
from trustbioeval.types import Severity


@dataclass(frozen=True)
class _Key:
    full: str
    skeleton: str


def _config(
    *,
    split_kind: SplitKind = SplitKind.SCAFFOLD,
    repair_leakage: bool = False,
    max_repair_fraction: float = 0.10,
) -> CampaignConfig:
    return CampaignConfig(
        split_kind=split_kind,
        seeds=(11, 12, 13),
        model_version="repair-harness-v0",
        lgbm_params=TEST_SCALE_LGBM_PARAMS,
        feature_builder=partial(ecfp_counts, n_bits=64),
        n_bootstrap=40,
        n_members=3,
        calibration_fraction=0.35,
        fingerprint_bits=64,
        repair_leakage=repair_leakage,
        max_repair_fraction=max_repair_fraction,
    )


class TestRepairTestSet:
    def test_planted_near_duplicate_removes_only_test_member(self) -> None:
        train = np.array([[1, 1, 1, 1], [0, 1, 0, 1]])
        test = np.array([[1, 1, 1, 1], [1, 0, 0, 1], [0, 0, 0, 0]])
        train_scaffolds = ("c1ccccc1", "c1ccncc1")
        test_scaffolds = ("c1ccc2ccccc2c1", "c1cccs1", "c1ccco1")

        outcome = repair_test_set(
            train_fingerprints=train,
            test_fingerprints=test,
            train_scaffolds=train_scaffolds,
            test_scaffolds=test_scaffolds,
            near_duplicate_threshold=0.85,
            repair_scaffolds=True,
        )

        assert outcome.removed_test_indices == (0,)
        assert outcome.removed_by_reason == {"near_duplicate": 1, "scaffold_shared": 0}
        assert (outcome.n_test_before, outcome.n_test_after) == (3, 2)
        # The audit's own finding uses the same pairs, with byte-identical wording.
        finding = check_near_duplicates(train, test, threshold=0.85)[0]
        assert finding.count == 1
        assert finding.examples == ["train[0] vs test[0]: 1.0000"]

        report = audit_split(
            [_Key(f"k{i}", f"s{i}") for i in range(train.shape[0])],
            [_Key(f"t{i}", f"q{i}") for i in (1, 2)],
            train_fingerprints=train,
            test_fingerprints=test[[1, 2]],
            near_duplicate_threshold=0.85,
            scaffold_smiles_train=train_scaffolds,
            scaffold_smiles_test=[test_scaffolds[i] for i in (1, 2)],
        )
        assert report.is_clean(Severity.WARNING)

    @pytest.mark.parametrize(
        ("repair_scaffolds", "expected"),
        ((True, (0, 1)), (False, ())),
    )
    def test_shared_scaffold_including_acyclic_is_repaired_only_when_enabled(
        self, repair_scaffolds: bool, expected: tuple[int, ...]
    ) -> None:
        zeros = np.zeros((2, 4), dtype=int)
        test = np.zeros((4, 4), dtype=int)
        outcome = repair_test_set(
            train_fingerprints=zeros,
            test_fingerprints=test,
            train_scaffolds=("c1ccccc1", ""),
            test_scaffolds=("c1ccccc1", "", "c1ccncc1", "c1cccs1"),
            near_duplicate_threshold=0.85,
            repair_scaffolds=repair_scaffolds,
        )
        assert outcome.removed_test_indices == expected
        assert outcome.removed_by_reason == {
            "near_duplicate": 0,
            "scaffold_shared": len(expected),
        }

    def test_same_inputs_give_same_indices_twice(self) -> None:
        train = np.array([[1, 1, 1, 1], [0, 1, 0, 1]])
        test = np.array([[1, 1, 1, 1], [0, 1, 0, 1], [0, 0, 0, 0]])

        def once() -> Any:
            return repair_test_set(
                train_fingerprints=train,
                test_fingerprints=test,
                train_scaffolds=("c1ccccc1", "c1ccncc1"),
                test_scaffolds=("c1ccccc1", "c1ccncc1", "c1ccco1"),
                near_duplicate_threshold=0.85,
                repair_scaffolds=True,
            )

        assert once() == once()


def _plant_near_duplicates(monkeypatch: pytest.MonkeyPatch, *, seed: int, n_rows: int) -> None:
    """Copy one train fingerprint onto `n_rows` test rows, leaving keys and scaffolds alone."""
    real = ecfp_counts
    config = _config()

    def planted(structures: Any, *, n_bits: int) -> Any:
        matrix = real(structures, n_bits=n_bits).copy()
        split = split_scaffold(
            structures,
            seed=seed,
            test_fraction=config.test_fraction,
            validation_fraction=config.validation_fraction,
            calibration_fraction=config.calibration_fraction,
        )
        scaffolds = [bemis_murcko_scaffold(structure) for structure in structures]
        test_scaffolds = {scaffolds[i] for i in split.test}
        donor = next(i for i in split.train if scaffolds[i] not in test_scaffolds)
        for index in list(split.test)[:n_rows]:
            matrix[index] = matrix[donor]
        return matrix

    monkeypatch.setattr("admet_campaign.runner.ecfp_counts", planted)


class TestCampaignRepair:
    def test_clean_split_is_bit_identical_with_repair_enabled(self) -> None:
        corpus = synthetic_corpus(seed=2, n_rows=160, task_type=TaskType.BINARY)
        plain = run_endpoint(corpus, config=_config(), seed=11)
        opted_in = run_endpoint(corpus, config=_config(repair_leakage=True), seed=11)

        def metrics(record: Any) -> tuple[tuple[str, float, float, float], ...]:
            return tuple((m.name, m.value, m.ci_low, m.ci_high) for m in record.result.metrics)

        assert metrics(opted_in) == metrics(plain)
        assert plain.repair is not None and opted_in.repair is not None
        assert plain.repair.status == opted_in.repair.status == "not_needed"
        assert not plain.repair.attempted and not opted_in.repair.attempted
        assert plain.repair.removed_test_indices == opted_in.repair.removed_test_indices == ()

    def test_repaired_split_is_gated_and_disclosed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        corpus = synthetic_corpus(seed=3, n_rows=160, task_type=TaskType.BINARY)
        config = _config(repair_leakage=True)
        _plant_near_duplicates(monkeypatch, seed=11, n_rows=1)

        with pytest.raises(LeakageAuditError) as caught:
            run_endpoint(corpus, config=replace(config, repair_leakage=False), seed=11)
        strict_trace = caught.value.repair  # type: ignore[attr-defined]
        assert strict_trace.status == "not_needed"
        assert not strict_trace.enabled
        assert not strict_trace.attempted

        record = run_endpoint(corpus, config=config, seed=11)
        assert record.repair is not None
        assert record.repair.status == "repaired"
        assert record.repair.attempted and record.repair.applied
        assert len(record.repair.removed_test_indices) == 1
        assert record.repair.n_test_after == record.repair.n_test_before - 1
        assert record.repair.pre_repair_findings[0].kind == "near_duplicate"
        assert record.result.leakage_report.is_clean(Severity.WARNING)

        from admet_campaign.runner import CampaignResult

        serialized = _repair_json(
            CampaignResult(records=(record,), refusals=(), unavailable=()),
            enabled=True,
            max_repair_fraction=config.max_repair_fraction,
        )
        per_seed = serialized["per_seed"][0]
        assert per_seed["status"] == "repaired"
        assert per_seed["removed_test_rows"] == 1
        assert per_seed["n_test_after"] == per_seed["n_test_before"] - 1
        assert per_seed["pre_repair_findings"][0]["kind"] == "near_duplicate"

    def test_fraction_cap_refuses_without_trimming(self, monkeypatch: pytest.MonkeyPatch) -> None:
        corpus = synthetic_corpus(seed=4, n_rows=160, task_type=TaskType.BINARY)
        config = _config(repair_leakage=True)
        _plant_near_duplicates(monkeypatch, seed=11, n_rows=5)

        with pytest.raises(LeakageAuditError) as caught:
            run_endpoint(corpus, config=config, seed=11)

        reason = str(caught.value)
        assert "15.62%" in reason, reason
        assert "max_repair_fraction 10.00%" in reason, reason
        repair = caught.value.repair  # type: ignore[attr-defined]
        assert repair.status == "cap_refused"
        assert not repair.applied
        assert repair.n_test_after == repair.n_test_before
        assert len(repair.removed_test_indices) == 5

    def test_findings_that_repair_cannot_fix_still_refuse(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        corpus = synthetic_corpus(seed=5, n_rows=160, task_type=TaskType.BINARY)
        _plant_near_duplicates(monkeypatch, seed=11, n_rows=1)

        # Force a no-op repair: the planted pair is real, but the candidate removes
        # nothing, so the re-audit must still refuse.
        def no_repair(**kwargs: Any) -> RepairOutcome:
            n_test = kwargs["test_fingerprints"].shape[0]
            return RepairOutcome((), {"near_duplicate": 0, "scaffold_shared": 0}, n_test, n_test)

        monkeypatch.setattr("admet_campaign.runner.repair_test_set", no_repair)

        with pytest.raises(LeakageAuditError, match="after repair") as caught:
            run_endpoint(corpus, config=_config(repair_leakage=True), seed=11)

        repair = caught.value.repair  # type: ignore[attr-defined]
        assert repair.status == "still_dirty"
        assert "cross-boundary pair(s)" in str(caught.value)


def _payload(*, removed: int, status: str = "repaired") -> dict[str, Any]:
    """Minimal benchmark payload with one primary metric and a repair block."""
    metric = {"name": "auroc", "value": 0.7, "ci_low": 0.6, "ci_high": 0.8, "n_bootstrap": 40}
    coverage = {
        "name": "conformal_coverage",
        "value": 0.9,
        "ci_low": 0.85,
        "ci_high": 0.95,
        "n_bootstrap": 40,
    }
    return {
        "endpoint": "synthetic_binary",
        "unit": "",
        "task": "binary",
        "split_kind": "scaffold",
        "dataset_digest": "0" * 64,
        "n_rows": 160,
        "n_test_rows": 32,
        "seeds": [11],
        "model_version": "repair-harness-v0",
        "lgbm_params": {"n_estimators": 10, "num_leaves": 3},
        "n_bootstrap": 40,
        "records": [
            {
                "seed": 11,
                "metrics": [metric, coverage],
                "leakage_findings": [],
                "checks_run": ["structure_key", "near_duplicate", "scaffold"],
            }
        ],
        "refusals": [],
        "across_seeds": [
            {"metric": "auroc", "mean": 0.7, "low": 0.7, "high": 0.7},
            {"metric": "conformal_coverage", "mean": 0.9, "low": 0.9, "high": 0.9},
        ],
        "repair": {
            "enabled": True,
            "max_repair_fraction": 0.10,
            "per_seed": [
                {
                    "seed": 11,
                    "enabled": True,
                    "attempted": True,
                    "applied": True,
                    "status": status,
                    "removed_test_rows": removed,
                    "candidate_removed_test_rows": removed,
                    "removed_test_indices": [0],
                    "removed_by_reason": {"near_duplicate": removed, "scaffold_shared": 0},
                    "n_test_before": 32,
                    "n_test_after": 32 - removed,
                    "fraction_removed": removed / 32,
                    "pre_repair_findings": [],
                }
            ],
        },
    }


class TestBenchmarkReport:
    def test_repaired_row_is_marked_with_removed_count(self) -> None:
        markdown = _render([_payload(removed=2)])
        assert "**REPAIRED: 2 test row(s) removed**" in markdown
        assert markdown.count("**REPAIRED: 2 test row(s) removed**") >= 2

    def test_unrepaired_row_has_no_repair_marker(self) -> None:
        markdown = _render([_payload(removed=0, status="not_needed")])
        assert "REPAIRED" not in markdown


class TestScoredTestRowCount:
    """A repaired result must not state the denominator it did not score on."""

    @staticmethod
    def _campaign(*, applied: bool, n_test_after: int) -> Any:
        trace = RepairTrace(
            enabled=True,
            attempted=True,
            applied=applied,
            status="repaired" if applied else "cap_refused",
            n_test_before=381,
            n_test_after=n_test_after,
            removed_test_indices=(116, 319),
            removed_by_reason={"near_duplicate": 2, "scaffold_shared": 0},
            pre_repair_findings=(),
            max_repair_fraction=0.10,
        )
        record = SimpleNamespace(repair=trace)
        return SimpleNamespace(records=(record,), refusals=())

    def test_an_applied_repair_reports_the_rows_it_scored(self) -> None:
        campaign = self._campaign(applied=True, n_test_after=379)
        assert _scored_test_rows(campaign, 381) == 379

    def test_a_refused_repair_keeps_the_full_test_count(self) -> None:
        """``cap_refused`` trims nothing, so the split's own count still stands."""
        campaign = self._campaign(applied=False, n_test_after=381)
        assert _scored_test_rows(campaign, 381) == 381

    def test_no_repair_at_all_leaves_the_count_untouched(self) -> None:
        campaign = SimpleNamespace(records=(SimpleNamespace(repair=None),), refusals=())
        assert _scored_test_rows(campaign, 381) == 381
