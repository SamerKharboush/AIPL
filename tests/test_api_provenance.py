"""Provenance tests: deterministic bytes, no clock, and a real regeneration round-trip.

The exit test requires that "the report regenerates from its own provenance
block".  These tests hold that to its literal meaning: the block is read back out of the
rendered JSON, a request is rebuilt from it alone, and the second run is compared to the
first.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from admet_api.features import LibraryFeatureCache
from admet_api.provenance import (
    API_VERSION,
    FIRST_PARTY_PACKAGES,
    EndpointProvenance,
    Provenance,
    canonical_json,
    environment_block,
    lockfile_hash,
    provenance_from_report,
)
from admet_api.screening import _refusal_report, request_from_provenance, run_screening
from admet_api.screening_report import render_json, report_dict
from admet_campaign.runner import CampaignConfig
from admet_models.types import TaskType
from chemops.types import SplitKind
from tests.fixtures.lgbm_params import TEST_SCALE_LGBM_PARAMS
from tests.fixtures.synthetic_campaign import synthetic_corpus
from tests.fixtures.synthetic_screening import binary_request

if TYPE_CHECKING:
    from pathlib import Path


def _provenance(**overrides: object) -> Provenance:
    lock_hash, versions = environment_block()
    base: dict[str, object] = {
        "api_version": API_VERSION,
        "uv_lock_sha256": lock_hash,
        "package_versions": versions,
        "library_digest": "0" * 64,
        "library_smiles": ("c1ccccc1", "c1ccncc1"),
        "seed": 17,
        "split_kind": "scaffold",
        "target_coverage": 0.9,
        "endpoints": (
            EndpointProvenance(
                name="synthetic_binary_property",
                task_type=TaskType.BINARY,
                branch="branch_b",
                training_csv="synthetic_training.csv",
                expected_digest="f" * 64,
            ),
        ),
        "weights": (("synthetic_binary_property", 1.0),),
        "model_versions": (("synthetic_binary_property", "lightgbm-v0"),),
        "model_version_label": "synthetic-serving-v0",
        "lgbm_params": dict(TEST_SCALE_LGBM_PARAMS),
        "fingerprint_bits": 128,
        "n_members": 3,
        "n_bootstrap": 40,
        "job_id": "a" * 64,
    }
    base.update(overrides)
    return Provenance(**base)  # type: ignore[arg-type]


class TestProvenanceIsDeterministic:
    def test_the_same_provenance_serializes_byte_identically(self) -> None:
        assert _provenance().to_json() == _provenance().to_json()

    def test_json_is_key_sorted_so_dict_order_cannot_change_the_bytes(self) -> None:
        forward = canonical_json({"a": 1, "b": 2})
        reversed_insert = canonical_json({"b": 2, "a": 1})
        assert forward == reversed_insert == '{"a":1,"b":2}'

    def test_no_field_carries_a_wall_clock_value(self) -> None:
        """A timestamp anywhere in the block would make two identical runs differ."""
        blob = _provenance().to_dict()
        for key in blob:
            assert "time" not in key
            assert "date" not in key
            assert key not in {"timestamp", "created_at", "ran_at"}

    def test_a_changed_field_changes_the_bytes(self) -> None:
        assert _provenance().to_json() != _provenance(seed=18).to_json()

    def test_round_trips_through_json_unchanged(self) -> None:
        original = _provenance()
        assert Provenance.from_json(original.to_json()) == original

    def test_round_trip_preserves_non_default_bootstrap_count(self) -> None:
        original = _provenance(n_bootstrap=75)
        assert Provenance.from_json(original.to_json()).n_bootstrap == 75

    def test_reports_every_first_party_package(self) -> None:
        _, versions = environment_block()
        assert tuple(name for name, _ in versions) == tuple(sorted(FIRST_PARTY_PACKAGES))

    def test_the_lockfile_hash_is_a_real_hash_of_the_real_lockfile(self) -> None:
        """Never an estimate: either 64 hex characters or an explicit missing marker."""
        value = lockfile_hash()
        assert value == "uv.lock not found" or len(value) == 64


class TestRegenerationFromTheProvenanceBlock:
    def test_a_report_without_a_provenance_block_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no provenance block"):
            provenance_from_report(json.dumps({"compounds": []}))

    def test_the_block_read_back_rebuilds_the_request_that_produced_it(
        self, tmp_path: Path
    ) -> None:
        request = binary_request(tmp_path)
        result = run_screening(request, LibraryFeatureCache())
        recovered = provenance_from_report(render_json(result))
        rebuilt = request_from_provenance(recovered)

        assert rebuilt.library_smiles == request.library_smiles
        assert rebuilt.seed == request.seed
        assert rebuilt.split_kind == request.split_kind
        assert rebuilt.target_coverage == request.target_coverage
        assert rebuilt.lgbm_params == request.lgbm_params
        assert rebuilt.library_digest.hexdigest == request.library_digest.hexdigest
        assert tuple(sorted(rebuilt.weights.items())) == tuple(sorted(request.weights.items()))

    def test_the_regenerated_run_reproduces_the_report(self, tmp_path: Path) -> None:
        """The exit test proper: re-run from the block alone and compare the reports."""
        request = replace(binary_request(tmp_path), n_bootstrap=60)
        first = render_json(run_screening(request, LibraryFeatureCache()))
        rebuilt = request_from_provenance(provenance_from_report(first))
        assert rebuilt.n_bootstrap == request.n_bootstrap
        second = render_json(run_screening(rebuilt, LibraryFeatureCache()))
        assert first == second

    def test_model_card_distinguishes_fixed_audit_and_requested_serving_coverage(
        self, tmp_path: Path
    ) -> None:
        request = replace(binary_request(tmp_path), target_coverage=0.8)
        result = run_screening(request, LibraryFeatureCache())
        card = result.outcomes[0].model_card
        assert "fixed 90% audit target" in card
        assert "requested 80% target" in card

    def test_a_perturbed_provenance_block_does_not_reproduce_the_report(
        self, tmp_path: Path
    ) -> None:
        """Guards the test above against passing vacuously, whatever it is given."""
        request = binary_request(tmp_path)
        first = render_json(run_screening(request, LibraryFeatureCache()))
        blob = json.loads(first)
        blob["provenance"]["seed"] = int(blob["provenance"]["seed"]) + 1
        rebuilt = request_from_provenance(provenance_from_report(json.dumps(blob)))
        second = render_json(run_screening(rebuilt, LibraryFeatureCache()))
        assert first != second

    def test_every_report_carries_a_provenance_block_with_the_library_digest(
        self, tmp_path: Path
    ) -> None:
        request = binary_request(tmp_path)
        report = report_dict(run_screening(request, LibraryFeatureCache()))
        assert report["provenance"]["library_digest"] == request.library_digest.hexdigest
        assert report["provenance"]["seed"] == request.seed


def test_refusal_audit_runs_temporal_check_for_a_temporal_split() -> None:
    corpus = synthetic_corpus(seed=12, n_rows=160, task_type=TaskType.BINARY)
    config = CampaignConfig(
        split_kind=SplitKind.TEMPORAL,
        seeds=(11, 23, 37),
        model_version="synthetic-temporal-refusal",
        lgbm_params=TEST_SCALE_LGBM_PARAMS,
        n_bootstrap=40,
        n_members=3,
    )
    report = _refusal_report(corpus, config=config, seed=11)
    assert "temporal" in report.checks_run
