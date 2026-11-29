"""MLflow boundary tests: local store, CIs on every metric, refusals recorded.

The wiring lives in ``admet_campaign.tracking`` and ``admet_api.tracking``.  No test
here imports a tracking call from the numeric packages, which is the architectural rule
these files exist to protect.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from admet_api.screening import ScreeningRequest
from admet_api.tracking import tracked_screening
from admet_campaign.runner import CampaignConfig, EndpointRecord, RefusalRecord, RepairTrace
from admet_campaign.tracking import (
    EXPERIMENT_NAME,
    MLflowCampaignTracker,
    mlflow_client,
)
from chemops.features import ecfp_counts
from chemops.identity import structure_key
from chemops.standardize import standardize
from chemops.types import SplitKind
from tests.fixtures.lgbm_params import TEST_SCALE_LGBM_PARAMS
from tests.fixtures.synthetic_screening import binary_request
from trustbioeval.audit import audit_split
from trustbioeval.digest import dataset_digest
from trustbioeval.types import (
    DatasetDigest,
    EvaluationResult,
    LeakageAuditError,
    LeakageFinding,
    LeakageReport,
    MetricValue,
    Severity,
)


@pytest.fixture
def local_tracking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Every test gets its own file-backed store; no server is contacted."""
    monkeypatch.setenv("ADMET_MLFLOW_DIR", str(tmp_path / "mlruns"))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://example.invalid")
    mlflow = mlflow_client()
    mlflow.end_run()
    return mlflow


def _config(*, repair_leakage: bool = False) -> CampaignConfig:
    return CampaignConfig(
        split_kind=SplitKind.SCAFFOLD,
        seeds=(17, 18, 19),
        model_version="tracking-test-v0",
        lgbm_params=TEST_SCALE_LGBM_PARAMS,
        feature_builder=ecfp_counts,
        n_bootstrap=40,
        repair_leakage=repair_leakage,
    )


def _record() -> EndpointRecord:
    digest = DatasetDigest(algorithm="sha256", hexdigest="a" * 64, n_rows=100)
    report = LeakageReport(
        findings=[
            LeakageFinding(
                kind="scaffold_overlap",
                severity=Severity.WARNING,
                message="synthetic warning for the tracking test",
                count=1,
            )
        ],
        checks_run=("structure_key", "near_duplicate", "scaffold"),
    )
    result = EvaluationResult(
        metrics=[MetricValue(name="auroc", value=0.5, ci_low=0.4, ci_high=0.6, n_bootstrap=40)],
        digest=digest,
        leakage_report=report,
        split_kind="scaffold",
        seed=17,
        model_version="tracking-test-v0",
    )
    return EndpointRecord(
        endpoint_name="synthetic_binary_property",
        task="binary",
        split_kind="scaffold",
        seed=17,
        model_version="tracking-test-v0",
        lgbm_params=TEST_SCALE_LGBM_PARAMS,
        digest=digest,
        branch_artifact_version="lightgbm-test-v0",
        result=result,
    )


def _runs(mlflow: Any) -> list[Any]:
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None
    return mlflow.search_runs(experiment_ids=[experiment.experiment_id], output_format="list")


class TestLocalFileStore:
    def test_tracking_uri_is_a_local_directory_not_an_external_server(
        self, local_tracking: Any, tmp_path: Path
    ) -> None:
        assert local_tracking.get_tracking_uri() == (tmp_path / "mlruns").as_uri()
        assert (tmp_path / "mlruns").is_dir()

    def test_environment_tracking_uri_is_ignored(self, local_tracking: Any) -> None:
        """A server URL in the environment cannot redirect tracking off-box."""
        assert not local_tracking.get_tracking_uri().startswith("http")


class TestGatedRunLogging:
    def test_every_metric_is_logged_with_its_ci_bounds(self, local_tracking: Any) -> None:
        MLflowCampaignTracker().record(_record(), config=_config())
        runs = _runs(local_tracking)
        assert len(runs) == 1
        metrics = runs[0].data.metrics
        assert {"auroc", "auroc.ci_low", "auroc.ci_high"} <= set(metrics)
        assert metrics["auroc.ci_low"] < metrics["auroc"] < metrics["auroc.ci_high"]
        for name in metrics:
            if not name.endswith((".ci_low", ".ci_high")):
                assert f"{name}.ci_low" in metrics
                assert f"{name}.ci_high" in metrics

    def test_per_class_metric_names_are_sanitized_without_losing_identity(
        self, local_tracking: Any
    ) -> None:
        record = _record()
        result = replace(
            record.result,
            metrics=[
                MetricValue(
                    name="conformal_coverage[class=0]",
                    value=0.9,
                    ci_low=0.8,
                    ci_high=1.0,
                    n_bootstrap=40,
                )
            ],
        )
        MLflowCampaignTracker().record(replace(record, result=result), config=_config())
        run = _runs(local_tracking)[0]
        metrics = run.data.metrics
        assert "conformal_coverage_class_0_" in metrics
        assert "conformal_coverage_class_0_.ci_low" in metrics
        assert run.data.params["metric_0_name"] == "conformal_coverage[class=0]"

    def test_provenance_and_leakage_findings_are_logged(self, local_tracking: Any) -> None:
        MLflowCampaignTracker().record(_record(), config=_config())
        run = _runs(local_tracking)[0]
        params = run.data.params
        assert params["dataset_digest"] == "a" * 64
        assert params["seed"] == "17"
        assert params["split_kind"] == "scaffold"
        assert params["model_version"] == "tracking-test-v0"
        assert params["dataset_rows"] == "100"
        assert params["n_bootstrap"] == "40"
        assert params["lgbm_params"] == json.dumps(TEST_SCALE_LGBM_PARAMS, sort_keys=True)
        assert params["seeds"] == "17,18,19"
        assert run.data.tags["run.outcome"] == "gated"
        assert "scaffold_overlap" in run.data.tags["leakage_findings"]
        assert params["leakage_finding_0_severity"] == "warning"
        assert params["leakage_checks_run"] == "structure_key,near_duplicate,scaffold"

    def test_repair_configuration_and_trace_are_logged_as_provenance(
        self, local_tracking: Any
    ) -> None:
        trace = RepairTrace(
            enabled=True,
            attempted=True,
            applied=True,
            status="repaired",
            n_test_before=32,
            n_test_after=31,
            removed_test_indices=(7,),
            removed_by_reason={"near_duplicate": 1, "scaffold_shared": 0},
            pre_repair_findings=(
                LeakageFinding(
                    kind="near_duplicate",
                    severity=Severity.WARNING,
                    message="planted crossing",
                    count=1,
                ),
            ),
            max_repair_fraction=0.1,
        )
        MLflowCampaignTracker().record(
            replace(_record(), repair=trace),
            config=_config(repair_leakage=True),
        )
        run = _runs(local_tracking)[0]
        assert run.data.params["repair_leakage"] == "True"
        assert run.data.params["max_repair_fraction"] == "0.1"
        assert run.data.tags["repair.status"] == "repaired"
        assert run.data.tags["repair.applied"] == "true"

        from mlflow import MlflowClient

        artifact = MlflowClient(tracking_uri=local_tracking.get_tracking_uri()).download_artifacts(
            run.info.run_id, "repair_trace.json"
        )
        payload = json.loads(Path(artifact).read_text(encoding="utf-8"))
        assert payload["removed_test_indices"] == [7]
        assert payload["removed_by_reason"] == {"near_duplicate": 1, "scaffold_shared": 0}
        assert payload["pre_repair_findings"][0]["message"] == "planted crossing"


class TestRefusalLogging:
    def test_a_campaign_refusal_is_logged_with_its_reason(self, local_tracking: Any) -> None:
        refusal = RefusalRecord(
            endpoint_name="synthetic_binary_property",
            task="binary",
            split_kind="scaffold",
            seed=17,
            model_version="tracking-test-v0",
            digest=DatasetDigest(algorithm="sha256", hexdigest="b" * 64, n_rows=100),
            reason="Split has leakage findings at or above warning: planted crossing",
        )
        repair = RepairTrace(
            enabled=True,
            attempted=True,
            applied=False,
            status="cap_refused",
            n_test_before=32,
            n_test_after=32,
            removed_test_indices=(1, 4, 9, 15, 20),
            removed_by_reason={"near_duplicate": 5, "scaffold_shared": 0},
            pre_repair_findings=(),
            max_repair_fraction=0.1,
        )
        refusal = replace(refusal, repair=repair)
        MLflowCampaignTracker().refusal(refusal, config=_config(repair_leakage=True))
        runs = _runs(local_tracking)
        assert len(runs) == 1
        assert runs[0].data.tags["run.outcome"] == "refused"
        assert runs[0].data.tags["refusal.reason"] == refusal.reason
        assert runs[0].data.tags["repair.status"] == "cap_refused"
        assert runs[0].data.params["repair_leakage"] == "True"
        from mlflow import MlflowClient

        artifact = MlflowClient(tracking_uri=local_tracking.get_tracking_uri()).download_artifacts(
            runs[0].info.run_id, "repair_trace.json"
        )
        payload = json.loads(Path(artifact).read_text(encoding="utf-8"))
        assert payload["candidate_removed_test_rows"] == 5
        assert payload["removed_test_rows"] == 0

    def test_a_screened_refusal_is_logged_and_reraised(
        self, local_tracking: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import admet_api.tracking as api_tracking

        reason = "Split has leakage findings at or above warning: planted crossing"

        def _refusing_runner(request: ScreeningRequest, cache: Any, *, tracker: Any) -> None:
            raise LeakageAuditError(reason)

        monkeypatch.setattr(api_tracking, "run_screening", _refusing_runner)
        request = binary_request(tmp_path)
        with pytest.raises(LeakageAuditError, match="planted crossing"):
            tracked_screening(request, object())  # type: ignore[arg-type]

        runs = _runs(local_tracking)
        assert len(runs) == 1
        assert runs[0].data.tags["run.outcome"] == "refused"
        assert runs[0].data.tags["refusal.reason"] == reason
        assert runs[0].data.params["library_digest"] == request.library_digest.hexdigest


class TestNoTrackingLeakIntoNumericPackages:
    def test_audit_and_gate_modules_never_import_mlflow(self) -> None:
        import admet_models
        import chemops
        import trustbioeval
        import trustbioeval.audit
        import trustbioeval.gate

        for module in (chemops, trustbioeval, trustbioeval.audit, trustbioeval.gate, admet_models):
            assert not hasattr(module, "mlflow")

    def test_audit_inputs_are_real_chemistry_not_a_stub(self) -> None:
        """Guard the planted-leak fixture used by the refusal tests against drifting."""
        molecule = standardize("CC(=O)Oc1ccccc1C(=O)O")
        assert not hasattr(molecule, "reason")
        report = audit_split(
            [structure_key(molecule.structure)],
            [structure_key(molecule.structure)],
        )
        assert any(finding.kind == "structure_key_crossing_full" for finding in report.findings)
        assert dataset_digest(["CC(=O)Oc1ccccc1C(=O)O"]).n_rows == 1
