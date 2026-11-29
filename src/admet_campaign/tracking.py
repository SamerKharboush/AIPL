"""MLflow tracking at the campaign boundary.

No chemistry and no metrics live here: this module only records what
``admet_campaign.runner`` already decided.  The tracking URI is always a local directory;
no external tracking server and no network are reachable from this code.  Tracking is
injected explicitly, so library code and its tests are not forced to open an MLflow run.

Every metric is logged with its bootstrap bounds as separate metrics.  A bare value is
never logged, because a metric without an interval would break docs/SPEC.md non-negotiable 3.
A refusal is logged as its own run with the reason verbatim, never dropped.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from admet_campaign.runner import CampaignConfig, EndpointRecord, RefusalRecord, RepairTrace
    from trustbioeval.types import LeakageReport

EXPERIMENT_NAME = "admet-platform"
"""Single fixed experiment.  No config flag can redirect it to another experiment."""

_ANALYTICS_OPT_OUT = "MLFLOW_ENABLE_ANALYTICS_OPT_OUT"
_ALLOW_FILE_STORE = "MLFLOW_ALLOW_FILE_STORE"
_AGENT_HINT_OFF = "MLFLOW_DISABLE_AGENT_HINT"
_INVALID_METRIC_CHAR = re.compile(r"[^A-Za-z0-9_.\- /]")


def _metric_key(name: str) -> str:
    """MLflow forbids brackets and '='; per-class metric names contain both.

    The unsanitized name is logged as a param, so the exact metric identity is never
    lost. Only the MLflow key is rewritten.
    """
    return _INVALID_METRIC_CHAR.sub("_", name)


def tracking_dir() -> Path:
    """Local file store directory.  Only a path is accepted, never a server URI."""
    configured = os.environ.get("ADMET_MLFLOW_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / "mlruns"


def configure_tracking_env() -> None:
    """Set MLflow's environment before it is imported anywhere.

    Two of these only take effect at import time - the analytics opt-out and the agent
    hint - so every path that imports ``mlflow`` must call this first, not just the one
    that opens a run.  Keeping it in one function is why ``admet_api.require_tracking``
    can import mlflow for its availability check without printing a startup banner.
    """
    os.environ.setdefault(_ANALYTICS_OPT_OUT, "true")
    os.environ[_ALLOW_FILE_STORE] = "true"
    os.environ.setdefault(_AGENT_HINT_OFF, "1")


def mlflow_client() -> Any:
    """Configure the local file-backed store and return the ``mlflow`` module."""
    configure_tracking_env()
    import mlflow  # lazy: serving the API does not require the tracking group

    directory = tracking_dir()
    directory.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(directory.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)
    return mlflow


class CampaignTracker(Protocol):
    """The only tracking surface the campaign runner is allowed to see."""

    def record(self, record: EndpointRecord, *, config: CampaignConfig) -> None: ...

    def refusal(self, record: RefusalRecord, *, config: CampaignConfig) -> None: ...


class MLflowCampaignTracker:
    """File-backed implementation of :class:`CampaignTracker`."""

    def _log_common(
        self,
        mlflow: Any,
        *,
        endpoint_name: str,
        task: str,
        split_kind: str,
        seed: int,
        model_version: str,
        digest_algorithm: str,
        digest_hex: str,
        n_rows: int,
        config: CampaignConfig,
    ) -> None:
        params: dict[str, Any] = {
            "endpoint": endpoint_name,
            "task": task,
            "split_kind": split_kind,
            "seed": seed,
            "seeds": ",".join(str(value) for value in config.seeds),
            "model_version": model_version,
            "dataset_digest_algorithm": digest_algorithm,
            "dataset_digest": digest_hex,
            "dataset_rows": n_rows,
            "n_bootstrap": config.n_bootstrap,
            "n_members": config.n_members,
            "lgbm_params": json.dumps(config.lgbm_params, sort_keys=True),
            "test_fraction": config.test_fraction,
            "validation_fraction": config.validation_fraction,
            "calibration_fraction": config.calibration_fraction,
            "fingerprint_bits": config.fingerprint_bits,
            "near_duplicate_threshold": config.near_duplicate_threshold,
            "repair_leakage": config.repair_leakage,
            "max_repair_fraction": config.max_repair_fraction,
            "feature_builder": (
                getattr(config.feature_builder, "func", config.feature_builder).__name__
            ),
        }
        for name, value in params.items():
            mlflow.log_param(name, value)

    @staticmethod
    def _log_leakage(mlflow: Any, report: LeakageReport) -> None:
        mlflow.log_param("leakage_checks_run", ",".join(report.checks_run))
        mlflow.log_param("leakage_finding_count", len(report.findings))
        mlflow.set_tag(
            "leakage_findings",
            json.dumps(
                [
                    {
                        "kind": finding.kind,
                        "severity": finding.severity.value,
                        "count": finding.count,
                        "message": finding.message,
                    }
                    for finding in report.findings
                ],
                sort_keys=True,
            ),
        )
        for index, finding in enumerate(report.findings):
            mlflow.log_param(f"leakage_finding_{index}_kind", finding.kind)
            mlflow.log_param(f"leakage_finding_{index}_severity", finding.severity.value)
            mlflow.log_param(f"leakage_finding_{index}_count", finding.count)

    @staticmethod
    def _log_repair(mlflow: Any, repair: RepairTrace | None) -> None:
        if repair is None:
            mlflow.set_tag("repair.status", "not_recorded")
            return

        payload = {
            "enabled": repair.enabled,
            "attempted": repair.attempted,
            "applied": repair.applied,
            "status": repair.status,
            "n_test_before": repair.n_test_before,
            "n_test_after": repair.n_test_after,
            "removed_test_rows": (
                repair.n_test_before - repair.n_test_after if repair.applied else 0
            ),
            "candidate_removed_test_rows": len(repair.removed_test_indices),
            "removed_test_indices": list(repair.removed_test_indices),
            "removed_by_reason": dict(repair.removed_by_reason),
            "fraction_removed": repair.fraction_removed,
            "max_repair_fraction": repair.max_repair_fraction,
            "pre_repair_findings": [
                {
                    "kind": finding.kind,
                    "severity": finding.severity.value,
                    "count": finding.count,
                    "message": finding.message,
                }
                for finding in repair.pre_repair_findings
            ],
        }
        mlflow.set_tag("repair.status", repair.status)
        mlflow.set_tag("repair.enabled", str(repair.enabled).lower())
        mlflow.set_tag("repair.attempted", str(repair.attempted).lower())
        mlflow.set_tag("repair.applied", str(repair.applied).lower())
        mlflow.log_dict(payload, "repair_trace.json")

    def record(self, record: EndpointRecord, *, config: CampaignConfig) -> None:
        mlflow = mlflow_client()
        with mlflow.start_run(run_name=f"{record.endpoint_name}:seed={record.seed}"):
            mlflow.set_tag("run.outcome", "gated")
            self._log_common(
                mlflow,
                endpoint_name=record.endpoint_name,
                task=record.task,
                split_kind=record.split_kind,
                seed=record.seed,
                model_version=record.model_version,
                digest_algorithm=record.digest.algorithm,
                digest_hex=record.digest.hexdigest,
                n_rows=record.digest.n_rows,
                config=config,
            )
            mlflow.log_param("branch_artifact_version", record.branch_artifact_version)
            for index, metric in enumerate(record.result.metrics):
                key = _metric_key(metric.name)
                mlflow.log_param(f"metric_{index}_name", metric.name)
                mlflow.log_metric(key, metric.value)
                mlflow.log_metric(f"{key}.ci_low", metric.ci_low)
                mlflow.log_metric(f"{key}.ci_high", metric.ci_high)
            self._log_leakage(mlflow, record.result.leakage_report)
            self._log_repair(mlflow, record.repair)

    def refusal(self, record: RefusalRecord, *, config: CampaignConfig) -> None:
        mlflow = mlflow_client()
        with mlflow.start_run(run_name=f"{record.endpoint_name}:seed={record.seed}:refused"):
            mlflow.set_tag("run.outcome", "refused")
            mlflow.set_tag("refusal.reason", record.reason)
            self._log_common(
                mlflow,
                endpoint_name=record.endpoint_name,
                task=record.task,
                split_kind=record.split_kind,
                seed=record.seed,
                model_version=record.model_version,
                digest_algorithm=record.digest.algorithm,
                digest_hex=record.digest.hexdigest,
                n_rows=record.digest.n_rows,
                config=config,
            )
            self._log_repair(mlflow, record.repair)


__all__ = [
    "EXPERIMENT_NAME",
    "CampaignTracker",
    "MLflowCampaignTracker",
    "configure_tracking_env",
    "mlflow_client",
    "tracking_dir",
]
