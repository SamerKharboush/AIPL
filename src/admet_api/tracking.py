"""MLflow tracking at the API job boundary.

One screening job is tracked end to end: the campaign tracker logs each gated endpoint
(metrics with their CI bounds and leakage findings), and this module logs the submission
itself.  A gate refusal is logged with its reason and re-raised unchanged; the job queue
still turns it into the API's reportable failure.

Everything is local and file-backed.  No tracking concern crosses into ``chemops``,
``trustbioeval`` or ``admet_models``.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from admet_api.screening import derive_job_id, run_screening
from admet_campaign.tracking import (
    MLflowCampaignTracker,
    configure_tracking_env,
    mlflow_client,
)
from trustbioeval.types import LeakageAuditError

if TYPE_CHECKING:
    from admet_api.features import LibraryFeatureCache
    from admet_api.screening import ScreeningRequest, ScreeningResult


def _log_submission(mlflow: Any, request: ScreeningRequest, *, outcome: str) -> None:
    params: dict[str, Any] = {
        "job_id": derive_job_id(request),
        "library_digest": request.library_digest.hexdigest,
        "library_rows": len(request.library_smiles),
        "seed": request.seed,
        "split_kind": request.split_kind.value,
        "target_coverage": request.target_coverage,
        "model_version_label": request.model_version,
        "lgbm_params": json.dumps(request.lgbm_params, sort_keys=True),
        "n_members": request.n_members,
        "n_bootstrap": request.n_bootstrap,
        "endpoints": ",".join(sorted(spec.name for spec in request.endpoints)),
        "endpoint_digests": ",".join(
            f"{spec.name}={spec.expected_digest}"
            for spec in sorted(request.endpoints, key=lambda spec: spec.name)
        ),
        "weights": ",".join(f"{name}={value}" for name, value in sorted(request.weights.items())),
    }
    for name, value in params.items():
        mlflow.log_param(name, value)
    mlflow.set_tag("run.outcome", outcome)


def log_screening_refusal(request: ScreeningRequest, exc: LeakageAuditError) -> None:
    """Log a refused screening job with the exact reason; never a bare failure code."""
    mlflow = mlflow_client()
    with mlflow.start_run(run_name=f"screen:{derive_job_id(request)[:12]}:refused"):
        _log_submission(mlflow, request, outcome="refused")
        mlflow.set_tag("refusal.reason", str(exc))
        endpoint = getattr(exc, "endpoint", None)
        mlflow.set_tag("refusal.endpoint", "" if endpoint is None else str(endpoint))


def log_screening_success(request: ScreeningRequest, result: ScreeningResult) -> None:
    """Log the submission half of a successful screening run."""
    mlflow = mlflow_client()
    with mlflow.start_run(run_name=f"screen:{derive_job_id(request)[:12]}"):
        _log_submission(mlflow, request, outcome="succeeded")
        mlflow.log_param("fingerprint_bits", result.provenance.fingerprint_bits)
        mlflow.set_tag(
            "model_versions",
            ",".join(f"{name}={version}" for name, version in result.provenance.model_versions),
        )


class TrackingUnavailableError(RuntimeError):
    """MLflow is not installed, so the serving path cannot satisfy non-negotiable 5."""


def require_tracking() -> None:
    """Fail fast, and legibly, if the serving path cannot track its runs.

    ``mlflow`` is deliberately in the ``tracking`` dependency group rather than in
    ``[project] dependencies``: the four library packages must not drag a tracking stack
    into every environment that imports them (SPEC.md §3 - they are independently
    publishable).  The *serving deployment* is the opposite case, and ``Dockerfile.api``
    installs the group explicitly for exactly this reason.

    Without this check, a plain ``uv sync`` followed by ``uvicorn admet_api.app:app``
    starts cleanly and then fails every submitted job with a ``ModuleNotFoundError``
    reported as ``internal_error`` - the failure arrives per job, in the wrong vocabulary,
    after the library has already been standardized.  Running untracked instead is not an
    option: non-negotiable 5 requires every run to be MLflow-tracked, so the honest
    behaviour is to refuse to start and name the group that is missing.
    """
    configure_tracking_env()
    try:
        import mlflow  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised via a patched import
        raise TrackingUnavailableError(
            "admet_api requires MLflow on the serving path (docs/SPEC.md non-negotiable 5: "
            "every run is MLflow-tracked), but importing mlflow failed. Install the "
            "tracking group: `uv sync --group tracking`."
        ) from exc


def tracked_screening(request: ScreeningRequest, cache: LibraryFeatureCache) -> ScreeningResult:
    """The runner used by ``create_app``: tracking is mandatory on the serving path."""
    tracker = MLflowCampaignTracker()
    try:
        result = run_screening(request, cache, tracker=tracker)
    except LeakageAuditError as exc:
        log_screening_refusal(request, exc)
        raise
    log_screening_success(request, result)
    return result


__all__ = [
    "TrackingUnavailableError",
    "log_screening_refusal",
    "log_screening_success",
    "require_tracking",
    "tracked_screening",
]
