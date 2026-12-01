"""FastAPI serving layer.

Authentication is a stub only: it is not implemented and no route here enforces it.
Uploads are JSON CSV text (no ``python-multipart`` dependency).  Every successful JSON
response carries a provenance block, and every report statement is emitted by the
renderers rather than by a caller-supplied flag.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from admet_api.features import LibraryFeatureCache
from admet_api.jobs import JobId, JobQueue, JobState
from admet_api.provenance import API_VERSION, EndpointProvenance, Provenance, environment_block
from admet_api.screening import (
    EndpointSpec,
    ScreeningRequest,
    UnavailableEndpointError,
    _branch_class,
    branch_unavailable_reason,
    derive_job_id,
)
from admet_api.screening_report import get_renderer, report_dict
from admet_api.tracking import require_tracking, tracked_screening
from admet_models.types import TaskType
from chemops.types import SplitKind
from trustbioeval.digest import dataset_digest
from trustbioeval.types import DatasetDigest

if TYPE_CHECKING:
    from admet_api.screening import ScreeningResult

MAX_LIBRARY_ROWS = 10_000
"""SPEC.md §2 item 1: submissions above this limit are rejected with a stated limit."""

SMILES_COLUMN = "smiles"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LibraryUploadRequest(_StrictModel):
    csv_text: str = Field(description="CSV text with a 'smiles' column")
    name: str | None = Field(default=None, description="Optional label; not part of the digest")


class LibraryResponse(_StrictModel):
    library_digest: str
    validation_summary: dict[str, Any]
    provenance: dict[str, Any]


class CuratedEndpointResponse(_StrictModel):
    name: str
    task_type: Literal["binary", "regression"]
    training_csv: str
    expected_digest: str
    date_column: str | None
    lgbm_params: dict[str, int | float] | None


class EndpointRequest(_StrictModel):
    name: str
    task_type: Literal["binary", "regression"]
    branch: Literal["branch_a", "branch_b", "branch_c"]
    training_csv: str = Field(description="Path to the labelled, pinned training CSV")
    expected_digest: str = Field(description="Required SHA-256 pin for the training corpus")
    date_column: str | None = Field(default=None, description="ISO date column, if present")


class ScreeningJobRequest(_StrictModel):
    library_digest: str
    seed: int
    split_kind: Literal["random", "scaffold", "temporal"]
    target_coverage: float
    endpoints: list[EndpointRequest]
    weights: dict[str, float]
    model_version: str
    lgbm_params: dict[str, Any]
    n_members: int
    n_bootstrap: int


class JobSubmitResponse(_StrictModel):
    job_id: str
    state: str
    provenance: dict[str, Any]


class JobStatusResponse(_StrictModel):
    job_id: str
    state: str
    failure: dict[str, Any] | None
    provenance: dict[str, Any]
    result_available: bool


class ReportJsonResponse(_StrictModel):
    job_id: str
    provenance: dict[str, Any]
    report: dict[str, Any]


class VersionResponse(_StrictModel):
    api_version: str
    uv_lock_sha256: str
    package_versions: dict[str, str]
    auth: str
    provenance: dict[str, Any]


class HealthResponse(_StrictModel):
    status: str
    auth: str
    provenance: dict[str, Any]


def _curated_endpoints() -> list[CuratedEndpointResponse]:
    root = Path(__file__).resolve().parents[2]
    benchmark_dir = root / "docs" / "benchmark"
    manifest_path = benchmark_dir / "curation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    endpoints: list[CuratedEndpointResponse] = []
    for item in manifest["endpoints"]:
        name = str(item["endpoint"])
        capacity: dict[str, int | float] | None = None
        for result_path in sorted((benchmark_dir / "results").glob(f"{name}.*.json")):
            result = json.loads(result_path.read_text(encoding="utf-8"))
            selected = result.get("capacity_selected_by_nested_cv")
            if selected is not None:
                capacity = {
                    key: selected[key] for key in ("n_estimators", "num_leaves", "learning_rate")
                }
                break
        endpoints.append(
            CuratedEndpointResponse(
                name=name,
                task_type=item["task"],
                training_csv=item["csv"],
                expected_digest=item["dataset_digest"],
                date_column="date" if item["dates_present"] else None,
                lgbm_params=capacity,
            )
        )
    return endpoints


class LibraryStore:
    """In-memory library registry keyed by dataset digest (no broker, no database)."""

    def __init__(self) -> None:
        self._by_digest: dict[str, tuple[DatasetDigest, tuple[str, ...]]] = {}

    def put(self, digest: DatasetDigest, smiles: tuple[str, ...]) -> None:
        self._by_digest[digest.hexdigest] = (digest, smiles)

    def get(self, digest: str) -> tuple[DatasetDigest, tuple[str, ...]]:
        if digest not in self._by_digest:
            raise KeyError(f"unknown library digest: {digest}")
        return self._by_digest[digest]


def _parse_library(csv_text: str) -> tuple[str, ...]:
    reader = csv.DictReader(io.StringIO(csv_text))
    if reader.fieldnames is None or SMILES_COLUMN not in reader.fieldnames:
        raise ValueError(f"library CSV needs a {SMILES_COLUMN!r} column")
    rows: list[str] = []
    for line_no, raw in enumerate(reader, start=2):
        smiles = str(raw[SMILES_COLUMN] or "").strip()
        if not smiles:
            raise ValueError(f"line {line_no}: empty SMILES cell")
        rows.append(smiles)
        if len(rows) > MAX_LIBRARY_ROWS:
            raise ValueError(
                f"library exceeds the {MAX_LIBRARY_ROWS}-row limit stated in SPEC.md §2 item 1"
            )
    if not rows:
        raise ValueError("library CSV has no data rows")
    return tuple(rows)


def _environment_provenance() -> dict[str, Any]:
    lock_hash, versions = environment_block()
    return {
        "api_version": API_VERSION,
        "auth": "stub_only_unimplemented",
        "package_versions": {name: version for name, version in versions},
        "uv_lock_sha256": lock_hash,
    }


def _request_provenance(
    request: ScreeningRequest,
    *,
    job_id: str,
    fingerprint_bits: int,
    model_versions: tuple[tuple[str, str], ...] = (),
) -> dict[str, Any]:
    """Pre-run provenance for a submitted job.

    ``fingerprint_bits`` is passed in rather than read off the request because a
    ``ScreeningRequest`` deliberately does not carry a feature width: the width is whatever
    the library's cache envelope actually has (``screening.run_screening`` reads it the same
    way).  A caller-stated width could disagree with the matrix the model was fitted on,
    and provenance that names a width nothing used is worse than no field at all.
    """
    lock_hash, versions = environment_block()
    return Provenance(
        api_version=API_VERSION,
        uv_lock_sha256=lock_hash,
        package_versions=versions,
        library_digest=request.library_digest.hexdigest,
        library_smiles=request.library_smiles,
        seed=request.seed,
        split_kind=request.split_kind.value,
        target_coverage=request.target_coverage,
        endpoints=tuple(
            EndpointProvenance(
                name=spec.name,
                task_type=spec.task_type,
                branch=spec.branch,
                training_csv=spec.training_csv,
                expected_digest=spec.expected_digest,
                date_column=spec.date_column,
                digest=None,
            )
            for spec in request.endpoints
        ),
        weights=tuple(sorted(request.weights.items())),
        model_versions=model_versions,
        model_version_label=request.model_version,
        lgbm_params=dict(sorted(request.lgbm_params.items())),
        fingerprint_bits=fingerprint_bits,
        n_members=request.n_members,
        n_bootstrap=request.n_bootstrap,
        job_id=job_id,
    ).to_dict()


def create_app() -> FastAPI:
    """Build an app with its own cache, library store and in-process job queue."""
    # Refuse to start rather than fail every job later with a ModuleNotFoundError; see
    # admet_api.tracking.require_tracking for why tracking is mandatory here.
    require_tracking()
    app = FastAPI(title="ADMET screening API", version=API_VERSION)
    cache = LibraryFeatureCache()
    libraries = LibraryStore()
    queue = JobQueue(
        runner=lambda request: tracked_screening(request, cache),
        max_workers=2,
    )
    app.state.cache = cache
    app.state.libraries = libraries
    app.state.queue = queue

    def _cache_width(request: ScreeningRequest) -> int:
        """The feature width this library's cached envelope actually has.

        ``prepare`` returns the cached envelope for an already-uploaded library, so this is
        a dictionary hit rather than a second round of chemistry, and ``prepare`` has
        already refused any matrix that is not 2-D with one row per accepted structure.
        """
        envelope = cache.prepare(request.library_smiles, request.library_digest)
        return int(envelope.matrix.shape[1])

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            auth="stub_only_unimplemented",
            provenance=_environment_provenance(),
        )

    @app.get("/version", response_model=VersionResponse)
    async def version() -> VersionResponse:
        lock_hash, versions = environment_block()
        return VersionResponse(
            api_version=API_VERSION,
            uv_lock_sha256=lock_hash,
            package_versions={name: version for name, version in versions},
            auth="stub_only_unimplemented",
            provenance=_environment_provenance(),
        )

    @app.get("/curated-endpoints", response_model=list[CuratedEndpointResponse])
    async def curated_endpoints() -> list[CuratedEndpointResponse]:
        return _curated_endpoints()

    @app.post("/libraries", response_model=LibraryResponse)
    async def upload_library(payload: LibraryUploadRequest) -> LibraryResponse:
        try:
            smiles = _parse_library(payload.csv_text)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        digest = dataset_digest(smiles)
        envelope = await run_in_threadpool(cache.prepare, smiles, digest)
        libraries.put(digest, smiles)
        lock_hash, versions = environment_block()
        return LibraryResponse(
            library_digest=digest.hexdigest,
            validation_summary=envelope.validation_summary(),
            provenance={
                "api_version": API_VERSION,
                "uv_lock_sha256": lock_hash,
                "package_versions": {name: version for name, version in versions},
                "library_digest": digest.hexdigest,
                "library_smiles": list(smiles),
                "submission": "not_yet_submitted",
            },
        )

    @app.post("/jobs", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
    async def submit_job(payload: ScreeningJobRequest) -> JobSubmitResponse:
        for endpoint in payload.endpoints:
            branch = _branch_class(endpoint.branch)
            if not branch.is_available():
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "unavailable_endpoint",
                        "endpoint": endpoint.name,
                        "reason": branch_unavailable_reason(branch),
                    },
                )
        try:
            digest, smiles = libraries.get(payload.library_digest)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        try:
            request = ScreeningRequest(
                library_smiles=smiles,
                library_digest=digest,
                seed=payload.seed,
                split_kind=SplitKind(payload.split_kind),
                target_coverage=payload.target_coverage,
                endpoints=tuple(
                    EndpointSpec(
                        name=endpoint.name,
                        task_type=TaskType(endpoint.task_type),
                        branch=endpoint.branch,
                        training_csv=endpoint.training_csv,
                        expected_digest=endpoint.expected_digest,
                        date_column=endpoint.date_column,
                    )
                    for endpoint in payload.endpoints
                ),
                weights=dict(sorted(payload.weights.items())),
                model_version=payload.model_version,
                lgbm_params=payload.lgbm_params,
                n_members=payload.n_members,
                n_bootstrap=payload.n_bootstrap,
            )
        except (ValueError, UnavailableEndpointError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        job_id = await queue.submit(request)
        return JobSubmitResponse(
            job_id=job_id,
            state=JobState.QUEUED.value,
            provenance=_request_provenance(
                request, job_id=job_id, fingerprint_bits=_cache_width(request)
            ),
        )

    @app.get("/jobs/{job_id}", response_model=JobStatusResponse)
    async def job_status(job_id: str) -> JobStatusResponse:
        try:
            record = queue.record(JobId(job_id))
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        provenance = (
            record.result.provenance.to_dict()
            if record.result is not None
            else _request_provenance(
                record.request,
                job_id=job_id,
                fingerprint_bits=_cache_width(record.request),
            )
        )
        return JobStatusResponse(
            job_id=job_id,
            state=record.state.value,
            failure=None if record.failure is None else record.failure.to_dict(),
            provenance=provenance,
            result_available=record.result is not None,
        )

    def _ready_report(job_id: str) -> tuple[ScreeningResult, dict[str, Any]]:
        try:
            record = queue.record(JobId(job_id))
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        if record.failure is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail=record.failure.to_dict()
            )
        if record.result is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"code": "job_not_ready", "state": record.state.value},
            )
        return record.result, report_dict(record.result)

    @app.get("/jobs/{job_id}/report.json", response_model=ReportJsonResponse)
    async def report_json(job_id: str) -> ReportJsonResponse:
        result, report = _ready_report(job_id)
        return ReportJsonResponse(
            job_id=job_id,
            provenance=result.provenance.to_dict(),
            report=report,
        )

    @app.get("/jobs/{job_id}/report.html", response_class=HTMLResponse)
    async def report_html(job_id: str) -> HTMLResponse:
        result, _ = _ready_report(job_id)
        return HTMLResponse(get_renderer("html").render(result))

    @app.get("/jobs/{job_id}/report.pdf")
    async def report_pdf(job_id: str) -> Response:
        result, _ = _ready_report(job_id)
        renderer = get_renderer("pdf")
        if not renderer.is_available():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "unavailable_renderer",
                    "renderer": "pdf",
                    "reason": renderer.unavailable_reason(),
                },
            )
        return Response(content=renderer.render_bytes(result), media_type="application/pdf")

    return app


app = create_app()


__all__ = [
    "MAX_LIBRARY_ROWS",
    "LibraryStore",
    "create_app",
    "derive_job_id",
]
