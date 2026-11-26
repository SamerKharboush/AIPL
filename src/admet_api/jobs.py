"""In-process asyncio job queue.  No broker, no clock, no random identifiers.

A JobId is the SHA-256 of the canonical submission (request content plus seed), so the
same submission is identifiable across runs and processes.  A failure is a reportable
outcome: refusals carry ``LeakageAuditError``'s message and the actual ``LeakageReport``
behind it, and unavailable branches carry the branch's own reason.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, NewType

from admet_api.screening import UnavailableEndpointError, derive_job_id
from trustbioeval.types import LeakageAuditError, LeakageReport

if TYPE_CHECKING:
    from collections.abc import Callable

    from admet_api.screening import ScreeningRequest, ScreeningResult

JobId = NewType("JobId", str)


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class JobNotReadyError(RuntimeError):
    """Polled before the job finished."""


class JobFailedError(RuntimeError):
    """Result requested from a failed job; the failure is attached."""

    def __init__(self, failure: JobFailure) -> None:
        super().__init__(failure.message)
        self.failure = failure


@dataclass(frozen=True)
class JobFailure:
    """Why a job failed.  A gate refusal is never collapsed into a bare 500."""

    code: str
    message: str
    exception_type: str | None = None
    endpoint: str | None = None
    leakage_report: LeakageReport | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "message": self.message,
            "exception_type": self.exception_type,
            "endpoint": self.endpoint,
            "leakage_report": (
                None
                if self.leakage_report is None
                else {
                    "findings": [
                        {
                            "kind": finding.kind,
                            "severity": finding.severity.value,
                            "message": finding.message,
                            "count": finding.count,
                            "examples": list(finding.examples),
                        }
                        for finding in self.leakage_report.findings
                    ],
                    "checks_run": list(self.leakage_report.checks_run),
                }
            ),
        }


@dataclass
class JobRecord:
    """Mutable queue state; replaced on transition so readers see a consistent view."""

    job_id: JobId
    state: JobState
    request: ScreeningRequest
    result: ScreeningResult | None = None
    failure: JobFailure | None = None


class JobQueue:
    """Bounded-concurrency in-process queue with deterministic ids and explicit failures."""

    def __init__(
        self,
        runner: Callable[[ScreeningRequest], ScreeningResult],
        *,
        max_workers: int = 2,
    ) -> None:
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        self.runner = runner
        self.max_workers = max_workers
        self._queue: asyncio.Queue[JobId] = asyncio.Queue()
        self._jobs: dict[JobId, JobRecord] = {}
        self._workers: list[asyncio.Task[None]] = []

    def _ensure_workers(self) -> None:
        while len(self._workers) < self.max_workers:
            self._workers.append(asyncio.create_task(self._worker(), name="admet-api-job-worker"))

    async def submit(self, request: ScreeningRequest) -> JobId:
        """Submit a request; submitting it twice yields the same JobId and no second job."""
        job_id = JobId(derive_job_id(request))
        if job_id in self._jobs:
            return job_id
        self._jobs[job_id] = JobRecord(job_id=job_id, state=JobState.QUEUED, request=request)
        self._queue.put_nowait(job_id)
        self._ensure_workers()
        return job_id

    def status(self, job_id: JobId) -> JobState:
        return self._require(job_id).state

    def record(self, job_id: JobId) -> JobRecord:
        return self._require(job_id)

    def result(self, job_id: JobId) -> ScreeningResult:
        record = self._require(job_id)
        if record.failure is not None:
            raise JobFailedError(record.failure)
        if record.result is None:
            raise JobNotReadyError(f"job {job_id} is {record.state.value}; no result yet")
        return record.result

    def _require(self, job_id: JobId) -> JobRecord:
        record = self._jobs.get(job_id)
        if record is None:
            raise KeyError(f"unknown job id: {job_id}")
        return record

    async def _worker(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                record = self._require(job_id)
                self._jobs[job_id] = JobRecord(
                    job_id=job_id, state=JobState.RUNNING, request=record.request
                )
                try:
                    result = await asyncio.to_thread(self.runner, record.request)
                except LeakageAuditError as exc:
                    report = getattr(exc, "report", None)
                    self._fail(
                        job_id,
                        JobFailure(
                            code="leakage_refusal",
                            message=str(exc),
                            exception_type=type(exc).__name__,
                            endpoint=getattr(exc, "endpoint", None),
                            leakage_report=report if isinstance(report, LeakageReport) else None,
                        ),
                    )
                except UnavailableEndpointError as exc:
                    self._fail(
                        job_id,
                        JobFailure(
                            code="unavailable_endpoint",
                            message=str(exc),
                            exception_type=type(exc).__name__,
                            endpoint=exc.endpoint,
                        ),
                    )
                except Exception as exc:  # recorded verbatim, never swallowed
                    self._fail(
                        job_id,
                        JobFailure(
                            code="internal_error",
                            message=f"{type(exc).__name__}: {exc}",
                            exception_type=type(exc).__name__,
                        ),
                    )
                else:
                    current = self._require(job_id)
                    self._jobs[job_id] = JobRecord(
                        job_id=job_id,
                        state=JobState.SUCCEEDED,
                        request=current.request,
                        result=result,
                    )
            finally:
                self._queue.task_done()

    def _fail(self, job_id: JobId, failure: JobFailure) -> None:
        record = self._require(job_id)
        self._jobs[job_id] = JobRecord(
            job_id=job_id,
            state=JobState.FAILED,
            request=record.request,
            failure=failure,
        )
