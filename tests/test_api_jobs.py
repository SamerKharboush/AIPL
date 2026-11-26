"""Job queue tests: deterministic ids, and refusals that reach the caller intact.

A gate refusal is a reportable outcome, not an internal error.  The tests below assert
that a ``LeakageAuditError`` arrives at the caller carrying the actual ``LeakageReport``
behind it, because a refusal collapsed into a bare 500 would hide exactly the finding this
project exists to surface.

The queue is asyncio, and the suite has no asyncio plugin, so each test drives one
``asyncio.run`` over a coroutine that submits and then drains the queue.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from admet_api.jobs import (
    JobFailedError,
    JobId,
    JobNotReadyError,
    JobQueue,
    JobState,
)
from admet_api.screening import (
    ScreeningLeakageRefusalError,
    ScreeningRequest,
    UnavailableEndpointError,
    derive_job_id,
)
from tests.fixtures.synthetic_screening import BINARY_ENDPOINT, binary_request
from trustbioeval.types import LeakageFinding, LeakageReport, Severity

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from admet_api.screening import ScreeningResult


def _report() -> LeakageReport:
    return LeakageReport(
        findings=[
            LeakageFinding(
                kind="structure_key_crossing",
                severity=Severity.CRITICAL,
                message="2 Structure Key(s) cross the split boundary",
                count=2,
                examples=["KEY-A", "KEY-B"],
            )
        ],
        checks_run=("structure_key_crossing",),
    )


def _drain(
    request: ScreeningRequest,
    runner: Callable[[ScreeningRequest], ScreeningResult],
) -> JobQueue:
    """Submit one request, wait for the worker to finish it, and return the queue."""

    async def go() -> JobQueue:
        queue = JobQueue(runner=runner, max_workers=1)
        await queue.submit(request)
        await asyncio.wait_for(queue._queue.join(), timeout=30)
        return queue

    return asyncio.run(go())


class TestJobIdsAreDerivedFromContent:
    def test_the_same_submission_yields_the_same_id(self, tmp_path: Path) -> None:
        request = binary_request(tmp_path)
        assert derive_job_id(request) == derive_job_id(request)

    def test_a_different_seed_yields_a_different_id(self, tmp_path: Path) -> None:
        request = binary_request(tmp_path)
        assert derive_job_id(request) != derive_job_id(replace(request, seed=request.seed + 1))

    def test_a_different_library_yields_a_different_id(self, tmp_path: Path) -> None:
        request = binary_request(tmp_path)
        shorter = replace(request, library_smiles=request.library_smiles[:-1])
        assert derive_job_id(request) != derive_job_id(shorter)

    def test_the_id_is_not_random_and_not_a_clock(self, tmp_path: Path) -> None:
        """Two ids computed in the same process must not differ, as a uuid4 would."""
        request = binary_request(tmp_path)
        ids = {derive_job_id(request) for _ in range(5)}
        assert len(ids) == 1

    def test_resubmitting_an_identical_request_does_not_start_a_second_job(
        self, tmp_path: Path
    ) -> None:
        request = binary_request(tmp_path)
        runs: list[int] = []

        def runner(_: ScreeningRequest) -> ScreeningResult:
            runs.append(1)
            raise RuntimeError("deliberate: the result is not what this test measures")

        async def go() -> int:
            queue = JobQueue(runner=runner, max_workers=1)
            first = await queue.submit(request)
            await asyncio.wait_for(queue._queue.join(), timeout=30)
            second = await queue.submit(request)
            await asyncio.wait_for(queue._queue.join(), timeout=30)
            assert first == second
            return len(runs)

        assert asyncio.run(go()) == 1


class TestARefusalReachesTheCaller:
    def test_a_leakage_refusal_carries_its_report(self, tmp_path: Path) -> None:
        request = binary_request(tmp_path)
        report = _report()

        def runner(_: ScreeningRequest) -> ScreeningResult:
            raise ScreeningLeakageRefusalError(
                "endpoint refused", endpoint=BINARY_ENDPOINT, report=report
            )

        queue = _drain(request, runner)
        record = queue.record(JobId(derive_job_id(request)))

        assert record.state is JobState.FAILED
        assert record.failure is not None
        assert record.failure.code == "leakage_refusal"
        assert record.failure.endpoint == BINARY_ENDPOINT
        assert record.failure.leakage_report is report

    def test_the_findings_survive_serialization(self, tmp_path: Path) -> None:
        """The caller sees the finding itself, not just that something was refused."""
        request = binary_request(tmp_path)

        def runner(_: ScreeningRequest) -> ScreeningResult:
            raise ScreeningLeakageRefusalError(
                "endpoint refused", endpoint=BINARY_ENDPOINT, report=_report()
            )

        queue = _drain(request, runner)
        blob = queue.record(JobId(derive_job_id(request))).failure
        assert blob is not None
        payload = blob.to_dict()
        findings = payload["leakage_report"]["findings"]  # type: ignore[index]
        assert findings[0]["kind"] == "structure_key_crossing"
        assert findings[0]["severity"] == "critical"
        assert findings[0]["examples"] == ["KEY-A", "KEY-B"]

    def test_requesting_the_result_of_a_refused_job_raises_with_the_failure(
        self, tmp_path: Path
    ) -> None:
        request = binary_request(tmp_path)

        def runner(_: ScreeningRequest) -> ScreeningResult:
            raise ScreeningLeakageRefusalError(
                "endpoint refused", endpoint=BINARY_ENDPOINT, report=_report()
            )

        queue = _drain(request, runner)
        with pytest.raises(JobFailedError) as caught:
            queue.result(JobId(derive_job_id(request)))
        assert caught.value.failure.code == "leakage_refusal"

    def test_an_unavailable_branch_is_reported_with_its_own_reason(self, tmp_path: Path) -> None:
        request = binary_request(tmp_path)

        def runner(_: ScreeningRequest) -> ScreeningResult:
            raise UnavailableEndpointError(BINARY_ENDPOINT, "torch is not installed")

        queue = _drain(request, runner)
        failure = queue.record(JobId(derive_job_id(request))).failure
        assert failure is not None
        assert failure.code == "unavailable_endpoint"
        assert "torch is not installed" in failure.message

    def test_an_unexpected_error_is_recorded_verbatim_and_not_swallowed(
        self, tmp_path: Path
    ) -> None:
        request = binary_request(tmp_path)

        def runner(_: ScreeningRequest) -> ScreeningResult:
            raise ZeroDivisionError("a genuinely unexpected failure")

        queue = _drain(request, runner)
        failure = queue.record(JobId(derive_job_id(request))).failure
        assert failure is not None
        assert failure.code == "internal_error"
        assert failure.exception_type == "ZeroDivisionError"
        assert "a genuinely unexpected failure" in failure.message


class TestQueueMechanics:
    def test_an_unknown_job_id_is_a_key_error(self) -> None:
        queue = JobQueue(runner=lambda _: pytest.fail("must not run"), max_workers=1)
        with pytest.raises(KeyError, match="unknown job id"):
            queue.status(JobId("nope"))

    def test_a_queue_needs_at_least_one_worker(self) -> None:
        with pytest.raises(ValueError, match="max_workers must be >= 1"):
            JobQueue(runner=lambda _: pytest.fail("must not run"), max_workers=0)

    def test_polling_before_completion_is_not_an_empty_result(self, tmp_path: Path) -> None:
        """A not-ready job must say so rather than return a hollow report."""
        request = binary_request(tmp_path)

        from admet_api.jobs import JobRecord

        async def check() -> None:
            queue = JobQueue(runner=lambda _: pytest.fail("must not run"), max_workers=1)
            job_id = JobId(derive_job_id(request))
            queue._jobs[job_id] = JobRecord(job_id=job_id, state=JobState.QUEUED, request=request)
            with pytest.raises(JobNotReadyError, match="no result yet"):
                queue.result(job_id)

        asyncio.run(check())
