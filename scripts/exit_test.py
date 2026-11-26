"""PLAN.md Phase 5 exit test, as a runnable end-to-end check against a real API.

Two legs, both against a live uvicorn server on 127.0.0.1 started by this script:

1. A 10,000-row CSV goes in; a complete Screening Report comes out inside the measured
   Phase 5a threshold (imported, never invented here). Time is measured end to end.
2. The provenance block is read back out of that report, a submission is rebuilt from it
   with ``request_from_provenance``, a fresh API instance re-runs it, and the reports are
   compared byte for byte. A digest or byte mismatch is a hard failure.

A third, small-library guard perturbs one provenance field and asserts that regeneration
does *not* reproduce the report, so leg 2 cannot pass vacuously.

The planted out-of-domain UI leg is Phase 5b's
``src/admet_web/src/__tests__/outOfDomain.test.tsx``; it is not duplicated here.
"""

from __future__ import annotations

import itertools
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from admet_api.app import create_app
from admet_api.provenance import (
    Provenance,
    canonical_json,
    provenance_from_report,
)
from admet_api.screening import (
    MIN_BOOTSTRAP,
    EndpointSpec,
    ScreeningRequest,
    request_from_provenance,
)
from admet_api.screening_report import NOT_BENCHMARKED_STATEMENT, RESEARCH_STATEMENT
from admet_models.types import TaskType
from chemops.types import SplitKind
from tests.fixtures.lgbm_params import TEST_SCALE_LGBM_PARAMS
from tests.fixtures.synthetic_screening import (
    BINARY_ENDPOINT,
    library_csv,
    synthetic_library,
    write_training_corpus,
)
from tests.test_api_throughput import ONE_ENDPOINT_THRESHOLD_SECONDS, THROUGHPUT_ROWS
from trustbioeval.digest import dataset_digest


class ExitTestError(RuntimeError):
    """A leg of the Phase 5 exit test failed."""


class LocalAPI:
    """A real HTTP API on an ephemeral localhost port, with a fresh app per instance."""

    def __init__(self) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = int(probe.getsockname()[1])
        config = uvicorn.Config(create_app(), host="127.0.0.1", port=self.port, log_level="warning")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        # The upload endpoint standardizes all 10,000 rows synchronously. Derive the HTTP
        # timeout from the same measured threshold the throughput leg asserts against.
        self.client = httpx.Client(
            base_url=f"http://127.0.0.1:{self.port}",
            timeout=2.0 * ONE_ENDPOINT_THRESHOLD_SECONDS,
        )

    def __enter__(self) -> httpx.Client:
        self.thread.start()
        deadline = time.monotonic() + 10.0
        while not self.server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        if not self.server.started:
            raise ExitTestError("local API did not start")
        return self.client

    def __exit__(self, *_exc: object) -> None:
        self.client.close()
        self.server.should_exit = True
        self.thread.join(timeout=10.0)


def _payload(request: ScreeningRequest) -> dict[str, Any]:
    """The API request form, derived only from a ScreeningRequest's explicit fields."""
    return {
        "library_digest": request.library_digest.hexdigest,
        "seed": request.seed,
        "split_kind": request.split_kind.value,
        "target_coverage": request.target_coverage,
        "endpoints": [spec.to_dict() for spec in request.endpoints],
        "weights": dict(sorted(request.weights.items())),
        "model_version": request.model_version,
        "lgbm_params": dict(request.lgbm_params),
        "n_members": request.n_members,
        "n_bootstrap": request.n_bootstrap,
    }


def _report(
    client: httpx.Client, smiles: tuple[str, ...], payload: dict[str, Any]
) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    uploaded = client.post("/libraries", json={"csv_text": library_csv(smiles)})
    if uploaded.status_code != 200:
        raise ExitTestError(f"library upload failed: {uploaded.status_code} {uploaded.text}")
    digest = dataset_digest(list(smiles)).hexdigest
    if uploaded.json()["library_digest"] != digest:
        raise ExitTestError("uploaded library digest does not match the submitted rows")

    submitted = client.post("/jobs", json=payload)
    if submitted.status_code != 202:
        raise ExitTestError(f"job submission failed: {submitted.status_code} {submitted.text}")
    job_id = submitted.json()["job_id"]

    deadline = time.monotonic() + 2.0 * ONE_ENDPOINT_THRESHOLD_SECONDS
    while time.monotonic() < deadline:
        status = client.get(f"/jobs/{job_id}")
        if status.status_code != 200:
            raise ExitTestError(f"job status failed: {status.status_code} {status.text}")
        body = status.json()
        if body["state"] == "succeeded":
            break
        if body["state"] == "failed":
            raise ExitTestError(f"job refused or failed: {body['failure']}")
        time.sleep(0.2)
    else:
        raise ExitTestError(f"job {job_id} did not finish inside the waiting bound")

    report = client.get(f"/jobs/{job_id}/report.json")
    elapsed = time.perf_counter() - started
    if report.status_code != 200:
        raise ExitTestError(f"report fetch failed: {report.status_code} {report.text}")
    return report.json()["report"], elapsed


def _check_banners(report: dict[str, Any]) -> None:
    banners = report.get("banners", [])
    for statement in (RESEARCH_STATEMENT, NOT_BENCHMARKED_STATEMENT):
        if statement not in banners:
            raise ExitTestError(f"report is missing a required statement: {statement!r}")


def _check_tamper(client: httpx.Client, provenance: Provenance) -> None:
    """Change one field before regenerating; the report must then differ."""
    smiles = synthetic_library(seed=21, n_rows=12)
    baseline, _ = _report(client, smiles, _payload(request_from_provenance(provenance)))

    blob = provenance.to_dict()
    blob["seed"] = int(blob["seed"]) + 1
    perturbed, _ = _report(
        client, smiles, _payload(request_from_provenance(Provenance.from_dict(blob)))
    )
    if canonical_json(baseline) == canonical_json(perturbed):
        raise ExitTestError("a perturbed provenance seed still reproduced the report")


def _base_request(csv_path: Path, expected_digest: str, rows: tuple[str, ...]) -> ScreeningRequest:
    return ScreeningRequest(
        library_smiles=rows,
        library_digest=dataset_digest(list(rows)),
        seed=17,
        split_kind=SplitKind.SCAFFOLD,
        target_coverage=0.9,
        endpoints=(
            EndpointSpec(
                name=BINARY_ENDPOINT,
                task_type=TaskType.BINARY,
                branch="branch_b",
                training_csv=str(csv_path),
                expected_digest=expected_digest,
            ),
        ),
        weights={BINARY_ENDPOINT: 1.0},
        model_version="exit-test-v0",
        lgbm_params=TEST_SCALE_LGBM_PARAMS,
        n_members=3,
        n_bootstrap=MIN_BOOTSTRAP,
    )


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="admet-exit-test-") as workdir:
        csv_path, expected_digest = write_training_corpus(
            Path(workdir), seed=7, task_type=TaskType.BINARY
        )
        pool = synthetic_library(seed=21, n_rows=160)
        rows = tuple(itertools.islice(itertools.cycle(pool), THROUGHPUT_ROWS))
        payload = _payload(_base_request(csv_path, expected_digest, rows))

        with LocalAPI() as first:
            first_report, elapsed = _report(first, rows, payload)
        print(
            f"throughput: {len(rows)} rows in {elapsed:.1f}s "
            f"(threshold {ONE_ENDPOINT_THRESHOLD_SECONDS:.1f}s)"
        )
        if elapsed >= ONE_ENDPOINT_THRESHOLD_SECONDS:
            raise ExitTestError(
                f"{len(rows)} rows took {elapsed:.1f}s, at or over the "
                f"{ONE_ENDPOINT_THRESHOLD_SECONDS}s threshold"
            )
        _check_banners(first_report)

        provenance = provenance_from_report(canonical_json(first_report))
        if provenance.library_digest != dataset_digest(list(provenance.library_smiles)).hexdigest:
            raise ExitTestError("report provenance library digest mismatch")
        rebuilt = request_from_provenance(provenance)
        with LocalAPI() as second:
            second_report, _ = _report(second, tuple(provenance.library_smiles), _payload(rebuilt))
            if canonical_json(first_report) != canonical_json(second_report):
                raise ExitTestError("regenerated report differs from the original")
            print("provenance round-trip: regenerated report byte-identical")
            _check_tamper(second, provenance)
        print("provenance tamper guard: perturbed seed refused reproduction")
        print("UI leg: src/admet_web/src/__tests__/outOfDomain.test.tsx (Phase 5b)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ExitTestError as exc:
        print(f"EXIT TEST FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
