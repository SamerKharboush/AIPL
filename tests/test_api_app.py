"""FastAPI surface tests, including the end-to-end exit test.

The exit test is run here for real rather than described: a CSV goes in through
``/libraries``, a job is submitted and polled to completion, and a complete Screening
Report comes out of ``/jobs/{id}/report.json``.  One compound in the library is planted
out of domain, and the test asserts that it is flagged in the report the UI will read.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from threading import Event
from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient

from admet_api.app import MAX_LIBRARY_ROWS, ScreeningJobRequest, create_app
from admet_api.screening_report import NOT_BENCHMARKED_STATEMENT, RESEARCH_STATEMENT, PDFRenderer
from admet_models.types import TaskType
from tests.fixtures.lgbm_params import TEST_SCALE_LGBM_PARAMS
from tests.fixtures.synthetic_screening import (
    BINARY_ENDPOINT,
    library_csv,
    synthetic_library,
    write_training_corpus,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

OUT_OF_DOMAIN_SMILES = "CCCCCCCCCCCCCCCCCC(=O)O"
"""A long-chain aliphatic acid: structurally far from the ring-bearing synthetic pool.

Chosen by measurement, not assumption - the kNN Applicability Domain flags this row and
no other in the library below.
"""

POLL_TIMEOUT_SECONDS = 120.0


@pytest.fixture
def client() -> Iterator[TestClient]:
    """A client over a fresh app, entered so the job workers' event loop persists."""
    with TestClient(create_app()) as test_client:
        yield test_client


def _job_payload(
    *,
    library_digest: str,
    training_csv: str,
    expected_digest: str,
    seed: int = 7,
    **overrides: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "library_digest": library_digest,
        "seed": seed,
        "split_kind": "scaffold",
        "target_coverage": 0.9,
        "endpoints": [
            {
                "name": BINARY_ENDPOINT,
                "task_type": "binary",
                "branch": "branch_b",
                "training_csv": training_csv,
                "expected_digest": expected_digest,
            }
        ],
        "weights": {BINARY_ENDPOINT: 1.0},
        "model_version": "synthetic-serving-v0",
        "lgbm_params": dict(TEST_SCALE_LGBM_PARAMS),
        "n_members": 3,
        "n_bootstrap": 40,
    }
    payload.update(overrides)
    return payload


def _await_job(client: TestClient, job_id: str) -> dict[str, Any]:
    """Poll until the job leaves a pending state, then return its final status body."""
    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        body = client.get(f"/jobs/{job_id}").json()
        if body["state"] in {"succeeded", "failed"}:
            return dict(body)
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish within {POLL_TIMEOUT_SECONDS}s")


class TestHealthAndVersion:
    def test_health_reports_provenance_and_does_not_claim_auth(self, client: TestClient) -> None:
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["auth"] == "stub_only_unimplemented"
        assert body["provenance"]["uv_lock_sha256"]

    def test_version_names_every_first_party_package(self, client: TestClient) -> None:
        body = client.get("/version").json()
        assert set(body["package_versions"]) == {
            "admet_api",
            "admet_models",
            "chemops",
            "trustbioeval",
        }


class TestLibraryUpload:
    def test_slow_library_preparation_does_not_block_health_requests(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started = Event()
        release = Event()
        cache = client.app.state.cache
        prepare = cache.prepare

        def delayed_prepare(smiles: tuple[str, ...], digest: Any) -> Any:
            started.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test upload was not released")
            return prepare(smiles, digest)

        monkeypatch.setattr(cache, "prepare", delayed_prepare)
        with ThreadPoolExecutor(max_workers=2) as executor:
            upload = executor.submit(
                client.post,
                "/libraries",
                json={"csv_text": library_csv(synthetic_library(seed=21, n_rows=6))},
            )
            assert started.wait(timeout=5)
            health = executor.submit(client.get, "/health")
            try:
                response = health.result(timeout=1)
            except TimeoutError as exc:
                raise AssertionError("library preparation blocked the API event loop") from exc
            finally:
                release.set()

            assert response.status_code == 200
            assert upload.result(timeout=5).status_code == 200

    def test_curated_endpoint_catalog_is_pinned_to_the_manifest(self, client: TestClient) -> None:
        response = client.get("/curated-endpoints")
        assert response.status_code == 200
        endpoints = {item["name"]: item for item in response.json()}
        ames = endpoints["ames_mutagenicity"]
        assert ames["training_csv"] == "data/raw/ames_mutagenicity.csv"
        assert ames["expected_digest"] == (
            "7bca686ca7d0bd34905ebebcfffd699433ecd82c4ee8b12205b33c9b02f11f1e"
        )
        assert ames["lgbm_params"] == {
            "n_estimators": 1200,
            "num_leaves": 63,
            "learning_rate": 0.02,
        }
        assert endpoints["clearance_invivo"]["date_column"] == "date"

    def test_a_library_returns_its_digest_and_validation_summary(self, client: TestClient) -> None:
        smiles = synthetic_library(seed=21, n_rows=6)
        response = client.post("/libraries", json={"csv_text": library_csv(smiles)})
        assert response.status_code == 200
        body = response.json()
        assert len(body["library_digest"]) == 64
        assert body["validation_summary"]["n_input_rows"] == 6
        assert "duplicate_skeleton_structure_keys" in body["validation_summary"]
        assert body["provenance"]["library_digest"] == body["library_digest"]

    def test_the_digest_is_order_independent(self, client: TestClient) -> None:
        smiles = synthetic_library(seed=21, n_rows=6)
        first = client.post("/libraries", json={"csv_text": library_csv(smiles)}).json()
        second = client.post(
            "/libraries", json={"csv_text": library_csv(tuple(reversed(smiles)))}
        ).json()
        assert first["library_digest"] == second["library_digest"]

    def test_rejected_rows_are_reported_not_dropped(self, client: TestClient) -> None:
        smiles = (*synthetic_library(seed=21, n_rows=5), "not_a_molecule")
        body = client.post("/libraries", json={"csv_text": library_csv(smiles)}).json()
        summary = body["validation_summary"]
        assert summary["n_rejected"] == 1
        assert summary["rejections"][0]["smiles"] == "not_a_molecule"

    def test_a_library_over_the_row_limit_is_refused_with_the_stated_limit(
        self, client: TestClient
    ) -> None:
        """SPEC.md §2 item 1.  The limit must be stated, not merely enforced."""
        rows = "\n".join(["c1ccccc1"] * (MAX_LIBRARY_ROWS + 1))
        response = client.post("/libraries", json={"csv_text": f"smiles\n{rows}\n"})
        assert response.status_code == 422
        assert str(MAX_LIBRARY_ROWS) in response.json()["detail"]

    def test_the_limit_is_an_upper_bound_not_an_off_by_one(self) -> None:
        """Pins the boundary against the parser directly, at both sides of the limit.

        Going through ``/libraries`` with a genuinely 10,000-row body would also
        standardize all 10,000 molecules, which costs ~30 s and belongs in the
        ``slow``-marked throughput benchmark rather than the gate suite.  The parser is
        where the limit lives, so testing it there pins the off-by-one for free; the full
        10,000-row path is measured in ``tests/test_api_throughput.py``.
        """
        from admet_api.app import _parse_library

        at_limit = "smiles\n" + "\n".join(["c1ccccc1"] * MAX_LIBRARY_ROWS) + "\n"
        assert len(_parse_library(at_limit)) == MAX_LIBRARY_ROWS

        over_limit = "smiles\n" + "\n".join(["c1ccccc1"] * (MAX_LIBRARY_ROWS + 1)) + "\n"
        with pytest.raises(ValueError, match=str(MAX_LIBRARY_ROWS)):
            _parse_library(over_limit)

    def test_a_csv_without_a_smiles_column_is_refused(self, client: TestClient) -> None:
        response = client.post("/libraries", json={"csv_text": "structure\nc1ccccc1\n"})
        assert response.status_code == 422
        assert "smiles" in response.json()["detail"]

    def test_an_empty_library_is_refused(self, client: TestClient) -> None:
        assert client.post("/libraries", json={"csv_text": "smiles\n"}).status_code == 422


class TestTheRequestContractHasNoHiddenDefaults:
    def test_the_seed_has_no_default(self) -> None:
        """docs/SPEC.md non-negotiable 5.  A defaulted seed would make a run unreproducible."""
        assert ScreeningJobRequest.model_fields["seed"].is_required()

    @pytest.mark.parametrize(
        "field", ["seed", "split_kind", "model_version", "weights", "lgbm_params", "n_members"]
    )
    def test_every_identity_field_is_required(self, field: str) -> None:
        assert ScreeningJobRequest.model_fields[field].is_required()

    def test_an_unknown_field_is_rejected_rather_than_ignored(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """A silently-ignored field is how a caller believes it set something it did not."""
        csv_path, digest = write_training_corpus(tmp_path, seed=7, task_type=TaskType.BINARY)
        smiles = synthetic_library(seed=21, n_rows=6)
        library = client.post("/libraries", json={"csv_text": library_csv(smiles)}).json()
        payload = _job_payload(
            library_digest=library["library_digest"],
            training_csv=str(csv_path),
            expected_digest=digest,
            max_severity="critical",
        )
        assert client.post("/jobs", json=payload).status_code == 422

    def test_a_job_for_an_unknown_library_is_a_404(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        csv_path, digest = write_training_corpus(tmp_path, seed=7, task_type=TaskType.BINARY)
        payload = _job_payload(
            library_digest="0" * 64,
            training_csv=str(csv_path),
            expected_digest=digest,
        )
        assert client.post("/jobs", json=payload).status_code == 404


class TestUnavailableBranchesAreNamedNotSubstituted:
    @pytest.mark.parametrize("branch", ["branch_a", "branch_c"])
    def test_an_unavailable_branch_is_refused_with_its_own_reason(
        self, client: TestClient, tmp_path: Path, branch: str
    ) -> None:
        """Never a silent fallback to Branch B, and never a bare 500."""
        csv_path, digest = write_training_corpus(tmp_path, seed=7, task_type=TaskType.BINARY)
        smiles = synthetic_library(seed=21, n_rows=6)
        library = client.post("/libraries", json={"csv_text": library_csv(smiles)}).json()
        payload = _job_payload(
            library_digest=library["library_digest"],
            training_csv=str(csv_path),
            expected_digest=digest,
        )
        payload["endpoints"][0]["branch"] = branch

        response = client.post("/jobs", json=payload)
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["code"] == "unavailable_endpoint"
        assert detail["endpoint"] == BINARY_ENDPOINT
        assert detail["reason"].strip()

    def test_a_digest_mismatch_on_the_training_corpus_fails_the_job(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """Non-negotiable 4: a corpus that changed under a pin must stop the run."""
        csv_path, _ = write_training_corpus(tmp_path, seed=7, task_type=TaskType.BINARY)
        smiles = synthetic_library(seed=21, n_rows=6)
        library = client.post("/libraries", json={"csv_text": library_csv(smiles)}).json()
        payload = _job_payload(
            library_digest=library["library_digest"],
            training_csv=str(csv_path),
            expected_digest="f" * 64,
        )
        submitted = client.post("/jobs", json=payload)
        assert submitted.status_code == 202
        final = _await_job(client, submitted.json()["job_id"])
        assert final["state"] == "failed"
        assert "digest mismatch" in final["failure"]["message"]


PLANTED_LIBRARY = (*synthetic_library(seed=21, n_rows=11), OUT_OF_DOMAIN_SMILES)
"""Eleven in-domain rows from the synthetic pool plus one planted out-of-domain row."""

CLEAN_LIBRARY = synthetic_library(seed=21, n_rows=12)
"""The same library size with no planted compound, for the negative control."""


def _run_to_completion(
    client: TestClient, tmp_path: Path, smiles: tuple[str, ...]
) -> tuple[str, dict[str, Any]]:
    """Upload, submit, poll to success, and return the job id with its report body."""
    csv_path, digest = write_training_corpus(tmp_path, seed=7, task_type=TaskType.BINARY)
    library = client.post("/libraries", json={"csv_text": library_csv(smiles)}).json()
    payload = _job_payload(
        library_digest=library["library_digest"],
        training_csv=str(csv_path),
        expected_digest=digest,
    )
    submitted = client.post("/jobs", json=payload)
    assert submitted.status_code == 202, submitted.text
    job_id = submitted.json()["job_id"]
    final = _await_job(client, job_id)
    assert final["state"] == "succeeded", final.get("failure")
    return job_id, dict(client.get(f"/jobs/{job_id}/report.json").json())


@pytest.fixture(scope="module")
def planted_run(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """One completed screening run over the planted library, shared by the exit tests.

    Module-scoped because every assertion below only reads the report: re-fitting the
    model once per assertion cost about four seconds each and measured nothing extra.
    """
    tmp_path = tmp_path_factory.mktemp("exit-test")
    with TestClient(create_app()) as test_client:
        job_id, body = _run_to_completion(test_client, tmp_path, PLANTED_LIBRARY)
        yield {"job_id": job_id, "body": body, "client": test_client}


class TestTheExitTest:
    """A CSV in, a complete Screening Report out, the OOD row flagged."""

    def test_a_csv_goes_in_and_a_complete_report_comes_out(
        self, planted_run: dict[str, Any]
    ) -> None:
        body = planted_run["body"]
        report = body["report"]

        assert report["provenance"]["library_digest"] == body["provenance"]["library_digest"]
        assert report["validation_summary"]["n_input_rows"] == len(PLANTED_LIBRARY)
        assert report["endpoints"], "the report names no endpoint"
        assert report["compounds"], "the report carries no compounds"
        assert report["shortlist"]["items"], "the report carries no shortlist"
        assert report["shortlist"]["weights"] == [[BINARY_ENDPOINT, 1.0]]
        assert report["endpoints"][0]["model_card_markdown"].strip()
        assert RESEARCH_STATEMENT in report["banners"]
        assert NOT_BENCHMARKED_STATEMENT in report["banners"]

    def test_the_planted_out_of_domain_compound_is_flagged(
        self, planted_run: dict[str, Any]
    ) -> None:
        report = planted_run["body"]["report"]

        flagged = {item["smiles"] for item in report["shortlist"]["items"] if item["out_of_domain"]}
        assert OUT_OF_DOMAIN_SMILES in flagged, "the planted compound was not flagged"
        assert flagged == {OUT_OF_DOMAIN_SMILES}, f"other rows flagged too: {flagged}"

        reasons = {
            flag["endpoint"]: flag["reasons"]
            for flag in report["liability_flags"]
            if flag["compound_id"]
            in {
                item["compound_id"]
                for item in report["shortlist"]["items"]
                if item["smiles"] == OUT_OF_DOMAIN_SMILES
            }
        }
        assert "out_of_applicability_domain" in reasons[BINARY_ENDPOINT]

    def test_a_library_with_no_planted_compound_flags_nothing(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """Guards the test above: the flag tracks the compound, not every run."""
        _, body = _run_to_completion(client, tmp_path, CLEAN_LIBRARY)
        report = body["report"]
        assert not [i for i in report["shortlist"]["items"] if i["out_of_domain"]]

    def test_the_html_report_renders_and_carries_both_statements(
        self, planted_run: dict[str, Any]
    ) -> None:
        client = planted_run["client"]
        response = client.get(f"/jobs/{planted_run['job_id']}/report.html")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert RESEARCH_STATEMENT in response.text
        assert NOT_BENCHMARKED_STATEMENT in response.text
        assert "@media print" in response.text

    def test_a_pdf_report_from_a_missing_backend_is_a_stated_503(
        self, planted_run: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Never a 200 with a non-PDF body, and never a bare 500."""
        reason = "PDF backend WeasyPrint cannot load its GTK/Pango native libraries"
        monkeypatch.setattr(PDFRenderer, "is_available", classmethod(lambda cls: False))
        monkeypatch.setattr(PDFRenderer, "unavailable_reason", classmethod(lambda cls: reason))
        response = planted_run["client"].get(f"/jobs/{planted_run['job_id']}/report.pdf")
        assert response.status_code == 503
        assert not response.headers["content-type"].startswith("application/pdf")
        detail = response.json()["detail"]
        assert detail["code"] == "unavailable_renderer"
        assert detail["renderer"] == "pdf"
        assert detail["reason"] == reason

    @pytest.mark.skipif(not PDFRenderer.is_available(), reason=PDFRenderer.unavailable_reason())
    def test_the_pdf_report_route_serves_pdf_bytes(self, planted_run: dict[str, Any]) -> None:
        response = planted_run["client"].get(f"/jobs/{planted_run['job_id']}/report.pdf")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/pdf")
        assert response.content.startswith(b"%PDF-")

    def test_every_prediction_in_the_report_has_its_confidence(
        self, planted_run: dict[str, Any]
    ) -> None:
        report = planted_run["body"]["report"]
        for compound in report["compounds"]:
            for prediction in compound["predictions"]:
                conformal = prediction["conformal"]
                has_set = conformal["conformal_set"] is not None
                has_interval = conformal["conformal_interval"] is not None
                assert has_set != has_interval
                assert 0.0 < conformal["target_coverage"] < 1.0

    def test_a_report_requested_before_the_job_finishes_is_a_conflict(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """Never a hollow report: not-ready is a stated state, not an empty payload."""
        csv_path, digest = write_training_corpus(tmp_path, seed=7, task_type=TaskType.BINARY)
        smiles = synthetic_library(seed=21, n_rows=6)
        library = client.post("/libraries", json={"csv_text": library_csv(smiles)}).json()
        payload = _job_payload(
            library_digest=library["library_digest"],
            training_csv=str(csv_path),
            expected_digest=digest,
        )
        job_id = client.post("/jobs", json=payload).json()["job_id"]
        early = client.get(f"/jobs/{job_id}/report.json")
        if early.status_code != 200:
            assert early.status_code == 409
        early_pdf = client.get(f"/jobs/{job_id}/report.pdf")
        if early_pdf.status_code != 200:
            assert early_pdf.status_code == 409
        _await_job(client, job_id)

    def test_an_unknown_job_id_is_a_404(self, client: TestClient) -> None:
        assert client.get("/jobs/does-not-exist").status_code == 404
        assert client.get("/jobs/does-not-exist/report.pdf").status_code == 404


class TestProvenanceTravelsWithEveryResponse:
    def test_submit_status_and_report_all_carry_a_provenance_block(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        csv_path, digest = write_training_corpus(tmp_path, seed=7, task_type=TaskType.BINARY)
        smiles = synthetic_library(seed=21, n_rows=6)
        library = client.post("/libraries", json={"csv_text": library_csv(smiles)}).json()
        payload = _job_payload(
            library_digest=library["library_digest"],
            training_csv=str(csv_path),
            expected_digest=digest,
        )
        submitted = client.post("/jobs", json=payload).json()
        assert submitted["provenance"]["seed"] == payload["seed"]
        assert submitted["provenance"]["library_digest"] == library["library_digest"]

        job_id = submitted["job_id"]
        status_body = _await_job(client, job_id)
        assert status_body["provenance"]["job_id"] == job_id

        report_body = client.get(f"/jobs/{job_id}/report.json").json()
        assert report_body["provenance"]["job_id"] == job_id
        assert report_body["provenance"]["model_versions"], "no fitted model version recorded"

    def test_the_same_submission_returns_the_same_job_id(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        csv_path, digest = write_training_corpus(tmp_path, seed=7, task_type=TaskType.BINARY)
        smiles = synthetic_library(seed=21, n_rows=6)
        library = client.post("/libraries", json={"csv_text": library_csv(smiles)}).json()
        payload = _job_payload(
            library_digest=library["library_digest"],
            training_csv=str(csv_path),
            expected_digest=digest,
        )
        first = client.post("/jobs", json=payload).json()["job_id"]
        second = client.post("/jobs", json=payload).json()["job_id"]
        assert first == second
        _await_job(client, first)
