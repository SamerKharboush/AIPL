"""Throughput benchmark: 10,000 molecules through the real serving path.

PLAN.md Phase 5 asks for "10,000 molecules x all endpoints, as a **CI benchmark with a
threshold**".  This file is that benchmark.  It is ``slow``-marked and excluded from the
default suite (see ``addopts`` in ``pyproject.toml``); run it with::

    uv run pytest -m slow

**Measured, not estimated.** The full 10,000 rows really are standardized, featurized,
predicted, prioritized and rendered here - nothing is extrapolated from a smaller library.
The numbers in ``MEASURED_*`` below were taken on the machine named in the comment; the
thresholds carry deliberate headroom over them because CI hardware differs.

What is **not** measured: the full 22-endpoint sweep.  Two endpoints are measured, which
gives the marginal per-endpoint cost honestly, and that marginal figure is what the
architecture claim rests on.  A 22-endpoint threshold is left for real CI hardware and is
named as unmeasured in ``.scratch/admet-platform/issues/``.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from admet_api.features import LibraryFeatureCache
from admet_api.screening import EndpointSpec, run_screening
from admet_api.screening_report import render_json
from admet_models.types import TaskType
from tests.fixtures.synthetic_screening import (
    BINARY_ENDPOINT,
    REGRESSION_ENDPOINT,
    binary_request,
    synthetic_library,
    write_training_corpus,
)
from trustbioeval.digest import dataset_digest

if TYPE_CHECKING:
    from pathlib import Path

    from admet_api.screening import ScreeningRequest

THROUGHPUT_ROWS = 10_000
"""SPEC.md §2 item 1 and PLAN.md Phase 5: the stated library size per submission."""

# Measured on the development machine (Windows 11, Python 3.12, LightGBM CPU,
# ECFP width 128), with the suite's own synthetic pool:
MEASURED_ONE_ENDPOINT_SECONDS = 47.6
MEASURED_TWO_ENDPOINT_SECONDS = 58.4
MEASURED_STANDARDIZE_SECONDS = 37.7
MEASURED_MARGINAL_ENDPOINT_SECONDS = MEASURED_TWO_ENDPOINT_SECONDS - MEASURED_ONE_ENDPOINT_SECONDS

ONE_ENDPOINT_THRESHOLD_SECONDS = 150.0
"""~3.1x headroom over the measured 47.6s.  Generous on purpose: this is a regression
guard against an algorithmic blow-up (an accidental O(n^2) over the library, a per-row
refit), not a benchmark of the CI runner's clock speed."""

TWO_ENDPOINT_THRESHOLD_SECONDS = 200.0
"""~3.4x headroom over the measured 58.4s."""

MARGINAL_COST_CEILING = 0.5
"""A second endpoint must cost well under half of the first endpoint's total run.

This is the architectural claim from SPEC.md §4 (Serving): "Compute Standardized
Structures once, batch all endpoints over them."  Measured, the marginal endpoint is
~10.8s against a ~47.6s first run, or about 0.23.  If the feature cache were bypassed and
chemistry re-ran per endpoint, this ratio would approach 1.0 and the test would fail -
which is the regression it exists to catch.
"""


def _big_library() -> tuple[str, ...]:
    """A THROUGHPUT_ROWS-row library cycled from the generated synthetic pool.

    Repeating a 160-molecule pool is sound for a *throughput* measurement, because
    standardization and featurization cost is per row and the cache does not deduplicate
    rows.  It would not be sound for an accuracy measurement, and no accuracy number is
    produced here.
    """
    pool = synthetic_library(seed=21, n_rows=160)
    return tuple(itertools.islice(itertools.cycle(pool), THROUGHPUT_ROWS))


def _request_for(tmp_path: Path, *, n_endpoints: int) -> ScreeningRequest:
    base = binary_request(tmp_path)
    rows = _big_library()
    endpoints = base.endpoints
    weights = {BINARY_ENDPOINT: 1.0}
    if n_endpoints == 2:
        csv_path, digest = write_training_corpus(
            tmp_path,
            seed=8,
            task_type=TaskType.REGRESSION,
            filename="synthetic_regression_training.csv",
        )
        endpoints = (
            *endpoints,
            EndpointSpec(
                name=REGRESSION_ENDPOINT,
                task_type=TaskType.REGRESSION,
                branch="branch_b",
                training_csv=str(csv_path),
                expected_digest=digest,
            ),
        )
        weights[REGRESSION_ENDPOINT] = -1.0
    return replace(
        base,
        library_smiles=rows,
        library_digest=dataset_digest(list(rows)),
        endpoints=endpoints,
        weights=weights,
    )


@pytest.mark.slow
class TestTenThousandMoleculeThroughput:
    def test_one_endpoint_over_ten_thousand_molecules_meets_the_threshold(
        self, tmp_path: Path
    ) -> None:
        request = _request_for(tmp_path, n_endpoints=1)
        assert len(request.library_smiles) == THROUGHPUT_ROWS

        started = time.perf_counter()
        result = run_screening(request, LibraryFeatureCache())
        report = render_json(result)
        elapsed = time.perf_counter() - started

        assert len(result.compounds) == THROUGHPUT_ROWS
        assert len(result.shortlist.items) == THROUGHPUT_ROWS
        assert report, "the report rendered empty"
        assert elapsed < ONE_ENDPOINT_THRESHOLD_SECONDS, (
            f"{THROUGHPUT_ROWS} molecules took {elapsed:.1f}s, over the "
            f"{ONE_ENDPOINT_THRESHOLD_SECONDS}s threshold"
        )

    def test_the_feature_cache_keeps_the_marginal_endpoint_cheap(self, tmp_path: Path) -> None:
        """The architectural claim, measured: chemistry once, then batch per endpoint."""
        one = _request_for(tmp_path, n_endpoints=1)
        started = time.perf_counter()
        run_screening(one, LibraryFeatureCache())
        one_elapsed = time.perf_counter() - started

        two = _request_for(tmp_path, n_endpoints=2)
        started = time.perf_counter()
        two_result = run_screening(two, LibraryFeatureCache())
        two_elapsed = time.perf_counter() - started

        assert len(two_result.outcomes) == 2
        assert two_elapsed < TWO_ENDPOINT_THRESHOLD_SECONDS, (
            f"two endpoints over {THROUGHPUT_ROWS} molecules took {two_elapsed:.1f}s, "
            f"over the {TWO_ENDPOINT_THRESHOLD_SECONDS}s threshold"
        )

        marginal = two_elapsed - one_elapsed
        ratio = marginal / one_elapsed
        assert ratio < MARGINAL_COST_CEILING, (
            f"the second endpoint cost {marginal:.1f}s against a {one_elapsed:.1f}s first "
            f"run (ratio {ratio:.2f}); the feature cache is not being shared across "
            "endpoints"
        )

    def test_the_chemistry_runs_once_for_the_whole_library(self, tmp_path: Path) -> None:
        """The same claim stated as a count rather than a duration, so it cannot drift."""
        request = _request_for(tmp_path, n_endpoints=2)
        cache = LibraryFeatureCache()
        run_screening(request, cache)
        assert cache.standardize_calls == 1
        assert cache.feature_calls == 1
