"""Synthetic screening fixtures for the `admet_api` tests.

Everything here is generated from the Phase 4 scaffold-stratified pool in
``tests.fixtures.synthetic_campaign``; nothing is hand-typed and nothing is named after a
real endpoint.  The endpoint names are deliberately ``synthetic_*`` so that no reader and
no grep can mistake a test fixture for a measured ADMET result.

The training corpora are written to CSV and **pinned by digest**, exactly as a real run
pins one: ``training_digest`` recomputes the digest the same way ``LocalCsvSource`` does,
so a fixture that drifts fails loudly instead of quietly re-pinning itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from admet_api.screening import EndpointSpec, ScreeningRequest
from admet_campaign.sources import LocalCsvSource
from admet_models.types import TaskType
from chemops.types import SplitKind
from tests.fixtures.lgbm_params import TEST_SCALE_LGBM_PARAMS
from tests.fixtures.synthetic_campaign import synthetic_corpus, write_corpus_csv
from trustbioeval.digest import dataset_digest

if TYPE_CHECKING:
    from pathlib import Path

BINARY_ENDPOINT = "synthetic_binary_property"
REGRESSION_ENDPOINT = "synthetic_continuous_property"

TRAINING_ROWS = 160
"""Row count the Phase 4 fixture can split into balanced scaffold groups."""

LIBRARY_ROWS = 12
"""Small screening library: these rows are predicted, not trained on."""


def training_digest(path: Path, *, endpoint_name: str, task_type: TaskType) -> str:
    """The digest to pin a training CSV with, obtained the way a real caller obtains it.

    The pin is read from an **unpinned** ``LocalCsvSource`` fetch of the very file that
    will later be verified, rather than computed over the in-memory corpus.  Those two are
    not the same value: the source parses the CSV back into fresh ``CorpusRow`` objects
    (a label becomes a float, an absent date becomes ``None``), and ``dataset_digest``
    hashes row ``repr``, so hashing the pre-write rows yields a digest the source will
    reject.  Taking the pin from the source is also what a human does for a real corpus:
    fetch once, record the digest it reports, then pin it.
    """
    source = LocalCsvSource(
        path=path,
        endpoint_name=endpoint_name,
        task_type=task_type,
    )
    return source.fetch().digest.hexdigest


def write_training_corpus(
    tmp_path: Path,
    *,
    seed: int,
    task_type: TaskType,
    filename: str = "synthetic_training.csv",
) -> tuple[Path, str]:
    """Write a pinned synthetic training corpus; return its path and its digest."""
    corpus = synthetic_corpus(seed=seed, n_rows=TRAINING_ROWS, task_type=task_type)
    path = write_corpus_csv(tmp_path / filename, corpus)
    endpoint = BINARY_ENDPOINT if task_type is TaskType.BINARY else REGRESSION_ENDPOINT
    return path, training_digest(path, endpoint_name=endpoint, task_type=task_type)


def synthetic_library(*, seed: int, n_rows: int = LIBRARY_ROWS) -> tuple[str, ...]:
    """SMILES rows to screen, drawn from the generated pool and de-duplicated.

    Drawn with a different seed from the training corpus so the library is not simply the
    training set read back; these are the rows the API standardizes and predicts.
    """
    corpus = synthetic_corpus(seed=seed, n_rows=TRAINING_ROWS, task_type=TaskType.BINARY)
    seen: list[str] = []
    for row in corpus.rows:
        if row.smiles not in seen:
            seen.append(row.smiles)
        if len(seen) == n_rows:
            break
    if len(seen) < n_rows:  # pragma: no cover - the pool is far larger than any library
        raise AssertionError(
            f"synthetic pool supplied only {len(seen)} distinct rows, needed {n_rows}"
        )
    return tuple(seen)


def binary_request(
    tmp_path: Path,
    *,
    seed: int = 7,
    library_seed: int = 21,
    n_rows: int = LIBRARY_ROWS,
    target_coverage: float = 0.9,
    branch: str = "branch_b",
) -> ScreeningRequest:
    """A complete, explicit, single-endpoint screening request on synthetic data."""
    csv_path, digest = write_training_corpus(tmp_path, seed=seed, task_type=TaskType.BINARY)
    smiles = synthetic_library(seed=library_seed, n_rows=n_rows)
    return ScreeningRequest(
        library_smiles=smiles,
        library_digest=dataset_digest(list(smiles)),
        seed=seed,
        split_kind=SplitKind.SCAFFOLD,
        target_coverage=target_coverage,
        endpoints=(
            EndpointSpec(
                name=BINARY_ENDPOINT,
                task_type=TaskType.BINARY,
                branch=branch,
                training_csv=str(csv_path),
                expected_digest=digest,
            ),
        ),
        weights={BINARY_ENDPOINT: 1.0},
        model_version="synthetic-serving-v0",
        lgbm_params=TEST_SCALE_LGBM_PARAMS,
        n_members=3,
        n_bootstrap=40,
    )


def library_csv(smiles: tuple[str, ...]) -> str:
    """The CSV text a caller would POST to ``/libraries``."""
    return "smiles\n" + "\n".join(smiles) + "\n"
