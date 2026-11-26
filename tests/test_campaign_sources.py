"""Dataset source tests: pinning refuses mutation, not permutation."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from admet_campaign import ASAPOpenADMETSource, PolarisSource
from admet_campaign.sources import (
    DatasetSource,
    DigestMismatchError,
    LocalCsvSource,
    TDCSource,
)
from admet_models.types import TaskType
from tests.fixtures.synthetic_campaign import synthetic_corpus, write_corpus_csv


class TestTDCSource:
    def test_registered_but_unavailable_with_named_reason(self) -> None:
        source = TDCSource("synthetic_tdc", task_type=TaskType.BINARY)
        assert source.name == "synthetic_tdc"
        assert source.is_available() is False
        reason = source.unavailable_reason()
        assert "pytdc" in reason
        assert "network" in reason

    def test_fetch_names_what_is_missing(self) -> None:
        source = TDCSource("synthetic_tdc", task_type=TaskType.BINARY)
        with pytest.raises(NotImplementedError, match="pytdc"):
            source.fetch()


class TestPolarisSource:
    def test_registered_but_unavailable_with_named_reason(self) -> None:
        source = PolarisSource("synthetic_polaris", task_type=TaskType.BINARY)
        assert source.name == "synthetic_polaris"
        assert source.is_available() is False
        reason = source.unavailable_reason()
        assert "Polaris" in reason
        assert "network" in reason
        assert "package" in reason and "guessed" in reason

    def test_fetch_names_what_is_missing(self) -> None:
        source = PolarisSource("synthetic_polaris", task_type=TaskType.BINARY)
        with pytest.raises(NotImplementedError, match="Polaris"):
            source.fetch()


class TestASAPOpenADMETSource:
    def test_registered_but_unavailable_with_named_reason(self) -> None:
        source = ASAPOpenADMETSource("synthetic_blind", task_type=TaskType.BINARY)
        assert source.name == "synthetic_blind"
        assert source.is_available() is False
        reason = source.unavailable_reason()
        assert "ASAP/OpenADMET" in reason
        assert "blind" in reason and "challenge" in reason
        assert "redistribution" in reason and "§2" in reason

    def test_fetch_names_what_is_missing(self) -> None:
        source = ASAPOpenADMETSource("synthetic_blind", task_type=TaskType.BINARY)
        with pytest.raises(NotImplementedError, match="ASAP/OpenADMET"):
            source.fetch()


def _sources(tmp_path: Path) -> dict[type[DatasetSource], DatasetSource]:
    """One instance per DatasetSource subclass, so the sweep below cannot miss one."""
    missing_csv = tmp_path / "absent.csv"
    return {
        TDCSource: TDCSource("synthetic_tdc", task_type=TaskType.BINARY),
        PolarisSource: PolarisSource("synthetic_polaris", task_type=TaskType.BINARY),
        ASAPOpenADMETSource: ASAPOpenADMETSource("synthetic_blind", task_type=TaskType.BINARY),
        LocalCsvSource: LocalCsvSource(
            missing_csv, endpoint_name="synthetic_absent", task_type=TaskType.BINARY
        ),
    }


def test_every_dataset_source_subclass_covers_the_census(tmp_path: Path) -> None:
    assert set(DatasetSource.__subclasses__()) == set(_sources(tmp_path))


def test_every_unavailable_source_states_a_reason(tmp_path: Path) -> None:
    sources = _sources(tmp_path)
    for cls, source in sources.items():
        if source.is_available():
            continue
        assert source.unavailable_reason().strip(), f"{cls.__name__} has no excuse"


class TestLocalCsvSource:
    def test_fetch_returns_a_digest_pinned_corpus(self, tmp_path: Path) -> None:
        corpus = synthetic_corpus(seed=3, n_rows=24, task_type=TaskType.BINARY)
        path = write_corpus_csv(tmp_path / "corpus.csv", corpus)
        source = LocalCsvSource(
            path,
            endpoint_name=corpus.endpoint_name,
            task_type=corpus.task_type,
            date_column="date",
            expected_digest=corpus.digest,
        )
        assert source.is_available() is True
        fetched = source.fetch()
        assert fetched.digest == corpus.digest
        assert fetched.digest.algorithm == "sha256"
        assert fetched.digest.n_rows == len(corpus.rows)
        assert [row.smiles for row in fetched.rows] == [row.smiles for row in corpus.rows]

    def test_mutated_cell_refused(self, tmp_path: Path) -> None:
        """A changed label under a pin must raise, naming both hexdigests."""
        corpus = synthetic_corpus(seed=4, n_rows=24, task_type=TaskType.BINARY)
        path = write_corpus_csv(tmp_path / "mutated.csv", corpus)
        source = LocalCsvSource(
            path,
            endpoint_name=corpus.endpoint_name,
            task_type=corpus.task_type,
            date_column="date",
            expected_digest=corpus.digest.hexdigest,
        )
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        rows[1][1] = "1" if rows[1][1] == "0" else "0"
        with path.open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerows(rows)

        with pytest.raises(DigestMismatchError) as caught:
            source.fetch()
        message = str(caught.value)
        assert corpus.digest.hexdigest in message
        assert "got " in message
        unpinned = LocalCsvSource(
            path,
            endpoint_name=corpus.endpoint_name,
            task_type=corpus.task_type,
            date_column="date",
        )
        changed = unpinned.fetch()
        assert changed.digest.hexdigest in message
        assert changed.digest.hexdigest != corpus.digest.hexdigest

    def test_row_reordering_does_not_trip_the_pin(self, tmp_path: Path) -> None:
        """trustbioeval.digest.dataset_digest sorts row reprs; permutation is not a change."""
        corpus = synthetic_corpus(seed=5, n_rows=24, task_type=TaskType.BINARY)
        path = write_corpus_csv(tmp_path / "reordered.csv", corpus)
        write_corpus_csv(path, tuple(reversed(corpus.rows)))
        source = LocalCsvSource(
            path,
            endpoint_name=corpus.endpoint_name,
            task_type=corpus.task_type,
            date_column="date",
            expected_digest=corpus.digest.hexdigest,
        )
        assert source.fetch().digest == corpus.digest

    def test_missing_column_is_named(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.csv"
        path.write_text("smiles\nCCO\n", encoding="utf-8")
        source = LocalCsvSource(path, endpoint_name="synthetic_binary", task_type=TaskType.BINARY)
        with pytest.raises(ValueError, match="label"):
            source.fetch()
