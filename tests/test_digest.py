"""Test dataset digest: stable across row order, changes when value changes."""

from trustbioeval.digest import dataset_digest


class TestDatasetDigest:
    def test_stable_across_row_order(self) -> None:
        rows_a = [1, 2, 3, 4, 5]
        rows_b = [5, 3, 1, 4, 2]
        digest_a = dataset_digest(rows_a)
        digest_b = dataset_digest(rows_b)
        assert digest_a.hexdigest == digest_b.hexdigest
        assert digest_a.n_rows == digest_b.n_rows

    def test_changes_when_value_changes(self) -> None:
        rows_a = [1, 2, 3]
        rows_b = [1, 2, 4]
        digest_a = dataset_digest(rows_a)
        digest_b = dataset_digest(rows_b)
        assert digest_a.hexdigest != digest_b.hexdigest

    def test_records_n_rows(self) -> None:
        rows = list(range(42))
        digest = dataset_digest(rows)
        assert digest.n_rows == 42

    def test_empty_dataset(self) -> None:
        digest = dataset_digest([])
        assert digest.n_rows == 0
        assert digest.algorithm == "sha256"

    def test_algorithm_is_sha256(self) -> None:
        digest = dataset_digest([1])
        assert digest.algorithm == "sha256"
