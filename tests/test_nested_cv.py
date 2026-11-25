"""Test NestedCVRunner validation: <3 seeds raises, <5 inner folds raises."""

import pytest

from trustbioeval.nested_cv import NestedCVRunner


class TestNestedCVRunner:
    def test_fewer_than_3_seeds_raises(self) -> None:
        with pytest.raises(ValueError, match="3"):
            NestedCVRunner(n_inner_folds=5, seeds=[1, 2])

    def test_fewer_than_5_inner_folds_raises(self) -> None:
        with pytest.raises(ValueError, match="5"):
            NestedCVRunner(n_inner_folds=4, seeds=[1, 2, 3])

    def test_no_seeds_raises(self) -> None:
        with pytest.raises(ValueError, match="3"):
            NestedCVRunner(n_inner_folds=5, seeds=None)

    def test_valid_configuration(self) -> None:
        runner = NestedCVRunner(n_inner_folds=5, seeds=[1, 2, 3])
        assert runner.n_inner_folds == 5
        assert runner.seeds == [1, 2, 3]

    def test_more_than_minimum_is_fine(self) -> None:
        runner = NestedCVRunner(n_inner_folds=10, seeds=[1, 2, 3, 4, 5])
        assert runner.n_inner_folds == 10
        assert len(runner.seeds) == 5
