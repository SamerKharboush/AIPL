"""Test NestedCVRunner validation: <3 seeds raises, <5 inner folds raises."""

import numpy as np
import pytest

from trustbioeval.nested_cv import NestedCVResult, NestedCVRunner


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


# --- Phase 2: run() behaviour ---------------------------------------------------------------


class _MeanPredictor:
    """Trivial predictor: predicts the training-set mean.  Deterministic, no fitting cost."""

    def __init__(self, config: dict[str, float]) -> None:
        self.config = config
        self.mean = 0.0

    def fit(self, features: np.ndarray, labels: np.ndarray) -> None:
        self.mean = float(np.mean(labels))

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.full(features.shape[0], self.mean)


def _neg_rmse(labels: np.ndarray, predictions: np.ndarray) -> float:
    return -float(np.sqrt(np.mean((labels - predictions) ** 2)))


def _r2(labels: np.ndarray, predictions: np.ndarray) -> float:
    """R^2, which varies with the configuration even for a mean predictor."""
    ss_res = float(np.sum((labels - predictions) ** 2))
    ss_tot = float(np.sum((labels - labels.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def _make_data(n: int = 240, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = x[:, 0] * 2.0 + rng.normal(scale=0.1, size=n)
    return x, y


class TestNestedCVRun:
    def test_returns_a_populated_result(self) -> None:
        x, y = _make_data()
        runner = NestedCVRunner(n_inner_folds=5, seeds=[1, 2, 3])
        result = runner.run(
            x,
            y,
            configurations=[{"shrink": 0.0}, {"shrink": 1.0}],
            make_estimator=_MeanPredictor,
            score=_neg_rmse,
        )
        assert isinstance(result, NestedCVResult)
        assert result.selected in ({"shrink": 0.0}, {"shrink": 1.0})
        assert len(result.inner_scores) == 5 * 3  # folds x seeds
        # No test mask -> an empty test fold -> nan outer score, not a fabricated number.
        assert np.isnan(result.outer_score)
        assert result.outer_n_rows == 0  # no test mask supplied
        assert result.seeds == (1, 2, 3)

    def test_selection_is_reproducible_given_seeds(self) -> None:
        x, y = _make_data(seed=5)
        configs = [{"a": 0.0}, {"a": 0.5}, {"a": 1.0}]
        a = NestedCVRunner(5, [11, 12, 13]).run(
            x, y, configurations=configs, make_estimator=_MeanPredictor, score=_neg_rmse
        )
        b = NestedCVRunner(5, [11, 12, 13]).run(
            x, y, configurations=configs, make_estimator=_MeanPredictor, score=_neg_rmse
        )
        assert a.selected == b.selected
        assert a.inner_scores == b.inner_scores
        assert (np.isnan(a.outer_score) and np.isnan(b.outer_score)) or (
            a.outer_score == b.outer_score
        )

    def test_outer_test_fold_cannot_influence_selection(self) -> None:
        """The structural guarantee: selection sees only the outer-train pool.

        Two datasets that differ *only* inside the test fold must select the same
        configuration and produce the same inner scores.  If the test rows leaked into
        selection, the inner scores would move.
        """
        x, y = _make_data(seed=7)
        mask = np.zeros(x.shape[0], dtype=bool)
        mask[:40] = True  # the outer test fold
        x2, y2 = x.copy(), y.copy()
        y2[mask] = 1e6  # poison the test fold only

        runner = NestedCVRunner(5, [21, 22, 23])
        a = runner.run(
            x,
            y,
            configurations=[{"a": 0.0}, {"a": 1.0}],
            make_estimator=_MeanPredictor,
            score=_neg_rmse,
            test_mask=mask,
        )
        b = runner.run(
            x2,
            y2,
            configurations=[{"a": 0.0}, {"a": 1.0}],
            make_estimator=_MeanPredictor,
            score=_neg_rmse,
            test_mask=mask,
        )
        assert a.selected == b.selected
        assert a.inner_scores == b.inner_scores
        assert a.outer_n_rows == 40
        # ... but the outer score legitimately differs, because that is the one place the
        # test fold is read.
        assert a.outer_score != b.outer_score

    def test_test_rows_are_excluded_from_every_inner_fold(self) -> None:
        """A row in the test fold is never in an inner training or validation fold."""
        x, y = _make_data(n=100, seed=3)
        mask = np.zeros(x.shape[0], dtype=bool)
        mask[:20] = True
        seen: list[np.ndarray] = []

        class _Spy(_MeanPredictor):
            def fit(self, features: np.ndarray, labels: np.ndarray) -> None:
                seen.append(features.copy())
                super().fit(features, labels)

        NestedCVRunner(5, [1, 2, 3]).run(
            x,
            y,
            configurations=[{"a": 0.0}],
            make_estimator=_Spy,
            score=_neg_rmse,
            test_mask=mask,
        )
        # Each fit sees the outer-train pool minus one inner fold, so 64 rows when the
        # 80 pool splits into 5 folds of 16 -- and never one of the 20 test rows.
        test_rows = {tuple(row) for row in x[:20]}
        for features in seen:
            assert features.shape[0] in (64, 80)
            assert not any(tuple(row) in test_rows for row in features)

    def test_too_few_outer_train_rows_raises(self) -> None:
        x, y = _make_data(n=10, seed=1)
        mask = np.zeros(10, dtype=bool)
        mask[:8] = True  # only 2 outer-train rows for 5 inner folds
        with pytest.raises(ValueError, match="outer-train pool"):
            NestedCVRunner(5, [1, 2, 3]).run(
                x,
                y,
                configurations=[{"a": 0.0}],
                make_estimator=_MeanPredictor,
                score=_neg_rmse,
                test_mask=mask,
            )

    def test_empty_configurations_raises(self) -> None:
        x, y = _make_data(n=50, seed=1)
        with pytest.raises(ValueError, match="configurations must not be empty"):
            NestedCVRunner(5, [1, 2, 3]).run(
                x, y, configurations=[], make_estimator=_MeanPredictor, score=_neg_rmse
            )
