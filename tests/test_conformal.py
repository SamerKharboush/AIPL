"""Mondrian conformal: marginal coverage can look fine while a group is under-covered.

The imbalanced-group test is the justification for ADR-0003's choice of Mondrian over
plain split conformal; it is written to demonstrate the thing, not just to pass.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trustbioeval.conformal import MondrianConformalClassifier, MondrianConformalRegressor

# alpha=0.1 -> the finite-sample correction ceil((n+1)*0.9)/n needs n >= 9 per group.
GROUP_MIN = 9


def _nonconformity(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """1 - p[true label]: higher means less conforming."""
    return 1.0 - p[np.arange(y.size), y]


def _score_matrix(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-candidate-label nonconformity from per-row true-label scores.

    ``scores[i]`` is the nonconformity of row ``i``'s true label; the other label gets a
    low score so only the true label can be excluded.
    """
    s = np.stack([scores, np.zeros_like(scores)], axis=1)
    s[y == 1] = s[y == 1][:, ::-1]
    return s


def _soft_scores(rng: np.random.Generator, y: np.ndarray, accuracy: float) -> np.ndarray:
    """Nonconformity scores with a continuous distribution.

    A two-point score (0.2/0.8) has massive ties, which makes the conformal quantile
    coarse and the empirical coverage jump in steps; a Beta draw keeps the same mean
    accuracy but spreads the scores so the 90% quantile is meaningful.
    """
    mean_score = 1.0 - accuracy
    raw = rng.beta(1.2, 1.2, size=y.size)
    raw = raw / raw.mean() * mean_score
    return np.clip(raw, 1e-6, 1.0 - 1e-6)


class TestClassifier:
    def test_per_group_coverage_holds_on_synthetic_noise(self) -> None:
        rng = np.random.default_rng(0)
        n = 4000
        y = rng.integers(0, 2, size=n)
        scores = _soft_scores(rng, y, accuracy=0.8)
        matrix = _score_matrix(scores, y)
        groups = y  # Mondrian groups are the classes themselves

        conf = MondrianConformalClassifier(alpha=0.1)
        conf.fit(scores, groups)
        sets = conf.predict_set(matrix, np.array([0, 1]))
        cov = conf.empirical_coverage(np.array(sets, dtype=object), y)
        assert cov[0] == pytest.approx(0.9, abs=0.03)  # overall
        assert cov[1] == pytest.approx(0.9, abs=0.03)  # class 0
        assert cov[2] == pytest.approx(0.9, abs=0.03)  # class 1

    def test_marginal_conformal_hides_minority_undercoverage(self) -> None:
        """90/10 imbalance: marginal ~0.9 but the minority class sits far below it."""
        rng = np.random.default_rng(1)
        n = 6000
        y = np.array([0] * 5400 + [1] * 600)
        # Majority class is easy (scores ~0.05); minority is hard (scores ~0.6).
        scores = np.where(
            y == 0,
            rng.beta(1.5, 8.0, size=n) * 0.2,
            0.05 + rng.beta(2.0, 2.0, size=n) * 0.5,
        )
        matrix = _score_matrix(scores, y)

        # Marginal split conformal: one pooled quantile over every row's true-label score.
        pooled_q = float(np.quantile(scores, 0.9))
        marginal_sets = [
            {label for label in (0, 1) if matrix[i, label] <= pooled_q} for i in range(n)
        ]
        marginal = np.array(marginal_sets, dtype=object)
        overall = float(np.mean([y[i] in marginal[i] for i in range(n)]))
        minority = float(np.mean([y[i] in marginal[i] for i in range(n) if y[i] == 1]))
        assert overall == pytest.approx(0.9, abs=0.02)
        assert minority < 0.7  # the failure marginal conformal hides

        # Mondrian: one quantile per class.
        conf = MondrianConformalClassifier(alpha=0.1)
        conf.fit(scores, y)
        mondrian = np.array(conf.predict_set(matrix, np.array([0, 1])), dtype=object)
        cov = conf.empirical_coverage(mondrian, y)
        assert cov[0] == pytest.approx(0.9, abs=0.03)
        assert cov[2] == pytest.approx(0.9, abs=0.03)  # minority fixed
        assert cov[2] > minority

    def test_empty_and_full_sets_are_returned(self) -> None:
        # alpha=0.1, 9 calibration points in class 0 only -> rank 9 -> q = max score.
        # A row scoring above q gets the empty set; below q, the full (single-label) set.
        conf = MondrianConformalClassifier(alpha=0.1)
        conf.fit(np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]), np.zeros(9, dtype=int))
        assert conf.predict_set(np.array([[0.05]]), np.array([0])) == [{0}]
        assert conf.predict_set(np.array([[0.95]]), np.array([0])) == [set()]

    def test_small_group_raises_naming_group_and_minimum(self) -> None:
        conf = MondrianConformalClassifier(alpha=0.1)
        with pytest.raises(ValueError, match=r"group 1.*at least 9"):
            conf.fit(np.array([0.1] * 20 + [0.2] * 3), np.array([0] * 20 + [1] * 3))

    def test_unfitted_group_at_predict_raises(self) -> None:
        conf = MondrianConformalClassifier(alpha=0.1)
        conf.fit(np.array([0.1] * 9), np.array([0] * 9))
        with pytest.raises(ValueError, match="unfitted groups"):
            conf.predict_set(np.zeros((1, 2)), np.array([0, 1]))

    def test_finite_sample_correction_is_conservative(self) -> None:
        """n=10, alpha=0.1 -> rank ceil(11*0.9)=10 -> the maximum score, not the 90th pct.

        Without the +1 correction, rank = ceil(10*0.9) = 9, giving q = 9.0.  A row at
        9.5 would be covered there but is not here, so this test distinguishes the two.
        """
        scores = np.arange(1.0, 11.0)
        conf = MondrianConformalClassifier(alpha=0.1)
        conf.fit(scores, np.zeros(10, dtype=int))
        # q = 10.0 (the 10th of 10 sorted scores); a plain 0.9 quantile gives 9.1.
        assert conf.predict_set(np.array([[10.0]]), np.array([0])) == [{0}]
        assert conf.predict_set(np.array([[9.5]]), np.array([0])) == [{0}]
        assert np.isclose(float(np.quantile(scores, 0.9)), 9.1)


class TestRegressor:
    def test_intervals_are_group_conditional(self) -> None:
        # Heteroscedastic noise: the "wide" bin's residuals are 20x the "tight" bin's, so
        # a marginal quantile would be far too narrow for the wide bin.  The grid of
        # residuals (multiples of 0.25 up to 5.0, plus 40.0) makes the 90% quantile exact.
        rng = np.random.default_rng(2)
        n = 4000
        half = n // 2
        groups = np.array(["tight"] * half + ["wide"] * (n - half))
        grid = np.arange(1, 21) * 0.25
        tight = rng.choice(grid, size=half)
        wide = np.where(rng.random(n - half) < 0.1, 40.0, rng.choice(grid, size=n - half) * 20)
        scores = np.concatenate([tight, wide])
        y = rng.normal(scale=0.01, size=n)  # truth far inside every interval

        reg = MondrianConformalRegressor(alpha=0.1)
        reg.fit(scores, groups)
        lo, hi = reg.predict_interval(y, groups)
        cov = reg.empirical_coverage(groups, y, lo, hi)
        assert cov[0] == pytest.approx(1.0)
        assert cov[1] == pytest.approx(1.0)
        assert cov[2] == pytest.approx(1.0)

        # q_tight = 4.75, q_wide = 90.0 -> half-widths 4.75 and 90.0, ~19x apart.
        assert (hi[groups == "wide"] - lo[groups == "wide"]).mean() == pytest.approx(180.0)
        assert (hi[groups == "tight"] - lo[groups == "tight"]).mean() == pytest.approx(9.5)

    def test_small_bin_raises(self) -> None:
        reg = MondrianConformalRegressor(alpha=0.1)
        with pytest.raises(ValueError, match=r"group 'rare'.*at least 9"):
            reg.fit(np.r_[np.ones(9), np.ones(2)], np.array(["ok"] * 9 + ["rare"] * 2))


class TestCoverageProperty:
    @settings(max_examples=50, deadline=None)
    @given(
        n=st.integers(min_value=200, max_value=400),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def test_coverage_within_tolerance_of_nominal(self, n: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        y = rng.integers(0, 2, size=n)
        scores = _soft_scores(rng, y, accuracy=0.75)
        matrix = _score_matrix(scores, y)
        conf = MondrianConformalClassifier(alpha=0.1)
        conf.fit(scores, y)
        cov = conf.empirical_coverage(
            np.array(conf.predict_set(matrix, np.array([0, 1])), dtype=object), y
        )
        assert cov[0] == pytest.approx(0.9, abs=0.06)
