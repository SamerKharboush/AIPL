"""Test bootstrap CI: brackets estimate, reproducible with same seed, different seeds differ."""

import numpy as np

from trustbioeval.bootstrap import bootstrap_ci


def _mean_stat(data: np.ndarray) -> float:
    return float(np.mean(data))


class TestBootstrapCI:
    def test_ci_brackets_point_estimate(self) -> None:
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        ci_low, ci_high = bootstrap_ci(_mean_stat, data, n_bootstrap=1000, seed=42)
        point = float(np.mean(data))
        assert ci_low <= point <= ci_high

    def test_identical_seeds_reproduce(self) -> None:
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        ci_low_a, ci_high_a = bootstrap_ci(_mean_stat, data, n_bootstrap=500, seed=123)
        ci_low_b, ci_high_b = bootstrap_ci(_mean_stat, data, n_bootstrap=500, seed=123)
        assert ci_low_a == ci_low_b
        assert ci_high_a == ci_high_b

    def test_different_seeds_differ(self) -> None:
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        ci_low_a, ci_high_a = bootstrap_ci(_mean_stat, data, n_bootstrap=1000, seed=1)
        ci_low_b, ci_high_b = bootstrap_ci(_mean_stat, data, n_bootstrap=1000, seed=2)
        # Different seeds should produce different CIs (with high probability)
        assert (ci_low_a, ci_high_a) != (ci_low_b, ci_high_b)
