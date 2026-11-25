"""Risk-coverage curve: monotone, with a hand-checked error at a chosen coverage."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trustbioeval.risk_coverage import RiskCoverageCurve, error_at_coverage, risk_coverage_curve


class TestRiskCoverageCurve:
    def test_hand_checked_error_at_coverage(self) -> None:
        # errors [1, 0, 0, 1] with confidences [0.9, 0.8, 0.7, 0.6] -> already sorted.
        # cumulative risk at coverage k/4: 1, 0.5, 1/3, 0.5.
        curve = risk_coverage_curve(np.array([1.0, 0.0, 0.0, 1.0]), np.array([0.9, 0.8, 0.7, 0.6]))
        assert curve.coverages == [0.0, 0.25, 0.5, 0.75, 1.0]
        assert curve.risks == pytest.approx([0.0, 1.0, 0.5, 1 / 3, 0.5])
        # At coverage 0.5 the answer is exactly the second point: 0.5.
        mv = error_at_coverage(
            curve, 0.5, errors=np.array([1.0, 0.0, 0.0, 1.0]), n_bootstrap=200, seed=1
        )
        assert mv.value == pytest.approx(0.5)

    def test_interpolates_between_points(self) -> None:
        curve = risk_coverage_curve(np.array([0.0, 0.0]), np.array([0.9, 0.1]))
        mv = error_at_coverage(curve, 0.5, errors=np.array([0.0, 0.0]), n_bootstrap=50, seed=1)
        assert mv.value == pytest.approx(0.0)

    def test_endpoints_are_defined(self) -> None:
        curve = risk_coverage_curve(np.array([1.0, 1.0, 0.0]), np.array([0.1, 0.2, 0.3]))
        assert curve.coverages[0] == 0.0 and curve.risks[0] == 0.0
        assert curve.coverages[-1] == 1.0
        assert curve.risks[-1] == pytest.approx(2 / 3)

    def test_sorts_by_confidence_descending(self) -> None:
        # Input deliberately unsorted: the highest-confidence row must come first.
        curve = risk_coverage_curve(np.array([0.0, 1.0, 0.0]), np.array([0.2, 0.9, 0.5]))
        assert curve.risks[1] == pytest.approx(1.0)  # first row (conf 0.9) is wrong

    def test_coverage_out_of_range_raises(self) -> None:
        curve = risk_coverage_curve(np.array([0.0]), np.array([0.5]))
        with pytest.raises(ValueError, match=r"coverage must be in \[0, 1\]"):
            error_at_coverage(curve, 1.5, errors=np.array([0.0]), n_bootstrap=10, seed=1)

    def test_missing_errors_raises_rather_than_faking_a_ci(self) -> None:
        curve = risk_coverage_curve(np.array([0.0, 1.0]), np.array([0.9, 0.1]))
        with pytest.raises(ValueError, match="needs the per-row errors"):
            error_at_coverage(curve, 0.5, seed=1)

    def test_empty_input_raises(self) -> None:
        with pytest.raises(ValueError, match="zero rows"):
            risk_coverage_curve(np.array([]), np.array([]))

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="length mismatch"):
            risk_coverage_curve(np.array([1.0, 2.0]), np.array([0.5]))

    def test_ci_brackets_and_reproduces(self) -> None:
        errors = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
        conf = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
        curve = risk_coverage_curve(errors, conf)
        a = error_at_coverage(curve, 0.5, errors=errors, n_bootstrap=300, seed=7)
        b = error_at_coverage(curve, 0.5, errors=errors, n_bootstrap=300, seed=7)
        assert a.ci_low <= a.value <= a.ci_high
        assert (a.ci_low, a.ci_high) == (b.ci_low, b.ci_high)


class TestCurveShapeProperty:
    """Structural invariants of the curve, checked over random inputs.

    The risk is a *cumulative mean* of 0/1 errors, so it is not monotone -- but it is
    always in [0, 1], starts at 0, ends at the overall error rate, and its increments are
    bounded by 1/coverage (one row can move the mean by at most 1/k).
    """

    @settings(max_examples=100, deadline=None)
    @given(
        n=st.integers(min_value=2, max_value=60),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def test_curve_invariants(self, n: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        errors = rng.integers(0, 2, size=n).astype(np.float64)
        conf = rng.random(size=n)
        curve = risk_coverage_curve(errors, conf)
        risks = np.asarray(curve.risks)
        covs = np.asarray(curve.coverages)
        assert risks[0] == 0.0
        assert covs[0] == 0.0 and covs[-1] == 1.0
        assert np.all((risks >= 0.0) & (risks <= 1.0))
        assert risks[-1] == pytest.approx(float(errors.mean()))
        # One row entering or leaving the mean moves it by at most 1/k at coverage k/n.
        assert np.all(np.abs(np.diff(risks)) <= 1.0 / (np.arange(1, n + 1)) + 1e-12)

    def test_curve_holds_plot_arrays(self) -> None:
        curve = risk_coverage_curve(np.array([0.0, 1.0]), np.array([0.4, 0.6]))
        assert isinstance(curve, RiskCoverageCurve)
        assert len(curve.coverages) == len(curve.risks) == 3
