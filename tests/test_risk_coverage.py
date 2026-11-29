"""Risk-coverage curve: monotone, with a hand-checked error at a chosen coverage."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from trustbioeval.risk_coverage import (
    RiskCoverageCurve,
    confidence_from_uncertainty,
    error_at_coverage,
    risk_coverage_curve,
)


class TestRiskCoverageCurve:
    def test_hand_checked_error_at_coverage(self) -> None:
        # errors [1, 0, 0, 1] with confidences [0.9, 0.8, 0.7, 0.6] -> already sorted.
        # cumulative risk at coverage k/4: 1, 0.5, 1/3, 0.5.
        curve = risk_coverage_curve(np.array([1.0, 0.0, 0.0, 1.0]), np.array([0.9, 0.8, 0.7, 0.6]))
        assert curve.coverages == [0.0, 0.25, 0.5, 0.75, 1.0]
        assert curve.risks == pytest.approx([0.0, 1.0, 0.5, 1 / 3, 0.5])
        # At coverage 0.5 the answer is exactly the second point: 0.5.
        mv = error_at_coverage(
            curve,
            0.5,
            errors=np.array([1.0, 0.0, 0.0, 1.0]),
            confidences=np.array([0.9, 0.8, 0.7, 0.6]),
            n_bootstrap=200,
            seed=1,
        )
        assert mv.value == pytest.approx(0.5)

    def test_interpolates_between_points(self) -> None:
        curve = risk_coverage_curve(np.array([0.0, 0.0]), np.array([0.9, 0.1]))
        mv = error_at_coverage(
            curve,
            0.5,
            errors=np.array([0.0, 0.0]),
            confidences=np.array([0.9, 0.1]),
            n_bootstrap=50,
            seed=1,
        )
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
            error_at_coverage(
                curve,
                1.5,
                errors=np.array([0.0]),
                confidences=np.array([0.5]),
                n_bootstrap=10,
                seed=1,
            )

    def test_missing_errors_raises_rather_than_faking_a_ci(self) -> None:
        curve = risk_coverage_curve(np.array([0.0, 1.0]), np.array([0.9, 0.1]))
        with pytest.raises(ValueError, match="needs the per-row errors"):
            error_at_coverage(curve, 0.5, seed=1)

    def test_the_weak_fixture_that_let_the_bootstrap_defect_through(self) -> None:
        """Six coin-flip rows give a CI wide enough to bracket almost anything.

        ``test_ci_brackets_and_reproduces`` asserted the right property on this data
        and still passed while the bootstrap ignored the confidences entirely. Kept as
        a note on why the real check needs rows where confidence predicts error.
        """
        errors = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
        conf = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
        mv = error_at_coverage(
            risk_coverage_curve(errors, conf),
            0.5,
            errors=errors,
            confidences=conf,
            n_bootstrap=300,
            seed=7,
        )
        assert mv.ci_high - mv.ci_low > 0.3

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
        a = error_at_coverage(curve, 0.5, errors=errors, confidences=conf, n_bootstrap=300, seed=7)
        b = error_at_coverage(curve, 0.5, errors=errors, confidences=conf, n_bootstrap=300, seed=7)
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


class TestErrorAtCoverageIsAboutConfidentRows:
    """Two defects shipped here together; these are the properties that catch them.

    1. ``admet_campaign.runner`` passed the ensemble's *uncertainty* where a confidence
       was expected, so the curve ranked the model's least-sure predictions first and
       reported their error as the error at coverage.
    2. ``error_at_coverage`` bootstrapped the errors without the confidences, so the
       resampled statistic was the error over an arbitrary 60% of rows -- the overall
       error rate -- rather than over the most confident 60%.

    Both left every shape, finiteness and ordering check intact, and both produced
    numbers that looked reasonable in isolation.
    """

    @staticmethod
    def _informative(n: int = 400) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Errors that genuinely shrink as confidence rises."""
        rng = np.random.default_rng(0)
        confidence = rng.uniform(0.0, 1.0, size=n)
        # High confidence -> low error, plus noise that never reverses the trend.
        errors = (1.0 - confidence) * rng.uniform(0.5, 1.0, size=n)
        return errors, confidence

    def test_selective_prediction_beats_the_overall_error_rate(self) -> None:
        errors, confidence = self._informative()
        curve = risk_coverage_curve(errors, confidence)
        metric = error_at_coverage(
            curve, 0.6, errors=errors, confidences=confidence, n_bootstrap=200, seed=11
        )
        assert metric.value < float(errors.mean()), (
            "screening only the most confident 60% must be better than screening "
            "everything, or the confidence signal is inverted"
        )

    def test_the_interval_brackets_its_own_estimate(self) -> None:
        """A CI that excludes its point estimate is measuring something else.

        This is the cheap, general check that exposed the bootstrap defect: the
        reported interval sat entirely below the value it was meant to bracket.
        """
        errors, confidence = self._informative()
        curve = risk_coverage_curve(errors, confidence)
        metric = error_at_coverage(
            curve, 0.6, errors=errors, confidences=confidence, n_bootstrap=400, seed=11
        )
        assert metric.ci_low <= metric.value <= metric.ci_high, (
            f"{metric.ci_low} <= {metric.value} <= {metric.ci_high} is false"
        )

    def test_inverting_the_confidence_is_visible(self) -> None:
        """Ranking by uncertainty must not quietly produce a similar-looking number."""
        errors, confidence = self._informative()
        right = error_at_coverage(
            risk_coverage_curve(errors, confidence),
            0.6,
            errors=errors,
            confidences=confidence,
            n_bootstrap=100,
            seed=11,
        )
        inverted = error_at_coverage(
            risk_coverage_curve(errors, -confidence),
            0.6,
            errors=errors,
            confidences=-confidence,
            n_bootstrap=100,
            seed=11,
        )
        assert inverted.value > right.value

    def test_confidence_from_uncertainty_reverses_the_order(self) -> None:
        uncertainty = np.asarray([0.0, 0.5, 2.0, 10.0])
        confidence = confidence_from_uncertainty(uncertainty)
        assert np.all(np.diff(confidence) < 0), "more uncertain must mean less confident"
        assert np.all(confidence > 0.0)
        # A negative uncertainty is clamped rather than allowed to outrank zero.
        assert confidence_from_uncertainty(np.asarray([-5.0]))[0] == 1.0

    def test_a_ci_without_confidences_is_refused(self) -> None:
        errors, confidence = self._informative(50)
        curve = risk_coverage_curve(errors, confidence)
        with pytest.raises(ValueError, match="confidences"):
            error_at_coverage(curve, 0.6, errors=errors, seed=11)
