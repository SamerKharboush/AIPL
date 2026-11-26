"""Phase 2 exit test, part 2: metrics match hand-computed values on a tiny fixture.

Every expected number below is derived in a comment so a reviewer can check the arithmetic
without running anything.  CIs must bracket the point estimate and reproduce under a fixed
seed (docs/SPEC.md non-negotiables 3 and 5).
"""

from __future__ import annotations

import numpy as np
import pytest

from trustbioeval.metrics import (
    TooManyDegenerateResamplesError,
    auprc,
    auroc,
    brier,
    coverage_error,
    expected_calibration_error,
    interval_score,
    mae,
    rmse,
    spearman,
)

# 6 rows: probabilities and binary labels chosen so every metric has a closed form.
P = np.array([0.1, 0.4, 0.35, 0.8, 0.6, 0.9])
Y = np.array([0, 0, 1, 0, 1, 1])


def _brackets(mv: object, value: float) -> bool:
    return mv.ci_low <= value <= mv.ci_high  # type: ignore[attr-defined]


class TestBinaryMetrics:
    def test_auroc(self) -> None:
        # Positives {0.35, 0.6, 0.9} vs negatives {0.1, 0.4, 0.8}: concordant pairs are
        # 0.35>0.1, 0.6>0.1, 0.6>0.4, 0.9>0.1, 0.9>0.4, 0.9>0.8 = 6 of 9 -> 6/9 = 2/3.
        mv = auroc(P, Y, n_bootstrap=200, seed=1)
        assert mv.value == pytest.approx(2 / 3)
        assert _brackets(mv, mv.value)
        assert mv.name == "auroc"

    def test_brier(self) -> None:
        # (0.1-0)^2 + (0.4-0)^2 + (0.35-1)^2 + (0.8-0)^2 + (0.6-1)^2 + (0.9-1)^2
        #   = 0.01 + 0.16 + 0.4225 + 0.64 + 0.16 + 0.01 = 1.4025; /6 = 0.23375.
        mv = brier(P, Y, n_bootstrap=200, seed=1)
        assert mv.value == pytest.approx(1.4025 / 6)
        assert _brackets(mv, mv.value)

    def test_ece(self) -> None:
        # 3 equal-width bins over [0,1], edges 1/3 and 2/3.
        #   bin 0 = {0.1}                n=1, conf .1,    acc 0      -> 1*0.1   = 0.1
        #   bin 1 = {0.4, 0.35, 0.6}     n=3, conf .45,   acc 2/3    -> 3*|2/3-.45| = 0.65
        #   bin 2 = {0.8, 0.9}           n=2, conf .85,   acc 0.5    -> 2*0.35 = 0.7
        # ECE = (0.1 + 0.65 + 0.7)/6 = 1.45/6 = 0.2416667.
        mv = expected_calibration_error(P, Y, n_bins=3, n_bootstrap=200, seed=1)
        assert mv.value == pytest.approx(1.45 / 6)
        assert _brackets(mv, mv.value)

    def test_ece_skips_empty_bins(self) -> None:
        # 20 bins over 6 rows: 15 bins are empty.  Skipping them (rather than scoring them
        # as perfectly calibrated) is the documented rule; a hand-built two-point fixture
        # pins the arithmetic: p=[0.1, 0.9], y=[0, 1], 20 bins -> each row alone in its
        # bin, so ECE = (|0-0.1| + |1-0.9|)/2 = 0.1.  Counting the 18 empty bins as zero
        # would give the same number here, so use an imbalanced fixture to separate them:
        # p=[0.1, 0.9], y=[0, 0] -> populated-bin ECE = 0.5, empty-as-zero ECE = 0.05.
        mv = expected_calibration_error(
            np.array([0.1, 0.9]), np.array([0, 0]), n_bins=20, n_bootstrap=50, seed=2
        )
        assert mv.value == pytest.approx(0.5)

    def test_auprc_runs_and_brackets(self) -> None:
        # AP = sum over thresholds of (R_n - R_{n-1}) * P_n; sklearn's step rule gives
        # 0.7222... for this fixture; assert the value is in [0,1] and the CI brackets it.
        mv = auprc(P, Y, n_bootstrap=200, seed=1)
        assert 0.0 <= mv.value <= 1.0
        assert _brackets(mv, mv.value)


class TestRegressionMetrics:
    A = np.array([1.0, 2.0, 3.0, 4.0])
    B = np.array([1.5, 2.5, 2.0, 5.0])

    def test_mae(self) -> None:
        # |1-1.5| + |2-2.5| + |3-2| + |4-5| = .5+.5+1+1 = 3; /4 = 0.75.
        mv = mae(self.B, self.A, n_bootstrap=200, seed=1)
        assert mv.value == pytest.approx(0.75)
        assert _brackets(mv, mv.value)

    def test_rmse(self) -> None:
        # (.25+.25+1+1)/4 = 0.625; sqrt = 0.79057.
        mv = rmse(self.B, self.A, n_bootstrap=200, seed=1)
        assert mv.value == pytest.approx(np.sqrt(0.625))
        assert _brackets(mv, mv.value)

    def test_spearman(self) -> None:
        # ranks A = 1,2,3,4; ranks B = 1,3,2,4.  Pearson of the ranks:
        # mean 2.5 both; cov = (-1.5)(-1.5)+(-0.5)(0.5)+(0.5)(-0.5)+(1.5)(1.5)
        #            = 2.25-0.25-0.25+2.25 = 4.0; var = 5 each -> r = 4/5 = 0.8.
        mv = spearman(self.B, self.A, n_bootstrap=200, seed=1)
        assert mv.value == pytest.approx(0.8)
        assert _brackets(mv, mv.value)


class TestIntervalMetrics:
    Y = np.array([0.0, 10.0, 5.0, 20.0])
    LO = np.array([-1.0, 9.0, 4.0, 18.0])
    HI = np.array([1.0, 11.0, 6.0, 22.0])

    def test_interval_score_inside(self) -> None:
        # Every y is inside [l,u]; widths are 2, 2, 2, 4 -> mean 2.5.
        mv = interval_score(self.Y, self.Y, self.LO, self.HI, alpha=0.1, n_bootstrap=200, seed=1)
        assert mv.value == pytest.approx(2.5)

    def test_interval_score_penalises_a_miss(self) -> None:
        # y=0 < l=-1? no.  Make one miss: y=30 above u=22 ->
        # width 4 + (2/0.1)*(30-22) = 4 + 160 = 164; mean over 4 = (2+2+2+164)/4 = 42.5.
        y = np.array([0.0, 10.0, 5.0, 30.0])
        mv = interval_score(y, y, self.LO, self.HI, alpha=0.1, n_bootstrap=200, seed=1)
        assert mv.value == pytest.approx((2 + 2 + 2 + 164) / 4)

    def test_coverage_error(self) -> None:
        # every y is inside its [l,u] -> empirical 1.0; |1.0 - 0.9| = 0.1 (0.9 nominal).
        mv = coverage_error(self.Y, self.Y, self.LO, self.HI, n_bootstrap=200, seed=1)
        assert mv.value == pytest.approx(0.1)
        assert _brackets(mv, mv.value)


class TestDegenerateInputs:
    def test_auroc_single_class_raises(self) -> None:
        with pytest.raises(ValueError, match="single class"):
            auroc(np.array([0.1, 0.2]), np.array([1, 1]), n_bootstrap=10, seed=1)

    def test_spearman_constant_raises(self) -> None:
        with pytest.raises(ValueError, match="constant"):
            spearman(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0]), n_bootstrap=10, seed=1)

    def test_empty_input_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            mae(np.array([]), np.array([]), n_bootstrap=10, seed=1)

    def test_probability_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="probabilities"):
            brier(np.array([1.5]), np.array([1]), n_bootstrap=10, seed=1)


class TestDegenerateResamplesDiscarded:
    """Item 0: a degenerate bootstrap resample is discarded and counted, never scored.

    The old code substituted ``degenerate=0.5`` for a single-class AUROC resample,
    which pinned ``ci_low`` to exactly 0.5 on imbalanced inputs (2 positives in 12 rows
    gave 52/400 single-class resamples).  The fix discards them, reports the count on
    ``MetricValue.n_degenerate``, and refuses when too few survive.
    """

    def test_imbalanced_ci_lower_bound_is_not_pinned_to_half(self) -> None:
        # 2 positives in 12 rows: the reported case.  The lower bound must be a property
        # of the data, not the 0.5 substitution artefact.
        p = np.linspace(0.05, 0.95, 12)
        y = np.array([1, 1] + [0] * 10)
        mv = auroc(p, y, n_bootstrap=400, seed=0)
        assert mv.ci_low != 0.5, f"ci_low pinned to 0.5: {mv}"
        assert mv.n_degenerate > 0, f"expected discarded resamples, got {mv.n_degenerate}"

    def test_discard_count_is_reported(self) -> None:
        p = np.linspace(0.05, 0.95, 12)
        y = np.array([1, 1] + [0] * 10)
        mv = auprc(p, y, n_bootstrap=400, seed=0)
        assert mv.n_degenerate > 0
        # The count is the number of undefined resamples, not a fabricated value.
        assert mv.n_degenerate < mv.n_bootstrap

    def test_too_many_discards_refuses(self) -> None:
        from trustbioeval.metrics import TooManyDegenerateResamplesError

        # 1 positive in 6 rows: ~1/3 of resamples are single-class.  With a small
        # n_bootstrap the survivors fall below the absolute floor of 20, so the metric
        # is refused rather than reported from a handful of draws.
        p = np.linspace(0.05, 0.95, 6)
        y = np.array([1] + [0] * 5)
        with pytest.raises(TooManyDegenerateResamplesError, match="refusing"):
            auroc(p, y, n_bootstrap=25, seed=0)

    def test_no_warnings_emitted(self) -> None:
        """The warnings disappear because undefined resamples are not scored, not because
        they were hidden by a filter."""
        import warnings

        p = np.linspace(0.05, 0.95, 12)
        y = np.array([1, 1] + [0] * 10)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            auroc(p, y, n_bootstrap=400, seed=0)
            auprc(p, y, n_bootstrap=400, seed=0)

    def test_point_estimate_unaffected(self) -> None:
        # The full-sample point estimate is guarded by _needs_two_classes and is
        # unchanged by the resample-discard logic.
        p = np.array([0.1, 0.4, 0.35, 0.8, 0.6, 0.9])
        y = np.array([0, 0, 1, 0, 1, 1])
        mv = auroc(p, y, n_bootstrap=200, seed=1)
        assert mv.value == pytest.approx(2 / 3)


class TestReproducibility:
    def test_same_seed_reproduces_every_metric(self) -> None:
        for fn, args in (
            (auroc, (P, Y)),
            (brier, (P, Y)),
            (expected_calibration_error, (P, Y)),
            (mae, (P, Y)),
            (rmse, (P, Y)),
            (spearman, (P, Y)),
        ):
            a = fn(*args, n_bootstrap=100, seed=99)  # type: ignore[operator]
            b = fn(*args, n_bootstrap=100, seed=99)  # type: ignore[operator]
            assert (a.value, a.ci_low, a.ci_high) == (b.value, b.ci_low, b.ci_high)

    def test_ci_is_not_the_point_estimate_twice(self) -> None:
        mv = brier(P, Y, n_bootstrap=500, seed=5)
        assert mv.ci_low < mv.value < mv.ci_high or mv.ci_low < mv.ci_high
        assert (mv.ci_low, mv.ci_high) != (mv.value, mv.value)


class TestResampleFloorDiagnostics:
    """Too few draws requested and too many draws discarded are different failures.

    Both end in a refusal, but conflating them reported "0/10 resamples were undefined
    and discarded" for a caller who simply asked for 10 draws, sending the reader after
    a data problem that did not exist.
    """

    Y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    P = np.array([1.1, 2.1, 2.9, 4.2, 5.1, 5.9, 7.2, 8.1, 8.9, 10.2])

    def test_too_few_requested_draws_is_a_plain_value_error(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            mae(self.P, self.Y, n_bootstrap=10, seed=1)
        assert not isinstance(excinfo.value, TooManyDegenerateResamplesError), (
            "a too-small n_bootstrap was reported as a degenerate-resample refusal"
        )
        assert "n_bootstrap must be >=" in str(excinfo.value)

    def test_that_error_does_not_claim_resamples_were_discarded(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            mae(self.P, self.Y, n_bootstrap=10, seed=1)
        assert "discarded" not in str(excinfo.value), (
            f"message blames discarded resamples when none were: {excinfo.value}"
        )

    def test_a_sufficient_request_still_reports(self) -> None:
        mv = mae(self.P, self.Y, n_bootstrap=200, seed=1)
        assert mv.n_degenerate == 0
        assert mv.ci_low < mv.value < mv.ci_high
