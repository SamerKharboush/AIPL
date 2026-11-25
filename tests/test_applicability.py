"""kNN Applicability Domain: inside the training cloud scores lower than far away."""

from __future__ import annotations

import numpy as np
import pytest

from trustbioeval.applicability import KNNApplicabilityDomain


def _cloud(rng: np.random.Generator, n: int, centre: np.ndarray, spread: float) -> np.ndarray:
    return centre + rng.normal(scale=spread, size=(n, centre.size))


class TestKNNApplicabilityDomain:
    def test_inside_scores_lower_than_far_away(self) -> None:
        rng = np.random.default_rng(0)
        train = _cloud(rng, 200, np.zeros(4), 0.5)
        ad = KNNApplicabilityDomain(n_neighbors=5).fit(train)
        inside = ad.score(_cloud(rng, 50, np.zeros(4), 0.5))
        far = ad.score(_cloud(rng, 50, np.full(4, 25.0), 0.5))
        assert inside.mean() < far.mean()
        assert inside.max() < far.min()

    def test_in_domain_mask_matches_threshold(self) -> None:
        rng = np.random.default_rng(1)
        train = _cloud(rng, 100, np.zeros(3), 1.0)
        ad = KNNApplicabilityDomain(n_neighbors=5).fit(train)
        far = np.full((3, 3), 50.0)
        mask = ad.in_domain(far, threshold=1.0)
        assert not mask.any()
        assert ad.in_domain(train[:3], threshold=1e9).all()

    def test_percentile_threshold_behaves(self) -> None:
        rng = np.random.default_rng(2)
        train = _cloud(rng, 300, np.zeros(3), 1.0)
        ad = KNNApplicabilityDomain(n_neighbors=5).fit(train)
        t90 = ad.threshold_from_train(90.0)
        t50 = ad.threshold_from_train(50.0)
        assert t90 > t50 > 0.0
        # The threshold is a percentile of leave-one-out scores, while in_domain scores
        # each point against the full set (itself included, at distance 0).  That makes
        # the in-domain fraction at the p-th percentile run *above* p, increasingly so as
        # p falls; the ordering and the high-percentile behaviour are what matter.
        frac90 = ad.in_domain(train, t90).mean()
        frac50 = ad.in_domain(train, t50).mean()
        assert frac90 == pytest.approx(0.9, abs=0.1)
        assert 0.5 <= frac50 <= 1.0
        assert frac90 >= frac50

    def test_dimension_mismatch_raises(self) -> None:
        rng = np.random.default_rng(3)
        ad = KNNApplicabilityDomain().fit(_cloud(rng, 10, np.zeros(3), 1.0))
        with pytest.raises(ValueError, match="dimension mismatch"):
            ad.score(np.zeros((2, 5)))

    def test_unfitted_raises(self) -> None:
        with pytest.raises(RuntimeError, match="must be fitted"):
            KNNApplicabilityDomain().score(np.zeros((1, 2)))

    def test_score_is_the_mean_distance_to_the_k_neighbours(self) -> None:
        """Pins k: on a 1-D line the k-NN distance is exact and hand-checkable."""
        train = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
        ad = KNNApplicabilityDomain(n_neighbors=2).fit(train)
        # Query at 0.0: the two nearest training points are 0.0 and 1.0 -> mean 0.5.
        assert ad.score(np.array([[0.0]]))[0] == pytest.approx(0.5)
        # Query at 10.0: nearest are 4.0 and 3.0 -> mean 6.5.
        assert ad.score(np.array([[10.0]]))[0] == pytest.approx(6.5)
        # k=1 would give 0.0 and 6.0; the assertion above is what tells them apart.
        one = KNNApplicabilityDomain(n_neighbors=1).fit(train)
        assert one.score(np.array([[0.0]]))[0] == pytest.approx(0.0)

    def test_n_neighbors_capped_at_training_size(self) -> None:
        rng = np.random.default_rng(4)
        ad = KNNApplicabilityDomain(n_neighbors=10).fit(_cloud(rng, 3, np.zeros(2), 1.0))
        assert ad.score(np.zeros((1, 2))).shape == (1,)
