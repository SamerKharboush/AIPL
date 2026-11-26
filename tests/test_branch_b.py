"""Branch B (LightGBM): determinism, calibration refusal, ensemble spread, AD flag.

Every number asserted here is computed by the code under test and printed in the failure
message, never hand-copied (quality-bar rule 1).
"""

from __future__ import annotations

import numpy as np
import pytest

from admet_models.branch_b import LightGBMPredictor
from admet_models.types import Endpoint, TaskType
from tests.fixtures.lgbm_params import TEST_SCALE_LGBM_PARAMS
from trustbioeval.applicability import KNNApplicabilityDomain

_BIN = Endpoint(name="synthetic_bin", task_type=TaskType.BINARY, unit="", primary_metric="auroc")
_REG = Endpoint(name="synthetic_reg", task_type=TaskType.REGRESSION, unit="", primary_metric="mae")


def _binary_data(n: int = 240, d: int = 12, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    beta = np.zeros(d)
    beta[0] = 2.0
    y = (x @ beta + rng.normal(scale=0.3, size=n) > 0).astype(int)
    return x, y


def _regression_data(n: int = 240, d: int = 12, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    beta = np.zeros(d)
    beta[0] = 2.0
    y = x @ beta + rng.normal(scale=0.3, size=n)
    return x, y


def _split(
    x: np.ndarray, y: np.ndarray, n_cal: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(x.shape[0])
    cal, train = perm[:n_cal], perm[n_cal:]
    return x[train], y[train], x[cal], y[cal]


class TestCapacityIsExplicit:
    def test_missing_capacity_is_an_error_naming_the_required_values(self) -> None:
        with pytest.raises(
            ValueError, match="n_estimators and num_leaves have no default"
        ) as caught:
            LightGBMPredictor(_BIN, seed=1)
        assert "nested_cv" in str(caught.value)
        assert "no default" in str(caught.value)

    def test_a_partial_capacity_mapping_is_refused(self) -> None:
        with pytest.raises(ValueError, match="num_leaves"):
            LightGBMPredictor(
                _BIN, seed=1, lgbm_params={"n_estimators": TEST_SCALE_LGBM_PARAMS["n_estimators"]}
            )


class TestDeterminism:
    def test_same_seed_reproduces_predictions_and_version(self) -> None:
        x, y = _binary_data()
        xt, yt, xc, yc = _split(x, y, n_cal=60, seed=1)
        a = LightGBMPredictor(_BIN, seed=42, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        a.fit(xt, yt, calibration_features=xc, calibration_labels=yc)
        b = LightGBMPredictor(_BIN, seed=42, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        b.fit(xt, yt, calibration_features=xc, calibration_labels=yc)
        assert np.allclose(a.predict(x[:10]), b.predict(x[:10]))
        assert a.model_version == b.model_version

    def test_different_seed_changes_version(self) -> None:
        x, y = _binary_data()
        xt, yt, xc, yc = _split(x, y, n_cal=60, seed=1)
        a = LightGBMPredictor(_BIN, seed=42, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        a.fit(xt, yt, calibration_features=xc, calibration_labels=yc)
        b = LightGBMPredictor(_BIN, seed=43, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        b.fit(xt, yt, calibration_features=xc, calibration_labels=yc)
        assert a.model_version != b.model_version


class TestCalibrationRefusal:
    def test_fit_without_calibration_raises(self) -> None:
        x, y = _binary_data(n=60)
        with pytest.raises(ValueError, match="calibration split"):
            LightGBMPredictor(_BIN, seed=1, lgbm_params=TEST_SCALE_LGBM_PARAMS).fit(x, y)

    def test_predict_with_uncertainty_before_fit_raises(self) -> None:
        with pytest.raises(RuntimeError, match="must be fitted"):
            LightGBMPredictor(
                _BIN, seed=1, lgbm_params=TEST_SCALE_LGBM_PARAMS
            ).predict_with_uncertainty(np.zeros((1, 3)))


class TestEnsembleSpread:
    def test_uncertainty_larger_in_sparse_region_than_dense(self) -> None:
        """Ensemble spread must exceed in a feature-space region with few training
        neighbours than in the dense centre.  Measured, not assumed: the test prints
        both spreads in its failure message.
        """
        x, y = _binary_data(n=400, d=16, seed=3)
        xt, yt, xc, yc = _split(x, y, n_cal=80, seed=1)
        model = LightGBMPredictor(_BIN, seed=7, n_members=5, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        model.fit(xt, yt, calibration_features=xc, calibration_labels=yc)
        dense = np.zeros((12, x.shape[1])) + np.random.default_rng(9).normal(
            scale=0.2, size=(12, x.shape[1])
        )
        direction = np.zeros(x.shape[1])
        direction[3] = 1.0
        sparse = direction[None, :] * 1.6 + np.random.default_rng(10).normal(
            scale=0.05, size=(12, x.shape[1])
        )
        dense_preds = model.predict_with_uncertainty(dense)
        dense_spread = float(np.mean([p.uncertainty for p in dense_preds]))
        sparse_spread = float(
            np.mean([p.uncertainty for p in model.predict_with_uncertainty(sparse)])
        )
        assert sparse_spread > dense_spread, (
            f"sparse spread {sparse_spread} must exceed dense {dense_spread}"
        )

    def test_every_prediction_field_populated(self) -> None:
        x, y = _binary_data(n=120)
        xt, yt, xc, yc = _split(x, y, n_cal=40, seed=2)
        model = LightGBMPredictor(_BIN, seed=5, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        model.fit(xt, yt, calibration_features=xc, calibration_labels=yc)
        for pred in model.predict_with_uncertainty(x[:4]):
            assert pred.value == pred.value  # not NaN
            assert pred.uncertainty >= 0.0
            assert pred.conformal_set is not None
            assert pred.conformal_interval is None
            assert isinstance(pred.in_domain, bool)
            assert pred.endpoint == _BIN.name
            assert pred.model_version.startswith("branchB-lightgbm-")


class TestApplicabilityDomain:
    def test_far_compound_is_out_of_domain(self) -> None:
        x, y = _binary_data(n=300, d=12, seed=4)
        xt, yt, xc, yc = _split(x, y, n_cal=60, seed=1)
        model = LightGBMPredictor(_BIN, seed=8, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        model.fit(xt, yt, calibration_features=xc, calibration_labels=yc)
        far = np.full((3, x.shape[1]), 6.0)
        preds = model.predict_with_uncertainty(far)
        assert not any(p.in_domain for p in preds), [p.in_domain for p in preds]

    def test_train_point_is_in_domain(self) -> None:
        x, y = _binary_data(n=200, d=10, seed=5)
        xt, yt, xc, yc = _split(x, y, n_cal=50, seed=1)
        model = LightGBMPredictor(_BIN, seed=9, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        model.fit(xt, yt, calibration_features=xc, calibration_labels=yc)
        preds = model.predict_with_uncertainty(xt[:5])
        assert all(p.in_domain for p in preds)

    def test_embed_returns_the_feature_matrix(self) -> None:
        x, _ = _binary_data(n=10, d=4)
        model = LightGBMPredictor(_BIN, seed=1, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        assert np.array_equal(model.embed(x), x)


class TestRegression:
    def test_intervals_are_populated(self) -> None:
        x, y = _regression_data()
        xt, yt, xc, yc = _split(x, y, n_cal=80, seed=1)
        model = LightGBMPredictor(_REG, seed=11, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        model.fit(xt, yt, calibration_features=xc, calibration_labels=yc)
        preds = model.predict_with_uncertainty(x[:5])
        for pred in preds:
            assert pred.conformal_interval is not None
            lo, hi = pred.conformal_interval
            assert lo <= hi
            assert pred.conformal_set is None


class TestModelVersion:
    def test_version_names_the_artefact(self) -> None:
        x, y = _binary_data(n=80)
        xt, yt, xc, yc = _split(x, y, n_cal=30, seed=1)
        model = LightGBMPredictor(_BIN, seed=3, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        model.fit(xt, yt, calibration_features=xc, calibration_labels=yc)
        assert model.model_version.startswith("branchB-lightgbm-")
        # A version that does not change when the seed changes would be a hand-typed string.
        other = LightGBMPredictor(_BIN, seed=4, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        other.fit(xt, yt, calibration_features=xc, calibration_labels=yc)
        assert model.model_version != other.model_version


class TestEmbedChoice:
    def test_leaf_embedding_would_flag_far_compounds_in_domain(self) -> None:
        """Documents *why* embed returns the feature matrix, not leaf co-occurrence.

        Measured: on leaf embeddings every far compound collapses to one leaf path and the
        kNN AD scores them as in-domain; on the feature matrix they are out-of-domain.
        This test pins the failure of the rejected alternative so the choice is reviewable.
        """
        x, y = _binary_data(n=300, d=12, seed=6)
        xt, yt, xc, yc = _split(x, y, n_cal=60, seed=1)
        model = LightGBMPredictor(_BIN, seed=8, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        model.fit(xt, yt, calibration_features=xc, calibration_labels=yc)
        far = np.full((5, x.shape[1]), 6.0)
        # Feature-space AD (what the model uses):
        assert not model.predict_with_uncertainty(far)[0].in_domain
        # Leaf-space AD (the rejected alternative): far compounds share one leaf path.
        leaf = model._members[0].predict(xt, pred_leaf=True)
        far_leaf = model._members[0].predict(far, pred_leaf=True)
        ad = KNNApplicabilityDomain().fit(leaf)
        thr = ad.threshold_from_train(95.0)
        assert ad.in_domain(far_leaf, thr).all(), "leaf embedding fails to flag far compounds"


class TestConformalIntervalIsIndependentOfTheBatch:
    """A molecule's conformal interval must not depend on what was submitted with it.

    The Mondrian group edges are frozen on the calibration predictions at fit time.
    Re-deriving them from each predicted batch (``point.min()``/``point.max()`` of the
    call) made the same molecule receive a different group -- and therefore a different
    group's quantile -- depending on batch composition, and made a single-molecule call
    collapse every row into group 0.  That breaks the per-group conditioning ADR-0003
    requires, so these tests pin the invariant rather than the implementation.
    """

    def _fitted(self) -> tuple[LightGBMPredictor, np.ndarray]:
        x, y = _regression_data(n=300, seed=3)
        xc, yc = _regression_data(n=150, seed=4)
        model = LightGBMPredictor(_REG, seed=11, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        model.fit(x, y, calibration_features=xc, calibration_labels=yc)
        xt, _ = _regression_data(n=60, seed=5)
        return model, xt

    def test_one_at_a_time_matches_the_full_batch(self) -> None:
        model, xt = self._fitted()
        batch = model.predict_with_uncertainty(xt)
        for i, expected in enumerate(batch):
            alone = model.predict_with_uncertainty(xt[i : i + 1])[0]
            assert alone.conformal_interval is not None
            assert expected.conformal_interval is not None
            assert alone.conformal_interval == pytest.approx(expected.conformal_interval), (
                f"row {i}: predicted alone -> {alone.conformal_interval}, "
                f"in the full batch -> {expected.conformal_interval}; the interval "
                "changed with batch composition"
            )

    def test_a_narrow_subset_matches_the_full_batch(self) -> None:
        model, xt = self._fitted()
        batch = model.predict_with_uncertainty(xt)
        subset = model.predict_with_uncertainty(xt[:3])
        for i, (got, expected) in enumerate(zip(subset, batch[:3], strict=True)):
            assert got.conformal_interval == pytest.approx(expected.conformal_interval), (
                f"row {i}: in a 3-row batch -> {got.conformal_interval}, "
                f"in the 60-row batch -> {expected.conformal_interval}"
            )

    def test_group_edges_come_from_calibration_not_from_the_predicted_batch(self) -> None:
        model, xt = self._fitted()
        edges = model._group_edges
        assert edges is not None
        model.predict_with_uncertainty(xt * 100.0)
        assert model._group_edges is not None
        assert np.allclose(model._group_edges, edges), (
            "predicting on a rescaled batch moved the frozen group edges from "
            f"{edges} to {model._group_edges}"
        )

    def test_more_than_one_group_is_actually_exercised(self) -> None:
        """Guard against the invariant holding vacuously because everything is group 0."""
        model, xt = self._fitted()
        point = model.predict(xt)
        groups = model._regression_groups(point)
        assert len(set(groups.tolist())) > 1, (
            f"every row landed in one group ({sorted(set(groups.tolist()))}), so the "
            "batch-independence tests above would pass even with per-batch edges"
        )
