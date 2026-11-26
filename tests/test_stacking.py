"""StackedPredictor: out-of-fold discipline, unavailable-branch skip, single-branch degrade.

The out-of-fold test is structural: a branch that returns a constant it memorised from
its training rows would win the meta-learner if in-sample predictions leaked; the test
builds exactly such a branch and asserts it cannot win.
"""

from __future__ import annotations

import numpy as np
import pytest

from admet_models.branch_a import BranchAPredictor
from admet_models.branch_b import LightGBMPredictor
from admet_models.branch_c import BranchCPredictor
from admet_models.stacking import StackedPredictor
from admet_models.types import Endpoint, TaskType
from tests.fixtures.lgbm_params import TEST_SCALE_LGBM_PARAMS

_BIN = Endpoint(name="stack_bin", task_type=TaskType.BINARY, unit="", primary_metric="auroc")


def _data(n: int = 300, d: int = 10, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    beta = np.zeros(d)
    beta[0] = 2.0
    y = (x @ beta + rng.normal(scale=0.3, size=n) > 0).astype(int)
    return x, y


def _split(
    x: np.ndarray, y: np.ndarray, n_cal: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(x.shape[0])
    cal, train = perm[:n_cal], perm[n_cal:]
    return x[train], y[train], x[cal], y[cal]


def _branch_b(seed: int = 1) -> LightGBMPredictor:
    return LightGBMPredictor(_BIN, seed=seed, n_members=3, lgbm_params=TEST_SCALE_LGBM_PARAMS)


class _MemorisingBranch:
    """A fake branch that memorises its training labels and predicts them back.

    If the meta-learner ever saw in-sample predictions this branch would score perfectly
    and win.  Out-of-fold discipline is what stops it.
    """

    def __init__(self, endpoint: Endpoint, *, seed: int) -> None:
        self.endpoint = endpoint
        self.seed = seed
        self._memorised: np.ndarray | None = None

    def fit(self, features, labels, *, calibration_features=None, calibration_labels=None):
        self._memorised = np.asarray(labels).copy()

    def predict(self, features):
        # Returns the memorised training labels (truncated/padded to the query length).
        # In-sample this is a perfect prediction; out-of-fold (rows the branch never saw)
        # it is unrelated to the truth and scores ~0.5.  If the meta-learner ever saw
        # in-sample predictions this branch would win; OOF discipline stops it.
        n = np.asarray(features).shape[0]
        m = self._memorised
        if m.shape[0] >= n:
            return m[:n].astype(float)
        return np.resize(m, n).astype(float)

    def predict_with_uncertainty(self, features):
        raise NotImplementedError

    def embed(self, features):
        return np.asarray(features)

    @classmethod
    def is_available(cls) -> bool:
        return True


class TestSingleBranchDegrades:
    def test_one_available_branch_is_selected_without_a_selection_loop(self) -> None:
        x, y = _data()
        xt, yt, _, _ = _split(x, y, n_cal=60, seed=1)
        stack = StackedPredictor([_branch_b()], endpoint=_BIN, seed=5)
        result = stack.fit(xt, yt)
        assert result.single_branch is True
        assert result.selection is None
        assert result.skipped == {}
        assert result.n_rows == xt.shape[0]
        # The selected branch is fitted and can predict.
        assert stack.predict(x[:3]).shape == (3,)


class TestUnavailableBranchesSkipped:
    def test_unavailable_branches_are_skipped_with_a_reason(self) -> None:
        x, y = _data()
        xt, yt, _, _ = _split(x, y, n_cal=60, seed=1)
        stack = StackedPredictor(
            [BranchAPredictor(_BIN, seed=1), _branch_b(), BranchCPredictor(_BIN, seed=1)],
            endpoint=_BIN,
            seed=5,
        )
        result = stack.fit(xt, yt)
        assert set(result.skipped) == {"BranchAPredictor", "BranchCPredictor"}
        assert all("Phase 3b" in reason for reason in result.skipped.values())
        # Only Branch B remains -> single-branch degrade.
        assert result.single_branch is True
        assert isinstance(result.selected, LightGBMPredictor)

    def test_all_unavailable_selects_nothing(self) -> None:
        x, y = _data(n=60)
        stack = StackedPredictor(
            [BranchAPredictor(_BIN, seed=1), BranchCPredictor(_BIN, seed=1)],
            endpoint=_BIN,
            seed=5,
        )
        result = stack.fit(x, y)
        assert result.selected is None
        assert len(result.skipped) == 2
        with pytest.raises(RuntimeError, match="no branch was available"):
            stack.predict(x[:2])


class TestOutOfFoldDiscipline:
    def test_in_sample_predictions_cannot_reach_the_meta_learner(self) -> None:
        """A branch that would win on in-sample predictions must not win.

        The meta-learner sees only the OOF matrix.  A memorising branch scores ~0.5
        out-of-fold (constant prediction) while the honest LightGBM branch scores well,
        so the honest branch must be selected.  If in-sample predictions leaked, the
        memorising branch would score 1.0 and win.
        """
        x, y = _data(n=400, d=10, seed=2)
        xt, yt, _, _ = _split(x, y, n_cal=80, seed=1)
        stack = StackedPredictor(
            [_MemorisingBranch(_BIN, seed=1), _branch_b(seed=2)],
            endpoint=_BIN,
            seed=5,
        )
        result = stack.fit(xt, yt)
        assert not result.single_branch
        assert isinstance(result.selected, LightGBMPredictor), (
            f"memorising branch won: {result.selected!r}"
        )

    def test_oof_matrix_is_out_of_fold_not_in_sample(self) -> None:
        """The OOF matrix must differ from what an in-sample fit would produce."""
        # Noisier labels so in-sample accuracy is materially above OOF; with a clean
        # signal both saturate and the comparison is uninformative.
        rng = np.random.default_rng(3)
        n, d = 400, 8
        x = rng.normal(size=(n, d))
        beta = np.zeros(d)
        beta[0] = 1.0
        logits = x @ beta + rng.normal(scale=2.0, size=n)  # high noise
        y = (logits > 0).astype(int)
        xt, yt = x[50:], y[50:]
        # With one branch there is no selection, so the OOF matrix is not built; use two
        # branches to force the OOF path.
        stack2 = StackedPredictor([_branch_b(), _branch_b(seed=9)], endpoint=_BIN, seed=5)
        stack2.fit(xt, yt)
        oof = stack2._oof_matrix
        assert oof is not None
        # In-sample predictions would be near-perfect; OOF must be materially worse.
        # Compare: OOF accuracy vs a model fit and scored on its own training rows.
        rng = np.random.default_rng(1)
        perm = rng.permutation(xt.shape[0])
        cal, fit_idx = perm[:60], perm[60:]
        fitted = _branch_b()
        fitted.fit(
            xt[fit_idx],
            yt[fit_idx],
            calibration_features=xt[cal],
            calibration_labels=yt[cal],
        )
        insample_pred = fitted.predict(xt)
        insample_acc = float(np.mean((insample_pred >= 0.5) == yt))
        oof_acc = float(np.mean((oof[:, 0] >= 0.5) == yt))
        assert oof_acc < insample_acc, (
            f"OOF accuracy {oof_acc} must be below in-sample {insample_acc}"
        )


class TestSelectionUsesNestedCV:
    def test_selection_result_carries_nested_cv_provenance(self) -> None:
        x, y = _data(n=400, d=10, seed=4)
        xt, yt, _, _ = _split(x, y, n_cal=80, seed=1)
        stack = StackedPredictor([_branch_b(), _branch_b(seed=9)], endpoint=_BIN, seed=5)
        result = stack.fit(xt, yt)
        assert result.selection is not None
        assert result.selection.n_inner_folds >= 5
        assert len(result.selection.seeds) >= 3
        # The outer fold is never touched by selection: outer_n_rows is 0 here because
        # no test mask was supplied.
        assert result.selection.outer_n_rows == 0
