"""Constrained stacking meta-learner, selected by nested CV.

ADR-0002 §Decision: a three-branch stack combined by a constrained meta-learner selected
inside nested cross-validation, which "may select a single branch".  This module is that
meta-learner, built so it is the right shape for three branches and degrades cleanly to
one.

Two structural guarantees, enforced by construction rather than by comment:

* **Out-of-fold only.**  The meta-learner is fitted on out-of-fold branch predictions
  produced by a K-fold loop over the outer-train pool; a branch's in-sample predictions
  are never handed to it.  The K-fold loop lives here and is the only producer of the
  matrix the meta-learner sees.
* **Selection through the Phase-2 runner.**  Per-endpoint selection is
  ``trustbioeval.nested_cv.NestedCVRunner.run`` (>=5 inner folds, >=3 seeds, outer fold
  touched once).  No second selection loop is written.

A branch that is not available (``is_available()`` is False) is skipped and the reason is
recorded in :class:`StackingResult.skipped` — never silently dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from admet_models.types import TaskType
from trustbioeval.nested_cv import NestedCVRunner

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from admet_models.base import Predictor
    from admet_models.types import Endpoint

_DEFAULT_N_INNER_FOLDS = 5
_DEFAULT_SEEDS = (17, 18, 19)
_DEFAULT_OOF_FOLDS = 5


@dataclass(frozen=True)
class StackingResult:
    """Outcome of fitting the meta-learner for one endpoint.

    ``selected`` is the chosen branch (a single branch, or ``None`` when no branch was
    available).  ``skipped`` maps each unavailable branch's name to the reason it was
    skipped.  ``selection`` is the ``NestedCVResult`` when selection ran, or ``None``
    when it degraded to a single available branch.
    """

    selected: Any
    skipped: dict[str, str] = field(default_factory=dict)
    selection: Any = None
    single_branch: bool = False
    """True when only one branch was available and selection was bypassed by design."""
    n_rows: int = 0
    """Rows the meta-learner was fitted on (0 when nothing was available to fit)."""


def _neg_rmse(labels: NDArray[Any], predictions: NDArray[Any]) -> float:
    return -float(np.sqrt(np.mean((labels - predictions) ** 2)))


def _accuracy(labels: NDArray[Any], predictions: NDArray[Any]) -> float:
    pred = (np.asarray(predictions) >= 0.5).astype(int)
    return float(np.mean(pred == np.asarray(labels)))


class StackedPredictor:
    """Fit a constrained stacking meta-learner over out-of-fold branch predictions.

    Parameters
    ----------
    branches
        Candidate ``Predictor`` instances, one per branch.  A branch whose class exposes
        ``is_available()`` returning ``False`` is skipped with a recorded reason.
    endpoint
        The endpoint being predicted (selects the scoring function).
    seed
        **Required.**  Master seed for the OOF folds and the nested-CV runner.  No
        default (docs/SPEC.md non-negotiable 5).
    n_oof_folds
        Folds used to produce the out-of-fold matrix the meta-learner trains on.
    """

    def __init__(
        self,
        branches: Sequence[Predictor],
        *,
        endpoint: Endpoint,
        seed: int,
        n_oof_folds: int = _DEFAULT_OOF_FOLDS,
    ) -> None:
        if n_oof_folds < 2:
            raise ValueError(f"n_oof_folds must be >= 2, got {n_oof_folds}")
        self.branches = list(branches)
        self.endpoint = endpoint
        self.seed = int(seed)
        self.n_oof_folds = int(n_oof_folds)
        self._result: StackingResult | None = None
        self._oof_matrix: NDArray[Any] | None = None
        self._oof_labels: NDArray[Any] | None = None

    def fit(self, features: NDArray[Any], labels: NDArray[Any]) -> StackingResult:
        """Produce out-of-fold predictions, then select a branch by nested CV."""
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels)
        if x.ndim != 2:
            raise ValueError("features must be 2-D (n_rows, n_dims)")
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"length mismatch: {x.shape[0]} features vs {y.shape[0]} labels")

        available: list[Predictor] = []
        skipped: dict[str, str] = {}
        for branch in self.branches:
            is_available = getattr(type(branch), "is_available", None)
            if callable(is_available) and not is_available():
                reason = getattr(type(branch), "unavailable_reason", lambda: "unavailable")()
                skipped[type(branch).__name__] = reason
                continue
            available.append(branch)

        if not available:
            self._result = StackingResult(selected=None, skipped=skipped)
            return self._result

        if len(available) == 1:
            # Degrade cleanly: one honest branch is shipped alone, and the Model Card
            # says so (ADR-0002).  No selection loop runs because there is nothing to
            # select between.  The branch is still fitted on the full data so the
            # caller can predict immediately.
            model = self._fit_full(available[0], x, y)
            self._result = StackingResult(
                selected=model,
                skipped=skipped,
                selection=None,
                single_branch=True,
                n_rows=int(x.shape[0]),
            )
            return self._result

        oof_matrix, oof_labels = self._out_of_fold(x, y, available)
        self._oof_matrix, self._oof_labels = oof_matrix, oof_labels
        runner = NestedCVRunner(n_inner_folds=_DEFAULT_N_INNER_FOLDS, seeds=list(_DEFAULT_SEEDS))
        selection = runner.run(
            oof_matrix,
            oof_labels,
            configurations=list(range(len(available))),
            make_estimator=_IdentityMetaLearner,
            score=self._score,
        )
        chosen = available[int(selection.selected)]
        model = self._fit_full(chosen, x, y)
        self._result = StackingResult(
            selected=model,
            skipped=skipped,
            selection=selection,
            single_branch=False,
            n_rows=int(x.shape[0]),
        )
        return self._result

    def _fit_full(self, branch: Predictor, x: NDArray[Any], y: NDArray[Any]) -> Predictor:
        """Fit ``branch`` on the full data, holding out a calibration slice it never trains
        on.  Branch B requires a dedicated calibration split (ADR-0003), so the harness
        carves one from the full data rather than letting the branch train on it."""
        model = self._fresh(branch)
        n = x.shape[0]
        n_cal = max(30, round(0.3 * n))
        order = np.random.default_rng(self.seed + 1).permutation(n)
        cal, train = order[:n_cal], order[n_cal:]
        model.fit(
            x[train],
            y[train],
            calibration_features=x[cal],
            calibration_labels=y[cal],
        )
        return model

    def _out_of_fold(
        self, x: NDArray[Any], y: NDArray[Any], branches: Sequence[Predictor]
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Out-of-fold branch predictions: the only matrix the meta-learner ever sees.

        Each row is scored by a branch that did not train on it, so a branch's in-sample
        predictions never reach the meta-learner.  Structural, not a comment: this loop
        is the sole producer of ``_oof_matrix``.  A calibration slice is held out of each
        fold's training rows for the same reason.
        """
        n = x.shape[0]
        order = np.random.default_rng(self.seed).permutation(n)
        folds = np.array_split(order, self.n_oof_folds)
        oof = np.zeros((n, len(branches)), dtype=np.float64)
        for i in range(self.n_oof_folds):
            val = folds[i]
            train = np.concatenate([folds[j] for j in range(self.n_oof_folds) if j != i])
            n_cal = max(30, round(0.3 * train.size))
            cal = train[:n_cal]
            fit_idx = train[n_cal:]
            for b, branch in enumerate(branches):
                model = self._fresh(branch)
                model.fit(
                    x[fit_idx],
                    y[fit_idx],
                    calibration_features=x[cal],
                    calibration_labels=y[cal],
                )
                oof[val, b] = self._branch_predict(model, x[val])
        return oof, y

    def _fresh(self, branch: Predictor) -> Predictor:
        """Return an unfitted clone of ``branch`` so OOF folds share no state."""
        clone = type(branch).__new__(type(branch))
        clone.__dict__.update(branch.__dict__)
        for attr in (
            "_members",
            "_conformal",
            "_ad",
            "_ad_threshold",
            "_model_version",
            "_group_edges",
        ):
            if hasattr(clone, attr):
                setattr(clone, attr, None)
        return clone

    def _branch_predict(self, model: Predictor, x: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(model.predict(x), dtype=np.float64)

    def _score(self, labels: NDArray[Any], predictions: NDArray[Any]) -> float:
        if self.endpoint.task_type is TaskType.BINARY:
            return _accuracy(labels, predictions)
        return _neg_rmse(labels, predictions)

    @property
    def result(self) -> StackingResult:
        if self._result is None:
            raise RuntimeError("StackedPredictor must be fitted before use")
        return self._result

    def predict(self, features: NDArray[Any]) -> NDArray[Any]:
        """Predict with the selected branch (refit on the full training data is the
        caller's job; this predicts with the already-fitted selected branch)."""
        result = self.result
        if result.selected is None:
            raise RuntimeError("no branch was available to fit")
        return np.asarray(result.selected.predict(features), dtype=np.float64)


class _IdentityMetaLearner:
    """Meta-learner that selects one branch column and predicts it unchanged.

    The constrained stacking rule: the meta-learner may pick a single branch.  It is
    fitted per inner fold by ``NestedCVRunner`` and simply records which column won.
    """

    def __init__(self, config: int) -> None:
        self.config = int(config)

    def fit(self, features: NDArray[Any], labels: NDArray[Any]) -> None:
        """No-op: which column to read is fixed by ``config``, so there is nothing to fit.

        Declared because ``NestedCVRunner`` calls ``fit`` on every candidate.  It
        deliberately stores nothing -- holding the fold's labels here would be state the
        meta-learner could read at predict time, which is the leak this class exists to
        make impossible.
        """

    def predict(self, features: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(features, dtype=np.float64)[:, self.config]
