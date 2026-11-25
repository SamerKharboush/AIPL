"""Nested cross-validation runner.

Per ADR-0003: 5 inner folds, ≥3 seeds.  A single split is disallowed for selection.
Phase 2 per PLAN.md.

The structural guarantee this module exists to provide: the outer test fold is passed to
:func:`_select_configuration` **nowhere**.  Selection sees only the outer-train rows, and
the outer test rows are touched exactly once, by the final ``score`` call.  That is a
property of the code, not a comment, and ``tests/test_nested_cv.py`` asserts it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


class _FitsAndPredicts(Protocol):
    """Structural type for a candidate estimator.

    Phase 3 passes a ``Predictor``; any object with ``fit``/``predict`` works here.
    """

    def fit(self, features: NDArray[Any], labels: NDArray[Any]) -> None: ...

    def predict(self, features: NDArray[Any]) -> NDArray[Any]: ...


@dataclass(frozen=True)
class NestedCVResult:
    """Outcome of one nested-CV run.

    ``selected`` is the winning configuration, ``inner_scores`` its per-(seed, fold)
    scores, and ``outer_score`` the single score on the untouched outer test fold.
    """

    selected: Any
    inner_scores: list[float]
    outer_score: float
    seeds: tuple[int, ...]
    n_inner_folds: int
    outer_n_rows: int
    config_scores: dict[str, list[float]] = field(default_factory=dict)
    """Per-configuration inner scores, keyed by ``repr(configuration)``."""


class NestedCVRunner:
    """Nested cross-validation for model selection.

    Requires at least 3 seeds and at least 5 inner folds (ADR-0003).
    The test fold is touched exactly once, at the end (ADR-0001 §5).
    """

    def __init__(
        self,
        n_inner_folds: int = 5,
        seeds: Sequence[int] | None = None,
    ) -> None:
        if n_inner_folds < 5:
            raise ValueError(f"n_inner_folds must be >= 5 per ADR-0003, got {n_inner_folds}")
        if seeds is None or len(seeds) < 3:
            n = 0 if seeds is None else len(seeds)
            raise ValueError(f"seeds must have >= 3 entries per ADR-0003, got {n}")
        self.n_inner_folds = n_inner_folds
        self.seeds = list(seeds)

    def run(
        self,
        features: NDArray[Any],
        labels: NDArray[Any],
        configurations: Sequence[Any],
        *,
        make_estimator: Any,
        score: Any,
        test_mask: NDArray[Any] | None = None,
    ) -> NestedCVResult:
        """Execute nested CV and score the winner once on the outer test fold.

        Parameters
        ----------
        features, labels
            The full dataset, rows aligned.
        configurations
            Candidate configurations.  A configuration is any object; it is passed
            verbatim to ``make_estimator`` and recorded by ``repr`` in the result.
        make_estimator
            ``make_estimator(configuration) -> object`` with ``fit(features, labels)`` and
            ``predict(features)``.  Called fresh per fold so no state leaks between folds.
        score
            ``score(labels, predictions) -> float``.  Higher is better; the maximum mean
            inner score wins.
        test_mask
            Boolean mask over rows marking the outer test fold.  These rows are invisible
            to selection: they are excluded from every inner fold and used only for the
            single final ``score`` call.  ``None`` means an empty test fold, in which case
            ``outer_score`` is ``nan`` and ``outer_n_rows`` is 0.

        Returns
        -------
        NestedCVResult
        """
        x = np.asarray(features)
        y = np.asarray(labels)
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"length mismatch: {x.shape[0]} features vs {y.shape[0]} labels")
        if not configurations:
            raise ValueError("configurations must not be empty")
        if test_mask is None:
            test_mask = np.zeros(x.shape[0], dtype=bool)
        else:
            test_mask = np.asarray(test_mask, dtype=bool)
            if test_mask.shape[0] != x.shape[0]:
                raise ValueError("test_mask must have one entry per row")

        # Outer-train pool: everything the selector is allowed to see.
        pool = np.nonzero(~test_mask)[0]
        if pool.size < self.n_inner_folds:
            raise ValueError(
                f"outer-train pool has {pool.size} rows, fewer than the {self.n_inner_folds} "
                "inner folds required"
            )

        config_scores: dict[str, list[float]] = {repr(c): [] for c in configurations}
        for seed in self.seeds:
            for fold_scores in self._inner_fold_scores(
                x[pool], y[pool], configurations, make_estimator, score, seed
            ):
                for config, value in zip(configurations, fold_scores, strict=True):
                    config_scores[repr(config)].append(value)

        means = {key: float(np.mean(vals)) for key, vals in config_scores.items()}
        best_key = max(means, key=lambda k: means[k])
        selected = configurations[[repr(c) for c in configurations].index(best_key)]

        # The only place the outer test rows are read.
        test_idx = np.nonzero(test_mask)[0]
        if test_idx.size == 0:
            outer_score = float("nan")
        else:
            estimator = make_estimator(selected)
            estimator.fit(x[pool], y[pool])
            outer_score = float(score(y[test_idx], estimator.predict(x[test_idx])))

        return NestedCVResult(
            selected=selected,
            inner_scores=config_scores[best_key],
            outer_score=outer_score,
            seeds=tuple(self.seeds),
            n_inner_folds=self.n_inner_folds,
            outer_n_rows=int(test_idx.size),
            config_scores=config_scores,
        )

    def _inner_fold_scores(
        self,
        x: NDArray[Any],
        y: NDArray[Any],
        configurations: Sequence[Any],
        make_estimator: Any,
        score: Any,
        seed: int,
    ) -> list[list[float]]:
        """Score every configuration on every inner fold of one seed.

        Returns one list of scores per fold, each aligned with ``configurations``.
        """
        n = x.shape[0]
        order = np.random.default_rng(seed).permutation(n)
        folds = np.array_split(order, self.n_inner_folds)
        per_fold: list[list[float]] = []
        for i in range(self.n_inner_folds):
            val = folds[i]
            train = np.concatenate([folds[j] for j in range(self.n_inner_folds) if j != i])
            scores: list[float] = []
            for config in configurations:
                estimator = make_estimator(config)
                estimator.fit(x[train], y[train])
                scores.append(float(score(y[val], estimator.predict(x[val]))))
            per_fold.append(scores)
        return per_fold
