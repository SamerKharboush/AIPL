"""Nested cross-validation runner.

Per ADR-0003: 5 inner folds, ≥3 seeds.  A single split is disallowed for selection.
Phase 2 implementation per PLAN.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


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

    def run(self, *args: object, **kwargs: object) -> None:
        """Execute nested CV.

        Phase 2: outer loop over seeds, inner loop over folds, model selection,
        final evaluation on test fold.
        """
        raise NotImplementedError("Phase 2: NestedCVRunner.run()")
