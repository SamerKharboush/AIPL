"""Opt-in repair of a split that the leakage gate refused.

Removing test rows is safe in one direction only: a test molecule with a near-twin in
training is *easier* than an independent test molecule, so removing it makes the test
set strictly harder.  That is the entire justification for this pass.  It never removes
training rows, because changing the training data would change the model and make the
result incomparable to the unrepaired arm.

The near-duplicate rule is not implemented here.  ``trustbioeval.audit`` owns the count
Tanimoto scoring; this module consumes its pair list so the repair pass cannot drift
from the audit's metric, threshold semantics or strict ``>`` comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from trustbioeval.audit import near_duplicate_pairs

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray


@dataclass(frozen=True)
class RepairOutcome:
    """Which test positions a repair removes, and why.

    ``removed_test_indices`` are positions **into the test index array**, sorted
    ascending.  ``removed_by_reason`` partitions those rows: a row that qualifies both
    as a near-duplicate and as a shared-scaffold row is counted once, under
    ``near_duplicate``.  Both keys are always present, even when zero.
    """

    removed_test_indices: tuple[int, ...]
    removed_by_reason: Mapping[str, int]
    n_test_before: int
    n_test_after: int


def repair_test_set(
    *,
    train_fingerprints: NDArray[Any],
    test_fingerprints: NDArray[Any],
    train_scaffolds: Sequence[str],
    test_scaffolds: Sequence[str],
    near_duplicate_threshold: float = 0.85,
    repair_scaffolds: bool,
) -> RepairOutcome:
    """Choose test rows to drop from a split whose first audit was dirty.

    A test row is removed if any train row exceeds ``near_duplicate_threshold`` under
    the audit's count Tanimoto (strictly ``>``), or, when ``repair_scaffolds`` is true,
    if its scaffold string appears in ``train_scaffolds``.  The empty acyclic scaffold
    ``""`` counts as a scaffold.  No train row is ever removed.
    """
    train = np.asarray(train_fingerprints)
    test = np.asarray(test_fingerprints)
    if train.ndim != 2 or test.ndim != 2:
        raise ValueError("fingerprints must be 2-D (n_rows, n_bits)")
    if len(train_scaffolds) != train.shape[0] or len(test_scaffolds) != test.shape[0]:
        raise ValueError("scaffold sequences must have one entry per fingerprint row")

    pairs = near_duplicate_pairs(train, test, threshold=near_duplicate_threshold)
    near_duplicate: set[int] = {test_index for _, test_index, _ in pairs}

    shared_scaffold: set[int] = set()
    if repair_scaffolds:
        train_scaffold_set = set(train_scaffolds)
        shared_scaffold = {
            index for index, scaffold in enumerate(test_scaffolds) if scaffold in train_scaffold_set
        }

    removed = tuple(sorted(near_duplicate | shared_scaffold))
    counts = {
        "near_duplicate": len(near_duplicate),
        # A row flagged by both reasons is already accounted for as a near-duplicate.
        "scaffold_shared": len(shared_scaffold - near_duplicate),
    }
    return RepairOutcome(
        removed_test_indices=removed,
        removed_by_reason=counts,
        n_test_before=test.shape[0],
        n_test_after=test.shape[0] - len(removed),
    )
