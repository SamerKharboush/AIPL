"""Train/validation/test/calibration split generation.

All splits require an explicit seed — no default.  Per AGENTS.md reproducibility
rule (non-negotiable 5).  Phase 1 implementation per PLAN.md.

Hard invariants for every split kind:

* the four index sets (train, validation, test, calibration) are pairwise disjoint
* their union is every input index
* ``calibration`` is ``None`` when no calibration fraction is requested, and
  otherwise disjoint from train and validation (ADR-0003)
* identical seed and input reproduce an identical ``Split``
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from chemops.scaffolds import bemis_murcko_scaffold
from chemops.types import Split, SplitKind

if TYPE_CHECKING:
    from collections.abc import Sequence

    from chemops.types import StandardizedStructure


def _validate_fractions(
    test_fraction: float,
    validation_fraction: float,
    calibration_fraction: float | None,
) -> float:
    """Validate fractions and return the calibration fraction (0.0 if None)."""
    cal = 0.0 if calibration_fraction is None else calibration_fraction
    for name, f in (
        ("test_fraction", test_fraction),
        ("validation_fraction", validation_fraction),
        ("calibration_fraction", cal),
    ):
        if not 0.0 <= f < 1.0:
            raise ValueError(f"{name} must be in [0, 1), got {f}")
    total = test_fraction + validation_fraction + cal
    if total >= 1.0:
        raise ValueError(f"test + validation + calibration fractions must sum to < 1, got {total}")
    return cal


def _finalize(
    n: int,
    train: list[int],
    validation: list[int],
    test: list[int],
    calibration: list[int] | None,
    kind: SplitKind,
) -> Split:
    """Sort each index set and assert the disjointness + coverage invariants."""
    train.sort()
    validation.sort()
    test.sort()
    if calibration is not None:
        calibration.sort()

    sets = [set(train), set(validation), set(test)]
    if calibration is not None:
        sets.append(set(calibration))
    seen: set[int] = set()
    for s in sets:
        if seen & s:
            raise AssertionError("split index sets are not disjoint")
        seen |= s
    if seen != set(range(n)):
        raise AssertionError("split index sets do not cover every input index")

    return Split(
        train=train,
        validation=validation,
        test=test,
        calibration=calibration,
        kind=kind,
    )


def split_random(
    structures: Sequence[StandardizedStructure],
    *,
    seed: int,
    test_fraction: float = 0.2,
    validation_fraction: float = 0.1,
    calibration_fraction: float | None = None,
) -> Split:
    """Create a random train/validation/test/calibration split.

    A seeded permutation of indices is carved into contiguous blocks sized by the
    fractions.  ``calibration_fraction=None`` yields ``calibration=None``.
    """
    cal = _validate_fractions(test_fraction, validation_fraction, calibration_fraction)
    n = len(structures)
    perm = np.random.default_rng(seed).permutation(n).tolist()

    n_test = round(test_fraction * n)
    n_val = round(validation_fraction * n)
    n_cal = round(cal * n) if calibration_fraction is not None else 0

    test = perm[:n_test]
    validation = perm[n_test : n_test + n_val]
    calibration = perm[n_test + n_val : n_test + n_val + n_cal] if n_cal else None
    train = perm[n_test + n_val + n_cal :]

    return _finalize(n, train, validation, test, calibration, SplitKind.RANDOM)


def split_scaffold(
    structures: Sequence[StandardizedStructure],
    *,
    seed: int,
    test_fraction: float = 0.2,
    validation_fraction: float = 0.1,
    calibration_fraction: float | None = None,
) -> Split:
    """Create a scaffold-based split (Bemis-Murcko).

    Molecules are grouped by Bemis-Murcko scaffold; whole scaffold groups are
    assigned to one side only, so no scaffold ever spans a boundary.  Groups are
    ordered largest-first (deterministic; ties broken by scaffold SMILES) and
    dealt to **train** first, then validation, then calibration, with the
    remaining, rarest scaffolds going to test.

    The direction matters: the common scaffolds belong in train and the rare ones
    in test, so the test set measures generalization to unseen chemistry.  Dealing
    the largest groups to test instead would fill it with the most familiar
    scaffolds and inflate every reported metric — the exact failure ADR-0001 and
    SPEC.md section 5.2 exist to prevent.  ``tests/test_splits.py`` asserts the
    direction so a refactor cannot silently flip it.

    Acyclic molecules share the empty-string scaffold and are treated as one group.

    ``seed`` is accepted for API symmetry and recorded for provenance; the
    assignment itself is deterministic given the structures and does not use it.
    """
    _validate_fractions(test_fraction, validation_fraction, calibration_fraction)
    n = len(structures)

    groups: dict[str, list[int]] = {}
    for i, s in enumerate(structures):
        groups.setdefault(bemis_murcko_scaffold(s), []).append(i)

    # Largest groups first; ties broken by scaffold SMILES for determinism.
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    n_test = round(test_fraction * n)
    n_val = round(validation_fraction * n)
    n_cal = round(calibration_fraction * n) if calibration_fraction is not None else 0
    n_train = n - n_test - n_val - n_cal

    test: list[int] = []
    validation: list[int] = []
    calibration: list[int] = []
    train: list[int] = []

    # Deal whole scaffold groups largest-first to train, then validation, then
    # calibration; the rarest scaffolds fall through to test.
    targets = [(train, n_train), (validation, n_val), (calibration, n_cal)]
    ti = 0
    for _, members in ordered:
        while ti < len(targets) and len(targets[ti][0]) >= targets[ti][1]:
            ti += 1
        if ti < len(targets):
            targets[ti][0].extend(members)
        else:
            test.extend(members)

    return _finalize(n, train, validation, test, calibration if n_cal else None, SplitKind.SCAFFOLD)


def split_temporal(
    structures: Sequence[StandardizedStructure],
    dates: Sequence[object],
    *,
    seed: int,
    test_fraction: float = 0.2,
    validation_fraction: float = 0.1,
    calibration_fraction: float | None = None,
) -> Split:
    """Create a temporal split (train = older, test = newer).

    Molecules are ordered by ``dates`` ascending; ties break by original index so
    the ordering is total and deterministic.  The earliest fraction goes to
    train, the latest to test, with validation and calibration in between.

    ``seed`` is unused for ordering (time is the ordering key) but is accepted
    and recorded for provenance, so every split kind shares one signature.
    """
    if len(dates) != len(structures):
        raise ValueError("dates and structures must have the same length")
    cal = _validate_fractions(test_fraction, validation_fraction, calibration_fraction)
    n = len(structures)

    order = sorted(range(n), key=lambda i: (dates[i], i))

    n_test = round(test_fraction * n)
    n_val = round(validation_fraction * n)
    n_cal = round(cal * n) if calibration_fraction is not None else 0

    # Latest -> test, then validation, then calibration; earliest -> train.
    test = order[n - n_test :]
    validation = order[n - n_test - n_val : n - n_test]
    calibration = order[n - n_test - n_val - n_cal : n - n_test - n_val] if n_cal else None
    train = order[: n - n_test - n_val - n_cal]

    return _finalize(n, train, validation, test, calibration if n_cal else None, SplitKind.TEMPORAL)
