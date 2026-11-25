"""Train/validation/test/calibration split generation.

All splits require an explicit seed — no default.  Per AGENTS.md reproducibility rule.
Phase 1 implementation per PLAN.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from chemops.types import Split

if TYPE_CHECKING:
    from collections.abc import Sequence

    from chemops.types import StandardizedStructure


def split_random(
    structures: Sequence[StandardizedStructure],
    *,
    seed: int,
    test_fraction: float = 0.2,
    validation_fraction: float = 0.1,
    calibration_fraction: float = 0.1,
) -> Split:
    """Create a random train/validation/test/calibration split.

    Phase 1: seeded random permutation.
    """
    raise NotImplementedError("Phase 1: split_random()")


def split_scaffold(
    structures: Sequence[StandardizedStructure],
    *,
    seed: int,
    test_fraction: float = 0.2,
    validation_fraction: float = 0.1,
    calibration_fraction: float = 0.1,
) -> Split:
    """Create a scaffold-based split (Bemis-Murcko).

    Phase 1: scaffold clustering then assignment.
    """
    raise NotImplementedError("Phase 1: split_scaffold()")


def split_temporal(
    structures: Sequence[StandardizedStructure],
    *,
    seed: int,
    test_fraction: float = 0.2,
    validation_fraction: float = 0.1,
    calibration_fraction: float = 0.1,
) -> Split:
    """Create a temporal split (train = older, test = newer).

    Phase 1: requires date annotations; split by time.
    """
    raise NotImplementedError("Phase 1: split_temporal()")
