"""Leakage audit: checks for structural, near-duplicate, scaffold, and temporal leakage.

Per ADR-0001 and PLAN.md Phase 2.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from trustbioeval.types import LeakageFinding, LeakageReport

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


class _HasStructureKey(Protocol):
    """Structural type for objects with a Structure Key.

    trustbioeval must not import chemops (AGENTS.md boundary rule).
    It receives key objects that satisfy this protocol.
    """

    full: str
    skeleton: str


def audit_split(
    train_keys: Sequence[_HasStructureKey],
    test_keys: Sequence[_HasStructureKey],
    *,
    train_fingerprints: NDArray[Any] | None = None,
    test_fingerprints: NDArray[Any] | None = None,
    near_duplicate_threshold: float = 0.85,
    scaffold_smiles_train: Sequence[str] | None = None,
    scaffold_smiles_test: Sequence[str] | None = None,
) -> LeakageReport:
    """Run the full leakage audit on a Split.

    Checks: structure key crossing, near-duplicates (Tanimoto), scaffold overlap,
    and temporal violations (when dates are provided).

    Phase 2: full audit pipeline.
    """
    raise NotImplementedError("Phase 2: audit_split()")


def check_structure_key_crossing(
    train_keys: Sequence[_HasStructureKey],
    test_keys: Sequence[_HasStructureKey],
) -> list[LeakageFinding]:
    """Check for Structure Key crossings between train and test.

    Two keys are leakage-equal if EITHER full or skeleton matches (ADR-0001).

    Phase 2: cross-reference with leakage_equal().
    """
    raise NotImplementedError("Phase 2: check_structure_key_crossing()")


def check_near_duplicates(
    train_fingerprints: NDArray[Any],
    test_fingerprints: NDArray[Any],
    *,
    threshold: float = 0.85,
) -> list[LeakageFinding]:
    """Check for near-duplicates across the split boundary using Tanimoto similarity.

    ECFP4 Tanimoto above the threshold is reported, not silently allowed (ADR-0001 §3).

    Phase 2: Tanimoto matrix computation.
    """
    raise NotImplementedError("Phase 2: check_near_duplicates()")


def check_scaffold_overlap(
    scaffold_smiles_train: Sequence[str],
    scaffold_smiles_test: Sequence[str],
) -> list[LeakageFinding]:
    """Check for scaffold overlap between train and test.

    Phase 2: Bemis-Murcko scaffold comparison.
    """
    raise NotImplementedError("Phase 2: check_scaffold_overlap()")


def check_temporal_violations(
    train_dates: Sequence[str],
    test_dates: Sequence[str],
) -> list[LeakageFinding]:
    """Check for temporal leakage: test measurements that predate training measurements.

    Phase 2: date comparison.
    """
    raise NotImplementedError("Phase 2: check_temporal_violations()")
