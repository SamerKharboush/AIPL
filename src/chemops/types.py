"""Core types for chemistry operations.

Identity and leakage rules are governed by ADR-0001.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class StandardizedStructure:
    """A molecule after validation, sanitization, salt/solvate stripping, charge neutralization,
    and tautomer canonicalization.

    Everything downstream consumes Standardized Structures, never raw SMILES.
    """

    smiles: str
    """Standardized canonical SMILES."""

    inchikey: str
    """Full InChIKey (27 chars, stereo-sensitive)."""

    inchikey_skeleton: str
    """First 14 characters of the InChIKey (stereo-insensitive skeleton block)."""

    mol_block: str | None = None
    """Optional MOL block representation."""


@dataclass(frozen=True)
class StructureKey:
    """Identity used for deduplication and leakage detection.

    Two keys are *leakage-equal* if EITHER field matches — either the full key or the
    skeleton key.  This implements ADR-0001 §Decision 1: a match at either level is a
    duplicate for leakage purposes.
    """

    full: str
    skeleton: str

    def leakage_equal(self, other: StructureKey) -> bool:
        """Return True if either the full or skeleton key matches.

        This is the ADR-0001 leakage rule: a tautomer pair matches on skeleton,
        a stereoisomer pair matches on skeleton (different full keys).  Canonical SMILES
        alone is never used for identity.
        """
        return self.full == other.full or self.skeleton == other.skeleton


class RejectionReason(StrEnum):
    """Why a SMILES string was rejected during validation."""

    INVALID_SMILES = "invalid_smiles"
    SANITIZATION_FAILED = "sanitization_failed"
    MIXTURE = "mixture"
    NO_ORGANIC_COMPONENT = "no_organic_component"
    TOO_LARGE = "too_large"
    UNSUPPORTED_ELEMENT = "unsupported_element"


@dataclass(frozen=True)
class _Accepted:
    """Internal: a validation result that carries a StandardizedStructure."""

    structure: StandardizedStructure


@dataclass(frozen=True)
class _Rejected:
    """Internal: a validation result that carries a RejectionReason and message."""

    reason: RejectionReason
    message: str


# ValidationResult is a tagged union — callers must handle both variants.
ValidationResult = _Accepted | _Rejected
"""Result of validating or standardizing a SMILES string.

Never model rejection as None.  Callers must pattern-match or isinstance-check.
"""


class SplitKind(StrEnum):
    """Kind of train/validation/test split."""

    RANDOM = "random"
    SCAFFOLD = "scaffold"
    TEMPORAL = "temporal"


@dataclass(frozen=True)
class Split:
    """An assignment of indices to train / validation / test / calibration.

    The calibration split is dedicated to conformal prediction calibration (ADR-0003)
    and must never overlap with train or validation.
    """

    train: Sequence[int]
    validation: Sequence[int]
    test: Sequence[int]
    calibration: Sequence[int] | None
    kind: SplitKind
