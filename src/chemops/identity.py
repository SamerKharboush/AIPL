"""Structure identity: keys and tautomer canonicalization.

Identity rules are governed by ADR-0001.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from chemops.types import StandardizedStructure, StructureKey

if TYPE_CHECKING:
    pass


def structure_key(structure: StandardizedStructure) -> StructureKey:
    """Compute the Structure Key for a StandardizedStructure.

    Returns both the full InChIKey and the 14-character skeleton key.
    Bare canonical SMILES is never used as identity (ADR-0001).

    Phase 1: compute InChIKey from the standardized structure.
    """
    raise NotImplementedError("Phase 1: structure_key()")


def canonical_tautomer(mol: Any) -> Any:
    """Return the canonical tautomer of a molecule.

    Tautomers must be canonicalized before keying so that tautomer pairs
    collapse to the same Structure Key (ADR-0001 §Decision 2).

    Phase 1: RDKit MolStandardize tautomer canonicalizer.
    """
    raise NotImplementedError("Phase 1: canonical_tautomer()")
