"""Structure identity: keys and tautomer canonicalization.

Identity rules are governed by ADR-0001.  A Structure Key has two levels: the
full InChIKey (stereo-sensitive) and the 14-character skeleton block
(stereo-insensitive).  Bare canonical SMILES is never used as identity.
"""

from __future__ import annotations

from typing import Any

from rdkit.Chem.MolStandardize import rdMolStandardize

from chemops.types import StandardizedStructure, StructureKey

_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()
_TAUTOMER_ENUMERATOR.SetRemoveSp3Stereo(False)


def structure_key(structure: StandardizedStructure) -> StructureKey:
    """Compute the Structure Key for a StandardizedStructure.

    Returns both the full InChIKey and the 14-character skeleton key, taken from
    the keys already stored on the structure — never re-derived from SMILES.
    """
    return StructureKey(full=structure.inchikey, skeleton=structure.inchikey_skeleton)


def canonical_tautomer(mol: Any) -> Any:
    """Return the canonical tautomer of a molecule.

    Uses RDKit's ``TautomerEnumerator.Canonicalize``.  Tautomers must be
    canonicalized before keying so that tautomer pairs collapse to the same
    Structure Key (ADR-0001 §Decision 2).
    """
    return _TAUTOMER_ENUMERATOR.Canonicalize(mol)
