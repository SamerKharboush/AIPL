"""Bemis-Murcko scaffold extraction.

Phase 1 implementation per PLAN.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rdkit.Chem.Scaffolds import MurckoScaffold

from chemops.types import StandardizedStructure

if TYPE_CHECKING:
    pass


def bemis_murcko_scaffold(structure: StandardizedStructure) -> str:
    """Return the Bemis-Murcko scaffold SMILES for a StandardizedStructure.

    An acyclic molecule has no ring system, so RDKit returns the empty string
    ``""``.  Callers (e.g. ``split_scaffold``) must treat ``""`` as a valid
    shared scaffold group rather than an error.
    """
    return str(MurckoScaffold.MurckoScaffoldSmiles(smiles=structure.smiles))
