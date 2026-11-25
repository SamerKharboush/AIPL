"""Bemis-Murcko scaffold extraction.

Phase 1 implementation per PLAN.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from chemops.types import StandardizedStructure

if TYPE_CHECKING:
    pass


def bemis_murcko_scaffold(structure: StandardizedStructure) -> str:
    """Return the Bemis-Murcko scaffold SMILES for a StandardizedStructure.

    Phase 1: RDKit MurckoScaffold.
    """
    raise NotImplementedError("Phase 1: bemis_murcko_scaffold()")
