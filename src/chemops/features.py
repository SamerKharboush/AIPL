"""Molecular feature generation: fingerprints and descriptors.

Phase 1 implementation per PLAN.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from chemops.types import StandardizedStructure

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


def ecfp_counts(
    structures: Sequence[StandardizedStructure],
    radius: int = 2,
    n_bits: int = 2048,
) -> NDArray[Any]:
    """Compute ECFP count fingerprints.

    Phase 1: RDKit MorganGenerator with count simulation.
    """
    raise NotImplementedError("Phase 1: ecfp_counts()")


def rdkit_descriptors_2d(structures: Sequence[StandardizedStructure]) -> NDArray[Any]:
    """Compute 2D RDKit descriptors (MW, LogP, TPSA, etc.).

    Phase 1: RDKit Descriptors module.
    """
    raise NotImplementedError("Phase 1: rdkit_descriptors_2d()")


def avalon_fingerprint(
    structures: Sequence[StandardizedStructure],
    n_bits: int = 512,
) -> NDArray[Any]:
    """Compute Avalon fingerprints.

    Phase 1: RDKit AvalonGenerator.
    """
    raise NotImplementedError("Phase 1: avalon_fingerprint()")


def atom_pair_fingerprint(
    structures: Sequence[StandardizedStructure],
    n_bits: int = 2048,
) -> NDArray[Any]:
    """Compute atom-pair fingerprints.

    Phase 1: RDKit AtomPairGenerator.
    """
    raise NotImplementedError("Phase 1: atom_pair_fingerprint()")


def maplight_feature_union(structures: Sequence[StandardizedStructure]) -> NDArray[Any]:
    """Compute the MapLight-style feature union.

    Composes ECFP counts, 2D descriptors, Avalon, and atom-pair fingerprints
    into a single feature matrix.

    Phase 1: concatenate all feature blocks.
    """
    raise NotImplementedError("Phase 1: maplight_feature_union()")
