"""Molecular feature generation: fingerprints and descriptors.

Phase 1 implementation per PLAN.md.

Determinism is the contract: the same input structures must yield byte-identical
output, and the column order of :func:`maplight_feature_union` is fixed and
documented so a model trained on it receives the same columns next run.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem import Descriptors, rdFingerprintGenerator

from chemops.types import StandardizedStructure

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

# Descriptor column order is fixed by RDKit's ``Descriptors._descList`` order,
# captured once at import so it is stable for the life of the process.
_DESCRIPTOR_NAMES: tuple[str, ...] = tuple(name for name, _ in Descriptors._descList)

# Fixed column order of the MapLight-style union.  The order is part of the
# contract: a model trained on it must get the same columns back next run.
UNION_COLUMN_ORDER: tuple[str, ...] = (
    "ecfp_counts",
    "rdkit_descriptors_2d",
    "avalon",
    "atom_pair",
)


def _mol(structures: Sequence[StandardizedStructure]) -> list[Chem.Mol]:
    return [Chem.MolFromSmiles(s.smiles) for s in structures]


def ecfp_counts(
    structures: Sequence[StandardizedStructure],
    *,
    radius: int = 2,
    n_bits: int = 2048,
) -> NDArray[Any]:
    """Compute ECFP count fingerprints.

    Returns an ``(n_structures, n_bits)`` integer array of Morgan counts via
    ``rdFingerprintGenerator.GetMorganGenerator`` (not the deprecated
    ``GetMorganFingerprint*`` helpers).
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out: NDArray[np.int64] = np.zeros((len(structures), n_bits), dtype=np.int64)
    for i, mol in enumerate(_mol(structures)):
        if mol is None:
            continue
        fp = gen.GetCountFingerprint(mol)
        DataStructs.ConvertToNumpyArray(fp, out[i])
    return out


def rdkit_descriptors_2d(
    structures: Sequence[StandardizedStructure],
) -> tuple[NDArray[Any], tuple[str, ...]]:
    """Compute the full RDKit 2D descriptor set.

    Returns ``(matrix, names)`` where ``matrix`` is ``(n_structures, n_descriptors)``
    and ``names`` maps each column back to its descriptor name.  Non-finite values
    (NaN / inf, produced by e.g. single-atom BCUT descriptors) are replaced with
    0.0 so the matrix is always finite.
    """
    out: NDArray[np.float64] = np.zeros((len(structures), len(_DESCRIPTOR_NAMES)), dtype=np.float64)
    for i, mol in enumerate(_mol(structures)):
        if mol is None:
            continue
        for j, (_, fn) in enumerate(Descriptors._descList):
            try:
                v = float(fn(mol))
            except Exception:
                v = 0.0
            if not math.isfinite(v):
                v = 0.0
            out[i, j] = v
    return out, _DESCRIPTOR_NAMES


def avalon_fingerprint(
    structures: Sequence[StandardizedStructure],
    n_bits: int = 512,
) -> NDArray[Any]:
    """Compute Avalon fingerprints.

    Returns an ``(n_structures, n_bits)`` integer array.
    """
    out: NDArray[np.int64] = np.zeros((len(structures), n_bits), dtype=np.int64)
    for i, mol in enumerate(_mol(structures)):
        if mol is None:
            continue
        fp = pyAvalonTools.GetAvalonFP(mol, nBits=n_bits)
        DataStructs.ConvertToNumpyArray(fp, out[i])
    return out


def atom_pair_fingerprint(
    structures: Sequence[StandardizedStructure],
    n_bits: int = 2048,
) -> NDArray[Any]:
    """Compute atom-pair count fingerprints.

    Returns an ``(n_structures, n_bits)`` integer array.
    """
    gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=n_bits)
    out: NDArray[np.int64] = np.zeros((len(structures), n_bits), dtype=np.int64)
    for i, mol in enumerate(_mol(structures)):
        if mol is None:
            continue
        fp = gen.GetCountFingerprint(mol)
        DataStructs.ConvertToNumpyArray(fp, out[i])
    return out


def maplight_feature_union(structures: Sequence[StandardizedStructure]) -> NDArray[Any]:
    """Compute the MapLight-style feature union.

    Horizontally concatenates, in the fixed order documented by
    ``UNION_COLUMN_ORDER``: ECFP counts (2048), RDKit 2D descriptors (217),
    Avalon (512), atom-pair (2048) — 4825 columns total.  The order is part of
    the contract.
    """
    ecfp = ecfp_counts(structures)
    desc, _ = rdkit_descriptors_2d(structures)
    avalon = avalon_fingerprint(structures)
    ap = atom_pair_fingerprint(structures)
    return np.hstack([ecfp, desc, avalon, ap])
