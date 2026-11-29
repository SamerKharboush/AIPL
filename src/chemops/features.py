"""Molecular feature generation: fingerprints and descriptors.

Phase 1 implementation.

Determinism is the contract: the same input structures must yield byte-identical
output, and the column order of :func:`maplight_feature_union` is fixed and
documented so a model trained on it receives the same columns next run.

Parallelism and that contract
-----------------------------
:func:`maplight_feature_union` splits large inputs across worker processes. This is
safe for the determinism contract for one specific reason: a row depends only on its
own molecule. No block reads another row, so a chunk computed in a worker and written
back at its own offset holds the same float64 the serial path produces -- an equality
checked against a serial reference in ``tests/test_features.py``, not assumed.

Processes rather than threads because much of the descriptor block is Python-level and
holds the GIL. The cost is one RDKit import per worker, which is why the default worker
count is capped well below the core count: on a machine short of memory, more workers is
not faster, and this project has had runs killed for exactly that.
"""

from __future__ import annotations

import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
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

_ECFP_BITS = 2048
_AVALON_BITS = 512
_ATOM_PAIR_BITS = 2048

UNION_WIDTH: int = _ECFP_BITS + len(_DESCRIPTOR_NAMES) + _AVALON_BITS + _ATOM_PAIR_BITS
"""Total column count of the union: 2048 + 217 + 512 + 2048 = 4825."""

_PARALLEL_MIN_ROWS = 512
"""Below this many structures, starting processes costs more than it saves."""

_CHUNK_ROWS = 128
"""Rows per task.  Caps how much feature matrix is in flight at once."""

_MAX_DEFAULT_WORKERS = 8
"""Default ceiling, independent of core count.  Each worker imports RDKit."""


def _mol(structures: Sequence[StandardizedStructure]) -> list[Chem.Mol]:
    return [Chem.MolFromSmiles(s.smiles) for s in structures]


def _ecfp_from_mols(
    mols: Sequence[Chem.Mol],
    *,
    radius: int = 2,
    n_bits: int = _ECFP_BITS,
) -> NDArray[np.int64]:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out: NDArray[np.int64] = np.zeros((len(mols), n_bits), dtype=np.int64)
    for i, mol in enumerate(mols):
        if mol is None:
            continue
        fp = gen.GetCountFingerprint(mol)
        DataStructs.ConvertToNumpyArray(fp, out[i])
    return out


def _descriptors_from_mols(mols: Sequence[Chem.Mol]) -> NDArray[np.float64]:
    out: NDArray[np.float64] = np.zeros((len(mols), len(_DESCRIPTOR_NAMES)), dtype=np.float64)
    for i, mol in enumerate(mols):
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
    return out


def _avalon_from_mols(mols: Sequence[Chem.Mol], n_bits: int = _AVALON_BITS) -> NDArray[np.int64]:
    out: NDArray[np.int64] = np.zeros((len(mols), n_bits), dtype=np.int64)
    for i, mol in enumerate(mols):
        if mol is None:
            continue
        fp = pyAvalonTools.GetAvalonFP(mol, nBits=n_bits)
        DataStructs.ConvertToNumpyArray(fp, out[i])
    return out


def _atom_pair_from_mols(
    mols: Sequence[Chem.Mol], n_bits: int = _ATOM_PAIR_BITS
) -> NDArray[np.int64]:
    gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=n_bits)
    out: NDArray[np.int64] = np.zeros((len(mols), n_bits), dtype=np.int64)
    for i, mol in enumerate(mols):
        if mol is None:
            continue
        fp = gen.GetCountFingerprint(mol)
        DataStructs.ConvertToNumpyArray(fp, out[i])
    return out


def ecfp_counts(
    structures: Sequence[StandardizedStructure],
    *,
    radius: int = 2,
    n_bits: int = _ECFP_BITS,
) -> NDArray[Any]:
    """Compute ECFP count fingerprints.

    Returns an ``(n_structures, n_bits)`` integer array of Morgan counts via
    ``rdFingerprintGenerator.GetMorganGenerator`` (not the deprecated
    ``GetMorganFingerprint*`` helpers).
    """
    return _ecfp_from_mols(_mol(structures), radius=radius, n_bits=n_bits)


def rdkit_descriptors_2d(
    structures: Sequence[StandardizedStructure],
) -> tuple[NDArray[Any], tuple[str, ...]]:
    """Compute the full RDKit 2D descriptor set.

    Returns ``(matrix, names)`` where ``matrix`` is ``(n_structures, n_descriptors)``
    and ``names`` maps each column back to its descriptor name.  Non-finite values
    (NaN / inf, produced by e.g. single-atom BCUT descriptors) are replaced with
    0.0 so the matrix is always finite.
    """
    return _descriptors_from_mols(_mol(structures)), _DESCRIPTOR_NAMES


def avalon_fingerprint(
    structures: Sequence[StandardizedStructure],
    n_bits: int = _AVALON_BITS,
) -> NDArray[Any]:
    """Compute Avalon fingerprints.

    Returns an ``(n_structures, n_bits)`` integer array.
    """
    return _avalon_from_mols(_mol(structures), n_bits)


def atom_pair_fingerprint(
    structures: Sequence[StandardizedStructure],
    n_bits: int = _ATOM_PAIR_BITS,
) -> NDArray[Any]:
    """Compute atom-pair count fingerprints.

    Returns an ``(n_structures, n_bits)`` integer array.
    """
    return _atom_pair_from_mols(_mol(structures), n_bits)


def _union_from_smiles(smiles: tuple[str, ...]) -> NDArray[np.float64]:
    """Build the union for one chunk of standardized SMILES.

    This is the worker body, so it lives at module level and takes only picklable
    arguments: under ``spawn`` the child re-imports this module rather than
    inheriting the parent's heap.

    The four blocks are computed in ``UNION_COLUMN_ORDER`` from a single parse of
    each SMILES, where the previous code parsed every molecule once per block.  That
    is structural tidiness, not a speedup: measured against the old code on
    ``bbb_penetration``, parsing once is worth nothing outside the noise (42.9-56.8s
    against 47.1-49.5s for four parses).  The descriptor block dominates the cost,
    which is why the worker count is what actually matters here.

    The blocks stay in their documented order because a descriptor call may cache
    computed properties on the molecule it is handed, and reordering them would make
    that caching observable.
    """
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    ecfp = _ecfp_from_mols(mols)
    desc = _descriptors_from_mols(mols)
    avalon = _avalon_from_mols(mols)
    atom_pair = _atom_pair_from_mols(mols)
    stacked: NDArray[np.float64] = np.hstack([ecfp, desc, avalon, atom_pair])
    return stacked


def _resolve_workers(n_rows: int, n_jobs: int | None) -> int:
    """How many worker processes to use; 1 means compute in this process.

    ``_PARALLEL_MIN_ROWS`` guards only the ``n_jobs=None`` case. An explicit count is
    honoured at any size: it is how a caller overrides the heuristic, and how the
    equality test forces workers on an input small enough to check by hand.

    Serial is still forced for ``n_jobs=1`` and inside a daemonic process, which is
    not permitted children at all -- building a pool there raises instead of
    degrading, so that check has to come before the pool is built.
    """
    if n_jobs is not None and n_jobs < 1:
        raise ValueError(f"n_jobs must be >= 1 or None, got {n_jobs}")
    if n_jobs == 1 or (n_jobs is None and n_rows < _PARALLEL_MIN_ROWS):
        return 1
    if multiprocessing.current_process().daemon:
        return 1
    available = os.cpu_count() or 1
    requested = n_jobs if n_jobs is not None else min(available, _MAX_DEFAULT_WORKERS)
    ceiling = available if n_jobs is None else requested
    return max(1, min(requested, ceiling, math.ceil(n_rows / _CHUNK_ROWS)))


def maplight_feature_union(
    structures: Sequence[StandardizedStructure],
    *,
    n_jobs: int | None = None,
) -> NDArray[Any]:
    """Compute the MapLight-style feature union.

    Horizontally concatenates, in the fixed order documented by
    ``UNION_COLUMN_ORDER``: ECFP counts (2048), RDKit 2D descriptors (217),
    Avalon (512), atom-pair (2048) -- 4825 columns total.  The order is part of
    the contract.

    ``n_jobs`` is the worker-process count: ``None`` decides from the input size and
    the core count, and ``1`` forces this process.  The result does not depend on it;
    see this module's docstring.  It is keyword-only so this function still satisfies
    ``admet_campaign.runner``'s one-positional-argument ``feature_builder`` type.
    """
    workers = _resolve_workers(len(structures), n_jobs)
    all_smiles = tuple(s.smiles for s in structures)
    if workers == 1:
        return _union_from_smiles(all_smiles)

    starts = range(0, len(all_smiles), _CHUNK_ROWS)
    chunks = [all_smiles[start : start + _CHUNK_ROWS] for start in starts]
    out: NDArray[np.float64] = np.zeros((len(all_smiles), UNION_WIDTH), dtype=np.float64)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # ``map`` yields in submission order, so each block lands at its own offset.
        for start, block in zip(starts, pool.map(_union_from_smiles, chunks), strict=True):
            out[start : start + len(block)] = block
    return out
