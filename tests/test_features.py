"""Unit tests for chemops.features: shapes, determinism, column order, finiteness."""

import multiprocessing
from typing import ClassVar

import numpy as np
import pytest

from chemops.features import (
    UNION_COLUMN_ORDER,
    _resolve_workers,
    atom_pair_fingerprint,
    avalon_fingerprint,
    ecfp_counts,
    maplight_feature_union,
    rdkit_descriptors_2d,
)
from chemops.standardize import standardize
from chemops.types import _Accepted

SMILES = ["CCO", "c1ccccc1", "CC(=O)O", "C[C@H](O)C(=O)O"]


def _structures() -> list[object]:
    out = []
    for s in SMILES:
        r = standardize(s)
        assert isinstance(r, _Accepted)
        out.append(r.structure)
    return out


class TestFeatures:
    def test_ecfp_shape(self) -> None:
        fp = ecfp_counts(_structures(), radius=2, n_bits=2048)
        assert fp.shape == (4, 2048)

    def test_descriptors_shape_and_names(self) -> None:
        mat, names = rdkit_descriptors_2d(_structures())
        assert mat.shape[0] == 4
        assert mat.shape[1] == len(names)
        assert len(names) == mat.shape[1]

    def test_avalon_shape(self) -> None:
        fp = avalon_fingerprint(_structures(), n_bits=512)
        assert fp.shape == (4, 512)

    def test_atom_pair_shape(self) -> None:
        fp = atom_pair_fingerprint(_structures(), n_bits=2048)
        assert fp.shape == (4, 2048)

    def test_union_column_order_stable(self) -> None:
        u1 = maplight_feature_union(_structures())
        u2 = maplight_feature_union(_structures())
        assert u1.shape == u2.shape
        assert np.array_equal(u1, u2)
        # Fixed order: ecfp (2048) + descriptors (217) + avalon (512) + atom_pair (2048)
        assert UNION_COLUMN_ORDER == (
            "ecfp_counts",
            "rdkit_descriptors_2d",
            "avalon",
            "atom_pair",
        )

    def test_same_input_identical_output(self) -> None:
        a = ecfp_counts(_structures())
        b = ecfp_counts(_structures())
        assert np.array_equal(a, b)

    def test_no_nan_or_inf(self) -> None:
        # The full descriptor set includes BCUT2D_* which are NaN for single-atom /
        # metal fragments; the implementation must replace any non-finite value with
        # 0.0.  Verify the matrix is always finite for real structures.
        mat, names = rdkit_descriptors_2d(_structures())
        assert np.isfinite(mat).all()
        assert any(n.startswith("BCUT2D") for n in names)

    def test_nonfinite_replaced_with_zero(self) -> None:
        # A single metal atom yields NaN BCUT2D descriptors; the function must
        # replace non-finite values with 0.0 rather than propagate NaN.
        from chemops.types import StandardizedStructure

        struct = StandardizedStructure(
            smiles="[Na+]", inchikey="X", inchikey_skeleton="XXXXXXXXXXXXXX"
        )
        mat, _ = rdkit_descriptors_2d([struct])
        assert np.isfinite(mat).all()

    def test_union_no_nan(self) -> None:
        u = maplight_feature_union(_structures())
        assert np.isfinite(u).all()


class TestParallelFeaturizationIsIndistinguishable:
    """Workers are a speed decision, so they may not be a numerical one.

    ``maplight_feature_union`` shards large inputs across processes. Every benchmark
    number in this repository is tied to a dataset digest and a seed, so a feature
    matrix that depended on how many cores happened to be free would quietly break
    reproducibility -- non-negotiable 5 -- while every shape and finiteness test above
    still passed. These tests are what make the worker count unobservable.
    """

    # More rows than one chunk (128), so the parallel path really does reassemble
    # several blocks rather than taking a single-task shortcut.
    _SMILES: ClassVar[list[str]] = [
        "CCO",
        "c1ccccc1",
        "CC(=O)O",
        "C[C@H](O)C(=O)O",
        "CC(Cc1ccccc1)NC",
        "OC(=O)c1ccccc1O",
        "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
        "ClCCl",
        "c1ccc2[nH]ccc2c1",
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    ]

    def _many(self) -> list[object]:
        """300 structures, so the parallel path spans three chunks of 128."""
        out = []
        for _ in range(30):
            for s in self._SMILES:
                r = standardize(s)
                assert isinstance(r, _Accepted)
                out.append(r.structure)
        return out

    def test_two_workers_match_one_bit_for_bit(self) -> None:
        structures = self._many()
        serial = maplight_feature_union(structures, n_jobs=1)
        parallel = maplight_feature_union(structures, n_jobs=2)
        assert parallel.shape == serial.shape
        assert parallel.dtype == serial.dtype
        # Not allclose: bit-for-bit. A tolerance here would hide exactly the drift
        # this test exists to catch.
        assert np.array_equal(parallel, serial)

    def test_rows_are_not_reordered_by_sharding(self) -> None:
        """A row has to stay with its own molecule, not merely be present somewhere.

        Chunk reassembly at the wrong offset would permute labels against features
        and still produce an array that matched on shape, dtype and column sums.
        """
        structures = self._many()
        parallel = maplight_feature_union(structures, n_jobs=3)
        for i in (0, 1, 127, 128, 129, 255, 256, len(structures) - 1):
            one = maplight_feature_union([structures[i]], n_jobs=1)
            assert np.array_equal(parallel[i], one[0]), f"row {i} is not its own molecule"

    def test_an_explicit_worker_count_is_honoured_and_validated(self) -> None:
        assert _resolve_workers(10_000, 1) == 1
        assert _resolve_workers(10_000, 2) == 2
        # Below the auto threshold (512), an explicit request still wins -- 300 rows
        # is three chunks, so there is work for both workers.
        assert _resolve_workers(300, 2) == 2
        # Auto goes serial on a small input instead of paying for process start-up.
        assert _resolve_workers(10, None) == 1
        # Never more workers than there are chunks to hand out, however many are asked
        # for: one chunk is one task, and idle workers still pay to import RDKit.
        assert _resolve_workers(200, 8) == 2
        assert _resolve_workers(10, 2) == 1
        with pytest.raises(ValueError, match="n_jobs must be"):
            _resolve_workers(10_000, 0)

    def test_a_daemonic_process_falls_back_instead_of_raising(self) -> None:
        """A daemon may not have children, so the pool would raise if it were built.

        ``admet_api`` runs screening jobs through ``asyncio.to_thread``, which is a
        thread and therefore fine -- but a caller that does use a daemonic worker must
        get a slower answer, never a crash.
        """
        process = multiprocessing.current_process()
        was_daemon = process.daemon
        try:
            process.daemon = True
            assert _resolve_workers(10_000, 8) == 1
        finally:
            process.daemon = was_daemon
