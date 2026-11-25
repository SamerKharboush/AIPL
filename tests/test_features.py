"""Unit tests for chemops.features: shapes, determinism, column order, finiteness."""

import numpy as np

from chemops.features import (
    UNION_COLUMN_ORDER,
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
