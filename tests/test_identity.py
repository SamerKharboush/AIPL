"""Unit tests for chemops.identity: tautomer and stereoisomer key relationships."""

from chemops.identity import canonical_tautomer, structure_key
from chemops.standardize import standardize
from chemops.types import _Accepted


def _key(smiles: str) -> object:
    r = standardize(smiles)
    assert isinstance(r, _Accepted), r
    return structure_key(r.structure)


class TestIdentity:
    def test_tautomer_pair_collides_on_skeleton(self) -> None:
        a = _key("C1=CC=NC(=C1)O")  # 2-hydroxypyridine
        b = _key("O=c1cccc[nH]1")  # 2-pyridone
        assert a.skeleton == b.skeleton  # type: ignore[attr-defined]
        assert a.leakage_equal(b)  # type: ignore[attr-defined]

    def test_stereoisomer_pair_separates_full_collides_skeleton(self) -> None:
        a = _key("C[C@H](O)C(=O)O")  # (R)-lactic acid
        b = _key("C[C@@H](O)C(=O)O")  # (S)-lactic acid
        assert a.full != b.full  # type: ignore[attr-defined]
        assert a.skeleton == b.skeleton  # type: ignore[attr-defined]
        assert a.leakage_equal(b)  # type: ignore[attr-defined]

    def test_distinct_molecules_not_leakage_equal(self) -> None:
        a = _key("CCO")
        b = _key("c1ccccc1")
        assert not a.leakage_equal(b)  # type: ignore[attr-defined]

    def test_structure_key_uses_stored_keys(self) -> None:
        r = standardize("CCO")
        assert isinstance(r, _Accepted)
        k = structure_key(r.structure)
        assert k.full == r.structure.inchikey
        assert k.skeleton == r.structure.inchikey_skeleton
        assert len(k.skeleton) == 14

    def test_canonical_tautomer_collapses_pair(self) -> None:
        from rdkit import Chem

        a = Chem.MolFromSmiles("C1=CC=NC(=C1)O")
        b = Chem.MolFromSmiles("O=c1cccc[nH]1")
        ca = canonical_tautomer(a)
        cb = canonical_tautomer(b)
        assert Chem.MolToSmiles(ca) == Chem.MolToSmiles(cb)

    def test_canonical_tautomer_preserves_sp3_stereochemistry(self) -> None:
        from rdkit import Chem

        molecule = Chem.MolFromSmiles("C[C@H](O)c1ncc[nH]1")
        assert molecule is not None
        canonical = canonical_tautomer(molecule)
        assert Chem.FindMolChiralCenters(canonical, includeUnassigned=True) == [(1, "S")]
