"""Unit tests for chemops.scaffolds."""

from chemops.scaffolds import bemis_murcko_scaffold
from chemops.standardize import standardize
from chemops.types import _Accepted


def _struct(smiles: str) -> object:
    r = standardize(smiles)
    assert isinstance(r, _Accepted), r
    return r.structure


class TestScaffolds:
    def test_benzodiazepine_scaffold(self) -> None:
        # Diazepam-like core: a benzene fused to a diazepine.
        s = _struct("c1ccc2c(c1)CN=CCO2")
        scaffold = bemis_murcko_scaffold(s)  # type: ignore[arg-type]
        assert scaffold != ""
        # Scaffold must be a substructure of the parent.
        from rdkit import Chem

        parent = Chem.MolFromSmiles(s.smiles)  # type: ignore[attr-defined]
        scaf = Chem.MolFromSmiles(scaffold)
        assert parent is not None and scaf is not None
        assert parent.HasSubstructMatch(scaf)

    def test_acyclic_returns_empty_string(self) -> None:
        s = _struct("CCO")
        assert bemis_murcko_scaffold(s) == ""  # type: ignore[arg-type]

    def test_benzene_scaffold(self) -> None:
        s = _struct("c1ccccc1")
        assert bemis_murcko_scaffold(s) == "c1ccccc1"  # type: ignore[arg-type]
