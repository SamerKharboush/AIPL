"""Unit tests for chemops.standardize."""

from chemops.standardize import standardize, standardize_many, validate
from chemops.types import RejectionReason, _Accepted, _Rejected


def _accept(smiles: str) -> object:
    r = standardize(smiles)
    assert isinstance(r, _Accepted), r
    return r.structure


def _reject(smiles: str) -> _Rejected:
    r = standardize(smiles)
    assert isinstance(r, _Rejected), r
    return r


class TestStandardize:
    def test_salt_stripped(self) -> None:
        s = _accept("CC(=O)[O-].[Na+]")
        assert s.smiles == "CC(=O)O"  # type: ignore[attr-defined]
        assert "." not in s.smiles  # type: ignore[attr-defined]

    def test_solvate_stripped(self) -> None:
        s = _accept("CCO.O")
        assert s.smiles == "CCO"  # type: ignore[attr-defined]

    def test_zwitterion_neutralized(self) -> None:
        s = _accept("C1=CC=C(C=C1)C(C(=O)[O-])[NH3+]")
        smiles = s.smiles  # type: ignore[attr-defined]
        assert "[NH3+]" not in smiles
        assert "[O-]" not in smiles

    def test_mixture_rejected(self) -> None:
        r = _reject("CCO.CC(=O)O")
        assert r.reason == RejectionReason.MIXTURE

    def test_invalid_rejected(self) -> None:
        r = _reject("C1CC")
        assert r.reason == RejectionReason.INVALID_SMILES

    def test_oversized_rejected(self) -> None:
        # 151 heavy atoms: a long alkane chain.
        big = "C" * 151
        r = _reject(big)
        assert r.reason == RejectionReason.TOO_LARGE

    def test_unsupported_element_rejected(self) -> None:
        # Mercury is outside the allowed organic set.
        r = _reject("[Hg]")
        assert r.reason == RejectionReason.UNSUPPORTED_ELEMENT

    def test_no_organic_component(self) -> None:
        r = _reject("[Na+].[Cl-]")
        assert r.reason == RejectionReason.NO_ORGANIC_COMPONENT

    def test_idempotent(self) -> None:
        for smi in ["CCO", "CC(=O)[O-].[Na+]", "C1=CC=NC(=C1)O", "C[C@H](O)C(=O)O"]:
            once = _accept(smi)
            twice = _accept(once.smiles)  # type: ignore[attr-defined]
            assert once.inchikey == twice.inchikey  # type: ignore[attr-defined]
            assert once.inchikey_skeleton == twice.inchikey_skeleton  # type: ignore[attr-defined]

    def test_validate_accepts_organic(self) -> None:
        assert isinstance(validate("CCO"), _Accepted)

    def test_validate_rejects_invalid(self) -> None:
        assert isinstance(validate("C1CC"), _Rejected)

    def test_standardize_many_preserves_order(self) -> None:
        results = standardize_many(["CCO", "C1CC", "CC(=O)[O-].[Na+]"])
        assert len(results) == 3
        assert isinstance(results[0], _Accepted)
        assert isinstance(results[1], _Rejected)
        assert isinstance(results[2], _Accepted)

    def test_never_returns_none(self) -> None:
        for smi in ["", "C1CC", "[Hg]", "C" * 200, "CCO.CC(=O)O"]:
            assert standardize(smi) is not None
