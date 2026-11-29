"""Unit tests for chemops.standardize."""

from rdkit import Chem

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


class TestUnkekulizableAfterUncharging:
    """A molecule that parses but cannot survive standardization is rejected, not raised.

    The SMILES below is a real row of the Martins blood-brain-barrier corpus. It parses
    and sanitizes cleanly as written, but once the uncharger neutralizes its
    charge-separated oxadiazolium ring RDKit can no longer kekulize the result and the
    tautomer enumerator raises ``KekulizeException``. ``standardize`` documents that it
    never raises on bad input, so the failure has to come back as a rejection.
    """

    SMILES = "CC(Cc1ccccc1)n1cc([N-]C(=O)Nc2ccccc2)[o+]n1"

    def test_rejected_rather_than_raising(self) -> None:
        rejection = _reject(self.SMILES)
        assert rejection.reason is RejectionReason.SANITIZATION_FAILED
        assert "KekulizeException" in rejection.message

    def test_validate_also_survives_it(self) -> None:
        # validate() does not uncharge, so this input is accepted there; the point is
        # that neither entry point escapes by raising.
        assert validate(self.SMILES) is not None

    def test_an_accepted_structure_always_carries_a_full_inchikey(self) -> None:
        # The guard that rejects an empty InChIKey matters because every molecule that
        # produced one would otherwise share a single dedup bucket.
        structure = _accept("c1ccccc1O")
        assert len(structure.inchikey) == 27  # type: ignore[attr-defined]
        assert len(structure.inchikey_skeleton) == 14  # type: ignore[attr-defined]


class TestNonRoundTrippableOutput:
    """A standardized SMILES that RDKit cannot read back is not a usable structure.

    ``StandardizedStructure.smiles`` is re-parsed by everything downstream --
    featurization parses it on every run -- so emitting a string RDKit rejects turns a
    bad input row into a crash much later. This input is a real B3DB row (a malformed
    ibandronate): it parses, and uncharging rewrites its ``[P+](=O)O`` to
    ``[PH+](=O)=O``, which ``MolFromSmiles`` then refuses.
    """

    SMILES = "CCCCCN(C)CCC(O)([P+](=O)O)P(=O)(O)O"

    def test_it_is_rejected_rather_than_accepted_unparseable(self) -> None:
        result = standardize(self.SMILES)
        assert isinstance(result, _Rejected)
        assert result.reason is RejectionReason.SANITIZATION_FAILED
        assert "round-trip" in result.message

    def test_every_accepted_structure_round_trips(self) -> None:
        """The general property, not just the one molecule that exposed it."""
        for smiles in (
            "CCO",
            "c1ccccc1",
            "CC(=O)Oc1ccccc1C(=O)O",
            "C[C@H](N)C(=O)O",
            "CCCCCN(C)CCC(O)(P(=O)(O)O)P(=O)(O)O",
            self.SMILES,
        ):
            result = standardize(smiles)
            if isinstance(result, _Accepted):
                assert Chem.MolFromSmiles(result.structure.smiles) is not None, smiles
