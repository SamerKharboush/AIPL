"""Hard structure fixtures for Phase-1 exit test.

Data only — SMILES strings plus expected outcomes.  The danazol case from ADR-0001
is included as a named test case.

The danazol partner SMILES is the stereo form with stereochemistry removed and
nothing else changed (verified identical molecular formula, C20H26O2), so the pair
differs only in stereo descriptors.  Both forms share InChIKey skeleton block
PRGUKCNSUHQOPA and differ in the second block, which is exactly ADR-0001's rule.
"""

from dataclasses import dataclass

from chemops.types import RejectionReason


@dataclass(frozen=True)
class HardCase:
    """A test case for structure standardization."""

    name: str
    smiles: str
    expected_outcome: str
    """One of: 'accepted', 'rejected', 'tautomer_collision', 'stereo_separation'."""
    partner_smiles: str | None = None
    """Second member for collision/separation cases; None for single-molecule cases."""
    expected_reason: RejectionReason | None = None
    """Specific rejection reason for 'rejected' cases; None otherwise."""
    notes: str = ""


HARD_CASES: list[HardCase] = [
    HardCase(
        name="salt",
        smiles="CC(=O)[O-].[Na+]",
        expected_outcome="accepted",
        notes="Sodium acetate — salt should be stripped, parent organic component kept.",
    ),
    HardCase(
        name="solvate",
        smiles="CCO.O",
        expected_outcome="accepted",
        notes="Ethanol-water solvate — water should be stripped.",
    ),
    HardCase(
        name="zwitterion",
        smiles="C1=CC=C(C=C1)C(C(=O)[O-])[NH3+]",
        expected_outcome="accepted",
        notes="Phenylalanine zwitterion — should be accepted and neutralized.",
    ),
    HardCase(
        name="tautomer_pair",
        smiles="C1=CC=NC(=C1)O",  # 2-hydroxypyridine
        partner_smiles="O=c1cccc[nH]1",  # 2-pyridone
        expected_outcome="tautomer_collision",
        notes="2-hydroxypyridine / 2-pyridone tautomer pair — must collide on skeleton key.",
    ),
    HardCase(
        name="stereoisomer_pair",
        smiles="C[C@H](O)C(=O)O",  # (R)-lactic acid
        partner_smiles="C[C@@H](O)C(=O)O",  # (S)-lactic acid
        expected_outcome="stereo_separation",
        notes="Lactic acid stereoisomers — must separate on full key, collide on skeleton.",
    ),
    HardCase(
        name="invalid_smiles",
        smiles="C1CC",
        expected_outcome="rejected",
        expected_reason=RejectionReason.INVALID_SMILES,
        notes="Unclosed ring — must be rejected as INVALID_SMILES.",
    ),
    HardCase(
        name="mixture",
        smiles="CCO.CC(=O)O",
        expected_outcome="rejected",
        expected_reason=RejectionReason.MIXTURE,
        notes="Two organic components — must be rejected as MIXTURE.",
    ),
    HardCase(
        name="danazol_stereoisomer",
        smiles="C[C@]12CC[C@H]3[C@@H](CC=C4C=C[C@@H](O)CC34)[C@@H]1CC[C@]2(C#C)O",
        partner_smiles="C#CC1(O)CCC2C3CC=C4C=CC(O)CC4C3CCC21C",
        expected_outcome="stereo_separation",
        notes=(
            "Danazol stereoisomer (ADR-0001 worked example). The test set holds a specific "
            "stereoisomer; the pretraining set holds a stereochemistry-free form. "
            "These must separate on full key but collide on skeleton key. "
            "Bare canonical SMILES dedup missed this and leaked test molecules."
        ),
    ),
]
