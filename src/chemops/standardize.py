"""Validation and standardization of SMILES strings.

Phase 1 implementation.  Identity rules are governed by ADR-0001.

The standardization pipeline is, in order: parse, sanitize, element check,
fragment resolution (salt/solvate stripping with mixture detection), charge
neutralization, tautomer canonicalization, size check, and Structure Key
construction.  Every path returns a ``ValidationResult`` — never ``None`` and
never a raised exception on bad input.
"""

from __future__ import annotations

from collections.abc import Iterable

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from chemops.types import (
    RejectionReason,
    StandardizedStructure,
    ValidationResult,
    _Accepted,
    _Rejected,
)

# RDKit's InChI and standardization loggers are noisy on the malformed inputs we
# deliberately reject; silence them so a batch of bad SMILES does not flood stderr.
RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

MAX_HEAVY_ATOMS = 150
"""Reject molecules heavier than this many heavy atoms (TOO_LARGE)."""

_INCHIKEY_LENGTH = 27
"""A full InChIKey is 27 characters: 14 skeleton + '-' + 10 + '-' + 1."""

# Elements allowed in an organic component.  H is implicit; B, Si, Se and the
# halides cover common organic and medicinal-chemistry atoms; the counter-ions
# (Na, K, Ca, Mg, Zn, Cl, Br, ...) are tolerated here because they are stripped
# during fragment resolution before this set is enforced on the surviving parent.
ALLOWED_ELEMENTS: frozenset[int] = frozenset(
    {
        1,  # H
        5,  # B
        6,  # C
        7,  # N
        8,  # O
        9,  # F
        14,  # Si
        15,  # P
        16,  # S
        34,  # Se
        17,  # Cl
        35,  # Br
        53,  # I
    }
)

# Counter-ions / salts that are tolerated during parsing and removed by fragment
# resolution.  Kept separate from ALLOWED_ELEMENTS so the element check on the
# surviving organic parent stays strict.
COUNTER_ION_ELEMENTS: frozenset[int] = frozenset(
    {
        11,  # Na
        19,  # K
        20,  # Ca
        12,  # Mg
        30,  # Zn
        13,  # Al
        26,  # Fe
        29,  # Cu
        3,  # Li
        4,  # Be
        38,  # Sr
        56,  # Ba
    }
)

_UNCHARGER = rdMolStandardize.Uncharger()
_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()
# RDKit's default tautomer canonicalizer strips sp3 stereochemistry from any
# molecule with an sp3 carbon alpha to a tautomerizable group (e.g. lactic acid),
# which would erase the very stereoisomer distinction ADR-0001 is built to detect.
# Keep sp3 stereo; tautomer collapse still works.
_TAUTOMER_ENUMERATOR.SetRemoveSp3Stereo(False)


def _has_unsupported_element(mol: Chem.Mol) -> bool:
    """Return True if any atom is outside the allowed organic + counter-ion set."""
    allowed = ALLOWED_ELEMENTS | COUNTER_ION_ELEMENTS
    return any(atom.GetAtomicNum() not in allowed for atom in mol.GetAtoms())


def _organic_fragment_count(mol: Chem.Mol) -> int:
    """Count organic (non-salt, non-solvent) fragments in a molecule.

    A fragment counts as organic if it contains at least one carbon atom.  Salts
    and common solvates (Na+, Cl-, water, ...) carry no carbon and are excluded;
    every organic parent (including zwitterions and organic acids) carries carbon.
    This is the mixture test: one organic fragment -> accept, more than one ->
    MIXTURE, none -> NO_ORGANIC_COMPONENT.
    """
    count = 0
    for frag in Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False):
        if any(atom.GetAtomicNum() == 6 for atom in frag.GetAtoms()):
            count += 1
    return count


def _fragment_parent(mol: Chem.Mol) -> Chem.Mol:
    """Strip salts/solvates and neutralize, returning the single parent fragment."""
    parent = rdMolStandardize.FragmentParent(mol)
    return _UNCHARGER.uncharge(parent)


def _build_structure(mol: Chem.Mol) -> StandardizedStructure:
    """Build a StandardizedStructure from a standardized molecule."""
    smiles = Chem.MolToSmiles(mol)
    key = Chem.MolToInchiKey(mol)
    return StandardizedStructure(
        smiles=smiles,
        inchikey=key,
        inchikey_skeleton=key[:14],
    )


def _structure_or_rejection(mol: Chem.Mol, smiles: str) -> ValidationResult:
    """Build the Structure Key, turning an RDKit failure into a rejection.

    ``MolToInchiKey`` can fail on a molecule that parsed and sanitized cleanly, and a
    structure without a Structure Key cannot be deduplicated or leakage-checked, so it
    is rejected rather than carried forward with an empty key.
    """
    try:
        structure = _build_structure(mol)
    except (ValueError, RuntimeError) as exc:
        return _Rejected(
            RejectionReason.SANITIZATION_FAILED,
            f"RDKit could not build a Structure Key for {smiles!r}: {type(exc).__name__}: {exc}",
        )
    # MolToInchiKey signals failure by returning an empty string rather than raising.
    # An empty key must never be accepted: every molecule that produced one would share
    # it, so deduplication would collapse them into a single structure and the leakage
    # audit would call them the same compound.
    if len(structure.inchikey) != _INCHIKEY_LENGTH:
        return _Rejected(
            RejectionReason.SANITIZATION_FAILED,
            f"RDKit produced no usable InChIKey for {smiles!r} "
            f"(got {structure.inchikey!r}); refusing to key it.",
        )
    # Standardization can emit a canonical SMILES that RDKit itself cannot read back.
    # Uncharging a malformed input is one route: the B3DB row
    # ``CCCCCN(C)CCC(O)([P+](=O)O)P(=O)(O)O`` parses, and comes back out as
    # ``[PH+](=O)=O``, which MolFromSmiles then rejects.  Every consumer treats
    # ``structure.smiles`` as parseable -- featurization re-parses it on every run --
    # so a structure that cannot survive its own round trip is a rejection here rather
    # than a crash hours into a campaign.
    if Chem.MolFromSmiles(structure.smiles) is None:
        return _Rejected(
            RejectionReason.SANITIZATION_FAILED,
            f"standardizing {smiles!r} produced {structure.smiles!r}, which RDKit "
            "cannot parse back; refusing to emit a SMILES that does not round-trip.",
        )
    return _Accepted(structure)


def validate(smiles: str) -> ValidationResult:
    """Validate a SMILES string without standardizing.

    Parses and sanitizes only.  Accepts if the string is parseable, sanitizable,
    contains only allowed elements, and has exactly one organic component.
    Does not strip, neutralize or tautomer-canonicalize.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return _Rejected(RejectionReason.INVALID_SMILES, f"Could not parse SMILES: {smiles!r}")
    if _has_unsupported_element(mol):
        return _Rejected(
            RejectionReason.UNSUPPORTED_ELEMENT,
            f"SMILES contains an element outside the allowed organic set: {smiles!r}",
        )
    n_organic = _organic_fragment_count(mol)
    if n_organic == 0:
        return _Rejected(
            RejectionReason.NO_ORGANIC_COMPONENT,
            f"No organic component in SMILES: {smiles!r}",
        )
    if n_organic > 1:
        return _Rejected(
            RejectionReason.MIXTURE,
            f"Multiple organic components (mixture): {smiles!r}",
        )
    return _structure_or_rejection(mol, smiles)


def standardize(smiles: str) -> ValidationResult:
    """Validate and standardize a SMILES string.

    Pipeline: parse, sanitize, element check, fragment resolution (salt/solvate
    stripping + mixture detection), charge neutralization, tautomer
    canonicalization, size check, Structure Key construction.

    Returns a ``StandardizedStructure`` on success or a ``RejectionReason`` on
    failure.  Never raises on bad input and never returns ``None``.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return _Rejected(RejectionReason.INVALID_SMILES, f"Could not parse SMILES: {smiles!r}")

    if _has_unsupported_element(mol):
        return _Rejected(
            RejectionReason.UNSUPPORTED_ELEMENT,
            f"SMILES contains an element outside the allowed organic set: {smiles!r}",
        )

    n_organic = _organic_fragment_count(mol)
    if n_organic == 0:
        return _Rejected(
            RejectionReason.NO_ORGANIC_COMPONENT,
            f"No organic component in SMILES: {smiles!r}",
        )
    if n_organic > 1:
        return _Rejected(
            RejectionReason.MIXTURE,
            f"Multiple organic components (mixture): {smiles!r}",
        )

    # Parsing succeeding does not mean the standardization steps will.  Uncharging can
    # produce a form RDKit then cannot kekulize -- a charge-separated aromatic ring is
    # the usual cause -- and the tautomer enumerator raises rather than returning the
    # input unchanged.  That must come back as a rejection, because this function's
    # contract is that it never raises on bad input.
    try:
        parent = _fragment_parent(mol)
        parent = _TAUTOMER_ENUMERATOR.Canonicalize(parent)
    except (ValueError, RuntimeError) as exc:
        # RDKit's MolSanitizeException hierarchy derives from ValueError.
        return _Rejected(
            RejectionReason.SANITIZATION_FAILED,
            f"RDKit could not standardize {smiles!r}: {type(exc).__name__}: {exc}",
        )

    if parent.GetNumHeavyAtoms() > MAX_HEAVY_ATOMS:
        return _Rejected(
            RejectionReason.TOO_LARGE,
            f"{parent.GetNumHeavyAtoms()} heavy atoms exceeds limit of {MAX_HEAVY_ATOMS}",
        )

    return _structure_or_rejection(parent, smiles)


def standardize_many(smiles: Iterable[str]) -> list[ValidationResult]:
    """Standardize many SMILES strings, preserving order."""
    return [standardize(s) for s in smiles]
