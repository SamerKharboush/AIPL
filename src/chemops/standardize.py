"""Validation and standardization of SMILES strings.

Phase 1 implementation per PLAN.md.
"""

from __future__ import annotations

from collections.abc import Iterable

from chemops.types import ValidationResult


def validate(smiles: str) -> ValidationResult:
    """Validate a SMILES string without standardizing.

    Checks that the string parses, sanitizes, and has an organic component.

    Phase 1: validate and return a StandardizedStructure or RejectionReason.
    """
    raise NotImplementedError("Phase 1: validate()")


def standardize(smiles: str) -> ValidationResult:
    """Validate and standardize a SMILES string.

    Steps: sanitize, strip salts/solvates, neutralize charge, canonicalize tautomers.
    Returns a StandardizedStructure on success or a RejectionReason on failure.
    Never silently drops a molecule.

    Phase 1: full standardization pipeline.
    """
    raise NotImplementedError("Phase 1: standardize()")


def standardize_many(smiles: Iterable[str]) -> list[ValidationResult]:
    """Standardize many SMILES strings, preserving order.

    Phase 1: batch version of standardize().
    """
    raise NotImplementedError("Phase 1: standardize_many()")
