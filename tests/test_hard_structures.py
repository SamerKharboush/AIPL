"""Phase-1 exit test: hard structure cases.

Every case must produce its expected outcome now that ``standardize`` and
``structure_key`` are implemented.  No case is allowed to xfail: the danazol pair
from ADR-0001 collides on the skeleton block and separates on the full key, which
is the rule the whole phase exists to enforce.
"""

import pytest

from chemops.identity import structure_key
from chemops.standardize import standardize
from chemops.types import _Accepted, _Rejected
from tests.fixtures.hard_structures import HARD_CASES, HardCase


def _accepted(case: HardCase) -> object:
    result = standardize(case.smiles)
    assert isinstance(result, _Accepted), f"{case.name}: {result}"
    return result.structure


class TestHardStructures:
    """Each hard case must produce the expected outcome."""

    @pytest.mark.parametrize("case", HARD_CASES, ids=lambda c: c.name)
    def test_case(self, case: HardCase) -> None:
        result = standardize(case.smiles)

        if case.expected_outcome == "accepted":
            assert isinstance(result, _Accepted), f"{case.name}: {result}"

        elif case.expected_outcome == "rejected":
            assert isinstance(result, _Rejected), f"{case.name}: {result}"
            assert case.expected_reason is not None
            assert result.reason == case.expected_reason, (
                f"{case.name}: expected {case.expected_reason}, got {result.reason}"
            )

        elif case.expected_outcome == "tautomer_collision":
            a = _accepted(case)
            assert case.partner_smiles is not None
            other = standardize(case.partner_smiles)
            assert isinstance(other, _Accepted)
            ka = structure_key(a)  # type: ignore[arg-type]
            kb = structure_key(other.structure)
            assert ka.leakage_equal(kb), f"{case.name}: tautomer keys must collide\n{ka}\n{kb}"

        elif case.expected_outcome == "stereo_separation":
            a = _accepted(case)
            assert case.partner_smiles is not None
            other = standardize(case.partner_smiles)
            assert isinstance(other, _Accepted)
            ka = structure_key(a)  # type: ignore[arg-type]
            kb = structure_key(other.structure)
            assert ka.full != kb.full, f"{case.name}: full keys must differ"
            assert ka.skeleton == kb.skeleton, f"{case.name}: skeleton keys must match"
            assert ka.leakage_equal(kb), f"{case.name}: stereoisomer pair must be leakage-equal"
