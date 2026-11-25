"""Phase-1 exit test: hard structure cases.

These tests are xfail(strict=False) against Phase-0 stubs.
They activate automatically when standardize() is implemented in Phase 1.
"""

import sys
from pathlib import Path

import pytest

# Add tests/ to path so fixtures can be imported
sys.path.insert(0, str(Path(__file__).parent))

from fixtures.hard_structures import HARD_CASES


@pytest.mark.xfail(strict=False, reason="Phase 1: standardize() not yet implemented")
class TestHardStructures:
    """Each hard case must produce the expected outcome once Phase 1 is done."""

    @pytest.mark.parametrize("case", HARD_CASES, ids=lambda c: c.name)
    def test_case(self, case: object) -> None:
        from chemops.standardize import standardize
        from chemops.types import _Accepted, _Rejected

        result = standardize(case.smiles)  # type: ignore[attr-defined]

        if case.expected_outcome == "accepted":  # type: ignore[attr-defined]
            assert isinstance(result, _Accepted)
        elif case.expected_outcome in ("rejected", "mixture"):  # type: ignore[attr-defined]
            assert isinstance(result, _Rejected)
        # tautomer_collision and stereo_separation need structure_key() — Phase 1
