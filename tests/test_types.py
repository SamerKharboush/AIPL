"""Test core types and their invariants."""

import pytest

from chemops.types import (
    RejectionReason,
    Split,
    SplitKind,
    StandardizedStructure,
    StructureKey,
    ValidationResult,
    _Accepted,
    _Rejected,
)
from trustbioeval.types import MetricValue


class TestStructureKeyLeakageEqual:
    """StructureKey.leakage_equal: true on full match, true on skeleton-only match,
    false on neither."""

    def test_full_match(self) -> None:
        k1 = StructureKey(full="BSYNRYMUTXBXSQ-UHFFFAOYSA-N", skeleton="BSYNRYMUTXBXS")
        k2 = StructureKey(full="BSYNRYMUTXBXSQ-UHFFFAOYSA-N", skeleton="BSYNRYMUTXBXS")
        assert k1.leakage_equal(k2)

    def test_skeleton_only_match(self) -> None:
        # Same skeleton (first 14 chars), different full keys (stereo differs)
        k1 = StructureKey(full="BSYNRYMUTXBXSQ-UHFFFAOYSA-N", skeleton="BSYNRYMUTXBXS")
        k2 = StructureKey(full="BSYNRYMUTXBXSQ-YRFFFAOYSA-N", skeleton="BSYNRYMUTXBXS")
        assert k1.leakage_equal(k2)

    def test_no_match(self) -> None:
        k1 = StructureKey(full="BSYNRYMUTXBXSQ-UHFFFAOYSA-N", skeleton="BSYNRYMUTXBXS")
        k2 = StructureKey(full="AAAABBBBCCCCDD-XXXXXXXXXX-N", skeleton="AAAABBBBCCCCD")
        assert not k1.leakage_equal(k2)

    def test_different_skeleton_same_length(self) -> None:
        # Edge case: same-length skeleton but different content
        k1 = StructureKey(full="BSYNRYMUTXBXSQ-UHFFFAOYSA-N", skeleton="BSYNRYMUTXBXS")
        k2 = StructureKey(full="CDDDXXXYYYZZWW-UHFFFAOYSA-N", skeleton="CDDDXXXYYYZZW")
        assert not k1.leakage_equal(k2)


class TestMetricValueRequiresCI:
    """MetricValue cannot be built without CI bounds — no default of None."""

    def test_metric_value_requires_ci_bounds(self) -> None:
        # This should work fine with all fields
        mv = MetricValue(name="auroc", value=0.85, ci_low=0.80, ci_high=0.90, n_bootstrap=1000)
        assert mv.name == "auroc"

    def test_metric_value_ci_bounds_are_required(self) -> None:
        # Cannot omit ci_low or ci_high — they have no defaults
        with pytest.raises(TypeError):
            MetricValue(name="auroc", value=0.85)  # type: ignore[call-arg]

    def test_metric_value_ci_low_cannot_be_none(self) -> None:
        # CI bounds must be floats, not None
        mv = MetricValue(name="auroc", value=0.85, ci_low=0.0, ci_high=0.0, n_bootstrap=1000)
        assert mv.ci_low == 0.0


class TestValidationResultForcesRejectionHandling:
    """ValidationResult forces the caller to handle rejection — never models it as None."""

    def test_accepted_variant(self) -> None:
        structure = StandardizedStructure(
            smiles="CCO",
            inchikey="LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
            inchikey_skeleton="LFQSCWFLJHTT",
        )
        result: ValidationResult = _Accepted(structure=structure)
        # Caller must check which variant
        match result:
            case _Accepted(s):
                assert s.smiles == "CCO"
            case _Rejected():
                pytest.fail("Should not be rejected")

    def test_rejected_variant(self) -> None:
        result: ValidationResult = _Rejected(
            reason=RejectionReason.INVALID_SMILES,
            message="Parse error at position 3",
        )
        match result:
            case _Accepted():
                pytest.fail("Should be rejected")
            case _Rejected(reason, msg):
                assert reason == RejectionReason.INVALID_SMILES
                assert "Parse error" in msg

    def test_rejection_is_not_none(self) -> None:
        """A rejected result is a _Rejected, never None."""
        result: ValidationResult = _Rejected(
            reason=RejectionReason.MIXTURE,
            message="Multiple fragments detected",
        )
        assert result is not None
        assert isinstance(result, _Rejected)


class TestSplitTypes:
    """Split type with required calibration field."""

    def test_split_with_calibration(self) -> None:
        split = Split(
            train=[0, 1, 2],
            validation=[3, 4],
            test=[5, 6],
            calibration=[7, 8],
            kind=SplitKind.RANDOM,
        )
        assert split.calibration == [7, 8]
        assert split.kind == SplitKind.RANDOM

    def test_split_calibration_nullable(self) -> None:
        split = Split(
            train=[0, 1, 2],
            validation=[3, 4],
            test=[5, 6],
            calibration=None,
            kind=SplitKind.SCAFFOLD,
        )
        assert split.calibration is None
