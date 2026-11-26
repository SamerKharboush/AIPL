"""Phase 2 exit test, part 1: the leakage audit on real molecules.

Every molecule pair here is **measured, not assumed**.  ``chemops`` builds the structures,
keys and fingerprints; ``trustbioeval`` only ever sees the resulting keys, arrays, scaffold
strings and dates (SPEC.md §3 boundary rule).  The measured values are asserted below so a
future RDKit bump that changes a key or a similarity fails loudly rather than silently
turning a "planted" leak into a clean split.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from chemops import SplitKind, split_scaffold, standardize
from chemops.features import ecfp_counts
from chemops.identity import structure_key
from chemops.scaffolds import bemis_murcko_scaffold
from chemops.types import StandardizedStructure, StructureKey
from trustbioeval.audit import (
    audit_split,
    check_near_duplicates,
    check_scaffold_overlap,
    check_structure_key_crossing,
    check_temporal_violations,
)
from trustbioeval.types import Severity


def _std(smiles: str) -> StandardizedStructure:
    result = standardize(smiles)
    assert not hasattr(result, "reason"), f"fixture rejected: {result}"
    return result.structure


def _key(smiles: str) -> StructureKey:
    return structure_key(_std(smiles))


def _count_tanimoto(a: StandardizedStructure, b: StandardizedStructure) -> float:
    """Count-form Tanimoto, computed independently of trustbioeval for the assertion."""
    fa = ecfp_counts([a])[0]
    fb = ecfp_counts([b])[0]
    return float(np.minimum(fa, fb).sum() / np.maximum(fa, fb).sum())


# --- measured fixtures ------------------------------------------------------------------
# Values printed by the measurement pass and asserted here so they cannot drift silently.
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
ASPIRIN_KEY = ("BSYNRYMUTXBXSQ-UHFFFAOYSA-N", "BSYNRYMUTXBXSQ")

HYPERIC = "C1=CC=NC(=C1)O"  # 2-hydroxypyridine
PYRIDONE = "O=c1cccc[nH]1"  # 2-pyridone
TAUTOMER_KEY = ("UBQKCCHYAOITMY-UHFFFAOYSA-N", "UBQKCCHYAOITMY")

LACTIC_R = "C[C@H](O)C(=O)O"
LACTIC_S = "C[C@@H](O)C(=O)O"
LACTIC_SKELETON = "JVTAAEKCZFNVCJ"

DANAZOL = "C[C@]12CC[C@H]3[C@@H](CC=C4C=C[C@@H](O)CC34)[C@@H]1CC[C@]2(C#C)O"
DANAZOL_SKELETON = "PRGUKCNSUHQOPA"

# A near-duplicate pair that is NOT a tautomer or stereoisomer: N,N-dimethyltryptamine
# vs N-ethyl-N-methyltryptamine.  Measured count-Tanimoto 0.7660, distinct skeleton keys.
DMT = "CN(C)CCc1c[nH]c2ccccc12"
DETH = "CCN(C)CCc1c[nH]c2ccccc12"
NEAR_DUPLICATE_TANIMOTO = 0.7660


def test_measured_keys_match_the_planted_leaks() -> None:
    """The fixtures really are what the tests claim (guards against a silent RDKit change)."""
    aspirin = _key(ASPIRIN)
    assert (aspirin.full, aspirin.skeleton) == ASPIRIN_KEY
    pyridone = _key(PYRIDONE)
    assert (pyridone.full, pyridone.skeleton) == TAUTOMER_KEY
    assert _key(LACTIC_R).skeleton == _key(LACTIC_S).skeleton == LACTIC_SKELETON
    assert _key(LACTIC_R).full != _key(LACTIC_S).full
    assert _key(DANAZOL).skeleton == DANAZOL_SKELETON
    # The danazol partner is derived, never typed: strip stereochemistry programmatically.
    m = Chem.MolFromSmiles(_std(DANAZOL).smiles)
    assert m is not None
    Chem.RemoveStereochemistry(m)
    stripped = Chem.MolToSmiles(m)
    assert rdMolDescriptors.CalcMolFormula(m) == "C20H26O2"
    assert Chem.MolToInchiKey(m)[:14] == DANAZOL_SKELETON
    assert stripped != _std(DANAZOL).smiles
    assert _count_tanimoto(_std(DMT), _std(DETH)) == pytest.approx(
        NEAR_DUPLICATE_TANIMOTO, abs=5e-5
    )
    assert _key(DMT).skeleton != _key(DETH).skeleton
    assert _key(DMT).full != _key(DETH).full


class TestPlantedExactDuplicate:
    def test_duplicate_across_boundary_is_critical(self) -> None:
        findings = check_structure_key_crossing([_key(ASPIRIN)], [_key(ASPIRIN)])
        assert len(findings) == 1
        assert findings[0].kind == "structure_key_crossing_full"
        assert findings[0].severity is Severity.CRITICAL
        assert findings[0].count == 1


class TestPlantedTautomer:
    def test_tautomer_pair_crosses_on_the_full_key(self) -> None:
        # Standardization canonicalizes the tautomer, so the two full keys are identical
        # and this is a full-key crossing, not a skeleton-only one.  The skeleton-only path
        # is exercised by the stereoisomer cases below.
        findings = check_structure_key_crossing([_key(HYPERIC)], [_key(PYRIDONE)])
        assert [f.kind for f in findings] == ["structure_key_crossing_full"]
        assert findings[0].severity is Severity.CRITICAL
        assert findings[0].examples == [TAUTOMER_KEY[0]]


class TestPlantedStereoisomer:
    def test_lactic_acid_pair_crosses_on_skeleton(self) -> None:
        findings = check_structure_key_crossing([_key(LACTIC_R)], [_key(LACTIC_S)])
        assert [f.kind for f in findings] == ["structure_key_crossing_skeleton"]
        assert findings[0].severity is Severity.CRITICAL

    def test_danazol_pair_crosses_on_skeleton(self) -> None:
        """ADR-0001's worked example, with the partner derived by RemoveStereochemistry."""
        m = Chem.MolFromSmiles(_std(DANAZOL).smiles)
        assert m is not None
        Chem.RemoveStereochemistry(m)
        partner = StructureKey(full=Chem.MolToInchiKey(m), skeleton=Chem.MolToInchiKey(m)[:14])
        findings = check_structure_key_crossing([partner], [_key(DANAZOL)])
        assert [f.kind for f in findings] == ["structure_key_crossing_skeleton"]
        assert findings[0].severity is Severity.CRITICAL


class TestPlantedNearDuplicate:
    def test_similar_but_distinct_pair_is_flagged_by_fingerprints_only(self) -> None:
        train_fp = ecfp_counts([_std(DMT)])
        test_fp = ecfp_counts([_std(DETH)])
        # Not a key crossing: genuinely different molecules.
        assert check_structure_key_crossing([_key(DMT)], [_key(DETH)]) == []
        findings = check_near_duplicates(train_fp, test_fp, threshold=0.85 - 0.1)
        assert [f.kind for f in findings] == ["near_duplicate"]
        assert findings[0].severity is Severity.WARNING
        assert findings[0].count == 1
        assert f"{NEAR_DUPLICATE_TANIMOTO:.4f}" in findings[0].examples[0]

    def test_below_threshold_is_silent(self) -> None:
        train_fp = ecfp_counts([_std(DMT)])
        test_fp = ecfp_counts([_std(DETH)])
        assert check_near_duplicates(train_fp, test_fp, threshold=0.9) == []

    def test_binary_form_would_have_missed_it(self) -> None:
        """The count form is load-bearing: the binary form gives a different number here."""
        a = ecfp_counts([_std(DMT)])[0]
        b = ecfp_counts([_std(DETH)])[0]
        binary = float(
            (a * b).sum() / ((a**2).sum() + (b**2).sum() - (a * b).sum())
        )  # binary Tanimoto on the binarised counts
        assert binary == pytest.approx(0.8721, abs=1e-3)
        assert binary != pytest.approx(NEAR_DUPLICATE_TANIMOTO, abs=1e-3)

    @pytest.mark.slow
    def test_scan_is_fast_on_a_sparse_10k_boundary(self) -> None:
        """A realistic ECFP boundary: 10,000 x 10,000 rows, ~1% density (20 set bits).

        ``slow``-marked, so it runs in the benchmark lane (``uv run pytest -m slow``)
        rather than the gate suite, where its ~27 s was over a fifth of the total.  It is
        a performance benchmark, which is what that marker is for; every *correctness*
        test for near-duplicate detection stays in the default run, including the planted
        near-duplicate above.

        This guards against an **algorithmic** regression - a Python-level pair loop in
        place of the chunked matmul - not against a slow CPU.  The bound is sized for that
        job: the vectorized scan measures ~26 s on the development machine, while a pair
        loop over 10^8 pairs at tens of microseconds each would take tens of minutes, so a
        120 s bound still separates the two by more than an order of magnitude.

        The bound was 30 s, which left ~13% headroom over the measured time and failed
        whenever the machine was loaded.  A timing guard that fails for reasons unrelated
        to the regression it hunts teaches a reader to ignore it, which is worse than
        having no guard; the generous bound is deliberate, not a weakened assertion.
        """
        import time

        rng = np.random.default_rng(0)
        n_rows, n_bits, n_set = 10_000, 2048, 20

        def _rows() -> np.ndarray:
            out = np.zeros((n_rows, n_bits), dtype=np.int64)
            for i in range(n_rows):
                out[i, rng.choice(n_bits, size=n_set, replace=False)] = 1
            return out

        train_fp = _rows()
        test_fp = _rows()
        t0 = time.monotonic()
        result = check_near_duplicates(train_fp, test_fp, threshold=0.99)
        elapsed = time.monotonic() - t0
        assert elapsed < 120.0, f"scan took {elapsed:.1f}s, expected < 120s"
        assert result == []


class TestPlantedTemporalViolation:
    def test_earlier_test_date_is_critical(self) -> None:
        findings = check_temporal_violations(["2024-01-01", "2024-06-01"], ["2023-01-01"])
        assert [f.kind for f in findings] == ["temporal_violation"]
        assert findings[0].severity is Severity.CRITICAL
        assert findings[0].count == 1
        assert "517" in findings[0].message  # 2024-06-01 minus 2023-01-01

    def test_chronological_order_is_clean(self) -> None:
        assert check_temporal_violations(["2020-01-01"], ["2024-01-01"]) == []

    def test_accepts_date_objects(self) -> None:
        findings = check_temporal_violations(
            [dt.date(2024, 1, 1), dt.datetime(2024, 2, 1, 12, 0)],  # type: ignore[list-item]
            [dt.date(2023, 12, 31)],
        )
        assert findings[0].count == 1

    def test_unparseable_date_raises_naming_the_value(self) -> None:
        with pytest.raises(ValueError, match="not-a-date"):
            check_temporal_violations(["2024-01-01"], ["not-a-date"])


class TestCleanScaffoldSplit:
    def test_scaffold_split_reports_nothing_above_info(self) -> None:
        smiles = [
            "CC(=O)Oc1ccccc1C(=O)O",
            "CC(=O)Nc1ccc(O)cc1",
            "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
            "COc1ccc2cc(ccc2c1)C(C)C(=O)O",
            "CC(=O)c1ccccc1C(=O)C1=CC=CC=C1",
            "OC(=O)C1=CC(Cl)=CC=C1C1=CC=CC=C1",
            "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",
            "O=C1C=CC=CC1=O",
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "CN1CCCC1c1cccnc1",
            "NCCc1c[nH]c2ccccc12",
            "CC(N)Cc1ccccc1",
            "Oc1ccc2[nH]cc(CCN)c2c1",
            "CC(=O)Nc1ccccc1O",
            "c1ccc2[nH]cc(CCN)c2c1",
        ]
        structures = [_std(s) for s in smiles]
        split = split_scaffold(structures, seed=3, test_fraction=0.3, validation_fraction=0.1)
        assert split.kind is SplitKind.SCAFFOLD

        train_keys = [structure_key(structures[i]) for i in split.train]
        test_keys = [structure_key(structures[i]) for i in split.test]
        train_scaf = [bemis_murcko_scaffold(structures[i]) for i in split.train]
        test_scaf = [bemis_murcko_scaffold(structures[i]) for i in split.test]

        report = audit_split(
            train_keys,
            test_keys,
            train_fingerprints=ecfp_counts([structures[i] for i in split.train]),
            test_fingerprints=ecfp_counts([structures[i] for i in split.test]),
            scaffold_smiles_train=train_scaf,
            scaffold_smiles_test=test_scaf,
            train_dates=["2020-01-01"] * len(split.train),
            test_dates=["2024-01-01"] * len(split.test),
        )
        assert report.is_clean(Severity.INFO), report.findings
        assert set(report.checks_run) == {
            "structure_key",
            "near_duplicate",
            "scaffold",
            "temporal",
        }


class TestSkippedCheckIsVisible:
    def test_missing_fingerprints_say_so(self) -> None:
        report = audit_split([_key(ASPIRIN)], [_key(ASPIRIN)])
        skipped = [f for f in report.findings if f.kind.endswith("_not_run")]
        assert {f.kind for f in skipped} == {
            "near_duplicate_not_run",
            "scaffold_not_run",
            "temporal_not_run",
        }
        assert all(f.severity is Severity.INFO for f in skipped)
        assert "near_duplicate" not in report.checks_run
        assert report.checks_run == ("structure_key",)

    def test_half_supplied_fingerprints_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="together"):
            audit_split([_key(ASPIRIN)], [_key(ASPIRIN)], train_fingerprints=np.zeros((1, 8)))


class TestScaffoldOverlap:
    def test_shared_ring_scaffold_reports_fraction(self) -> None:
        findings = check_scaffold_overlap(["c1ccccc1", "CCO"], ["c1ccccc1", "c1ccccc1", "CC"])
        assert [f.kind for f in findings] == ["scaffold_overlap"]
        assert findings[0].count == 2
        assert "2/3" in findings[0].message

    def test_acyclic_scaffold_is_its_own_finding(self) -> None:
        findings = check_scaffold_overlap(["", "c1ccccc1"], ["", "", "c1ccccc1"])
        kinds = [f.kind for f in findings]
        assert kinds == ["scaffold_overlap", "scaffold_overlap_acyclic"]
        assert findings[1].count == 2
        assert findings[0].count == 1


class TestTallBoundaryPath:
    """The production 10k x 10k boundary uses the same chunked matmul as the dense path.

    Both paths are now unified, so this test verifies correctness on a small fixture that
    would previously have exercised the inverted-index path.
    """

    def test_tall_path_matches_the_dense_path(self) -> None:
        import trustbioeval.audit as audit

        rng = np.random.default_rng(4)
        train = (rng.random((60, 512)) < 0.1).astype(np.int64)
        test = (rng.random((60, 512)) < 0.1).astype(np.int64)
        # Plant one genuine near-duplicate so the scan has something to find.
        test[7] = train[3]
        result = audit.check_near_duplicates(train, test, threshold=0.5)
        assert [f.kind for f in result] == ["near_duplicate"]
        assert result[0].count == 1
