"""Unit tests for chemops.splits: disjointness, coverage, reproducibility, calibration.

Uses hypothesis to generate index counts and fractions and assert the invariants
hold for all three split kinds.
"""

from hypothesis import given, settings
from hypothesis import strategies as st

from chemops.scaffolds import bemis_murcko_scaffold
from chemops.splits import split_random, split_scaffold, split_temporal
from chemops.standardize import standardize
from chemops.types import Split, SplitKind, _Accepted

# A pool of distinct structures large enough to exercise every split path.
_POOL = [
    "CCO",
    "c1ccccc1",
    "CC(=O)O",
    "C[C@H](O)C(=O)O",
    "c1ccc2c(c1)CN=CCO2",
    "CC(C)C",
    "C1CCCCC1",
    "c1ccncc1",
    "CC(=O)Nc1ccccc1",
    "O=C(O)c1ccccc1",
    "CCOC(=O)C",
    "c1ccc2[nH]ccc2c1",
]


def _structures(n: int) -> list[object]:
    out = []
    for i in range(n):
        r = standardize(_POOL[i % len(_POOL)])
        assert isinstance(r, _Accepted)
        out.append(r.structure)
    return out


def _assert_invariants(split: Split, n: int) -> None:
    sets = [set(split.train), set(split.validation), set(split.test)]
    if split.calibration is not None:
        sets.append(set(split.calibration))
    seen: set[int] = set()
    for s in sets:
        assert not (seen & s), "split sets must be disjoint"
        seen |= s
    assert seen == set(range(n)), "split must cover every index"


class TestSplitInvariants:
    @settings(max_examples=50, deadline=None)
    @given(
        n=st.integers(min_value=4, max_value=40),
        seed=st.integers(min_value=0, max_value=2**32 - 1),
        test=st.floats(min_value=0.05, max_value=0.4),
        val=st.floats(min_value=0.05, max_value=0.3),
        cal=st.one_of(st.none(), st.floats(min_value=0.05, max_value=0.2)),
    )
    def test_random_invariants(self, n, seed, test, val, cal) -> None:
        if test + val + (cal or 0.0) >= 1.0:
            return
        split = split_random(
            _structures(n),
            seed=seed,
            test_fraction=test,
            validation_fraction=val,
            calibration_fraction=cal,
        )
        _assert_invariants(split, n)
        if cal is None:
            assert split.calibration is None

    @settings(max_examples=50, deadline=None)
    @given(
        n=st.integers(min_value=4, max_value=40),
        seed=st.integers(min_value=0, max_value=2**32 - 1),
        test=st.floats(min_value=0.05, max_value=0.4),
        val=st.floats(min_value=0.05, max_value=0.3),
        cal=st.one_of(st.none(), st.floats(min_value=0.05, max_value=0.2)),
    )
    def test_scaffold_invariants(self, n, seed, test, val, cal) -> None:
        if test + val + (cal or 0.0) >= 1.0:
            return
        split = split_scaffold(
            _structures(n),
            seed=seed,
            test_fraction=test,
            validation_fraction=val,
            calibration_fraction=cal,
        )
        _assert_invariants(split, n)

    @settings(max_examples=50, deadline=None)
    @given(
        n=st.integers(min_value=4, max_value=40),
        seed=st.integers(min_value=0, max_value=2**32 - 1),
        test=st.floats(min_value=0.05, max_value=0.4),
        val=st.floats(min_value=0.05, max_value=0.3),
        cal=st.one_of(st.none(), st.floats(min_value=0.05, max_value=0.2)),
    )
    def test_temporal_invariants(self, n, seed, test, val, cal) -> None:
        if test + val + (cal or 0.0) >= 1.0:
            return
        dates = list(range(n))  # already ordered; ties impossible here
        split = split_temporal(
            _structures(n),
            dates,
            seed=seed,
            test_fraction=test,
            validation_fraction=val,
            calibration_fraction=cal,
        )
        _assert_invariants(split, n)


class TestSplitSpecific:
    def test_random_reproducible(self) -> None:
        a = split_random(_structures(20), seed=42)
        b = split_random(_structures(20), seed=42)
        assert a == b

    def test_scaffold_reproducible(self) -> None:
        a = split_scaffold(_structures(20), seed=7)
        b = split_scaffold(_structures(20), seed=7)
        assert a == b

    def test_temporal_reproducible(self) -> None:
        dates = list(range(20))
        a = split_temporal(_structures(20), dates, seed=7)
        b = split_temporal(_structures(20), dates, seed=7)
        assert a == b

    def test_no_scaffold_crosses_boundary(self) -> None:
        from chemops.scaffolds import bemis_murcko_scaffold

        structs = _structures(24)
        split = split_scaffold(structs, seed=1)
        train_scaf = {bemis_murcko_scaffold(structs[i]) for i in split.train}
        test_scaf = {bemis_murcko_scaffold(structs[i]) for i in split.test}
        val_scaf = {bemis_murcko_scaffold(structs[i]) for i in split.validation}
        assert not (train_scaf & test_scaf)
        assert not (train_scaf & val_scaf)
        assert not (test_scaf & val_scaf)

    def test_temporal_no_test_predates_train(self) -> None:
        structs = _structures(20)
        # Distinct increasing dates.
        dates = [i * 10 for i in range(20)]
        split = split_temporal(structs, dates, seed=3)
        max_train = max(dates[i] for i in split.train)
        min_test = min(dates[i] for i in split.test)
        assert min_test > max_train

    def test_calibration_disjoint(self) -> None:
        split = split_random(_structures(30), seed=5, calibration_fraction=0.1)
        assert split.calibration is not None
        cal = set(split.calibration)
        assert not (cal & set(split.train))
        assert not (cal & set(split.validation))
        assert not (cal & set(split.test))

    def test_no_calibration_is_none(self) -> None:
        split = split_random(_structures(20), seed=5, calibration_fraction=None)
        assert split.calibration is None

    def test_kind_recorded(self) -> None:
        assert split_random(_structures(10), seed=1).kind == SplitKind.RANDOM
        assert split_scaffold(_structures(10), seed=1).kind == SplitKind.SCAFFOLD
        assert split_temporal(_structures(10), list(range(10)), seed=1).kind == SplitKind.TEMPORAL


class TestScaffoldSplitDirection:
    """The common scaffolds belong in train, the rare ones in test.

    Dealing the largest scaffold groups to test instead would fill the test set with
    the most familiar chemistry and inflate every reported metric — the failure mode
    SPEC.md section 5.2 exists to prevent.  These tests pin the direction so a
    refactor cannot silently flip it.
    """

    @staticmethod
    def _grouped() -> tuple[list[object], list[int]]:
        """20 molecules: 12 share one benzene scaffold, 8 have distinct scaffolds."""
        common = ["c1ccccc1" + "C" * (i + 1) for i in range(12)]
        rare = [
            "C1CCCCC1",
            "C1CCNCC1",
            "C1CCOC1",
            "c1ccncc1",
            "c1ccsc1",
            "C1CC1",
            "C1CCCC1",
            "c1cnc2ccccc2c1",
        ]
        structs = []
        for smi in common + rare:
            result = standardize(smi)
            assert isinstance(result, _Accepted), smi
            structs.append(result.structure)
        return structs, list(range(12))

    def test_largest_scaffold_group_lands_in_train(self) -> None:
        structs, common_idx = self._grouped()
        split = split_scaffold(structs, seed=1, test_fraction=0.2, validation_fraction=0.1)
        train = set(split.train)
        assert set(common_idx) <= train, (
            "the 12 molecules sharing the most common scaffold must all be in train, "
            "not dealt to test"
        )

    def test_test_set_holds_only_rare_scaffolds(self) -> None:
        structs, common_idx = self._grouped()
        split = split_scaffold(structs, seed=1, test_fraction=0.2, validation_fraction=0.1)
        assert not (set(split.test) & set(common_idx)), (
            "no molecule from the most common scaffold group may appear in test"
        )

    def test_no_scaffold_spans_a_boundary(self) -> None:
        structs, _ = self._grouped()
        split = split_scaffold(structs, seed=1, calibration_fraction=0.1)
        sides = {
            "train": split.train,
            "validation": split.validation,
            "test": split.test,
            "calibration": split.calibration or [],
        }
        scaffold_side: dict[str, str] = {}
        for side, idx in sides.items():
            for i in idx:
                scaf = bemis_murcko_scaffold(structs[i])  # type: ignore[arg-type]
                if scaf in scaffold_side:
                    assert scaffold_side[scaf] == side, (
                        f"scaffold {scaf!r} spans {scaffold_side[scaf]} and {side}"
                    )
                else:
                    scaffold_side[scaf] = side
