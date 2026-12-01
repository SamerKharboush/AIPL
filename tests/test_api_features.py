"""Feature cache tests: chemistry once per library, nothing dropped, no chemistry here.

SPEC.md §4 (Serving) requires Standardized Structures to be computed once and every
endpoint to batch over them.  The cache counts its injected chemistry calls, so the
once-per-library contract is measured rather than asserted.
"""

from __future__ import annotations

import pytest

from admet_api.features import SERVING_FINGERPRINT_BITS, LibraryFeatureCache
from chemops.types import RejectionReason
from tests.fixtures.synthetic_screening import synthetic_library
from trustbioeval.digest import dataset_digest


def _digest_of(smiles: tuple[str, ...]) -> object:
    return dataset_digest(list(smiles))


class TestChemistryHappensOncePerLibrary:
    def test_preparing_the_same_library_twice_does_the_chemistry_once(self) -> None:
        smiles = synthetic_library(seed=5, n_rows=8)
        cache = LibraryFeatureCache()
        digest = _digest_of(smiles)

        first = cache.prepare(smiles, digest)  # type: ignore[arg-type]
        assert cache.standardize_calls == 1
        assert cache.feature_calls == 1

        second = cache.prepare(smiles, digest)  # type: ignore[arg-type]
        assert cache.standardize_calls == 1, "standardization ran a second time"
        assert cache.feature_calls == 1, "featurization ran a second time"
        assert second is first

    def test_two_libraries_differing_by_one_molecule_get_different_cache_keys(self) -> None:
        base = synthetic_library(seed=5, n_rows=8)
        other = (*base[:-1], "c1ccc2[nH]ccc2c1")
        assert base != other
        cache = LibraryFeatureCache()

        first = cache.prepare(base, _digest_of(base))  # type: ignore[arg-type]
        second = cache.prepare(other, _digest_of(other))  # type: ignore[arg-type]

        assert first.digest.hexdigest != second.digest.hexdigest
        assert cache.standardize_calls == 2
        assert set(first.cache_keys) != set(second.cache_keys)

    def test_a_digest_reused_for_different_rows_is_refused(self) -> None:
        """A digest is a pin.  Serving different rows under it would void every result."""
        smiles = synthetic_library(seed=5, n_rows=8)
        cache = LibraryFeatureCache()
        digest = _digest_of(smiles)
        cache.prepare(smiles, digest)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="digest collision"):
            cache.prepare(smiles[:-1], digest)  # type: ignore[arg-type]

    def test_a_reordered_library_is_not_treated_as_a_collision(self) -> None:
        """``dataset_digest`` is order-independent by design, so a permutation is valid.

        The two components must agree on what identity means: the digest says a permuted
        library is the same dataset, so the cache must not call it a collision.  It does
        get its own envelope, because the row indices it reports have to point at the
        caller's own CSV lines.
        """
        smiles = synthetic_library(seed=5, n_rows=8)
        reversed_rows = tuple(reversed(smiles))
        assert _digest_of(smiles).hexdigest == _digest_of(reversed_rows).hexdigest  # type: ignore[attr-defined]

        cache = LibraryFeatureCache()
        forward = cache.prepare(smiles, _digest_of(smiles))  # type: ignore[arg-type]
        backward = cache.prepare(reversed_rows, _digest_of(reversed_rows))  # type: ignore[arg-type]

        assert forward.input_smiles == smiles
        assert backward.input_smiles == reversed_rows
        assert forward.digest.hexdigest == backward.digest.hexdigest

    def test_a_reordered_library_reports_its_own_row_indices(self) -> None:
        """The reason a permutation gets its own envelope rather than the cached one."""
        good = synthetic_library(seed=5, n_rows=4)
        first = ("not_a_molecule", *good)
        second = (*good, "not_a_molecule")
        cache = LibraryFeatureCache()

        front = cache.prepare(first, _digest_of(first))  # type: ignore[arg-type]
        back = cache.prepare(second, _digest_of(second))  # type: ignore[arg-type]

        assert front.rejections[0].row_index == 0
        assert back.rejections[0].row_index == len(good)

    def test_the_default_serving_width_is_what_the_matrix_actually_has(self) -> None:
        smiles = synthetic_library(seed=5, n_rows=8)
        cache = LibraryFeatureCache()
        envelope = cache.prepare(smiles, _digest_of(smiles))  # type: ignore[arg-type]
        assert envelope.matrix.shape == (len(envelope.accepted), SERVING_FINGERPRINT_BITS)


class TestRejectedRowsAreReportedNotDropped:
    def test_an_unparseable_row_is_reported_with_its_reason(self) -> None:
        smiles = (*synthetic_library(seed=5, n_rows=6), "not_a_molecule")
        cache = LibraryFeatureCache()
        envelope = cache.prepare(smiles, _digest_of(smiles))  # type: ignore[arg-type]

        summary = envelope.validation_summary()
        assert summary["n_input_rows"] == len(smiles)
        assert summary["n_accepted"] == len(smiles) - 1
        assert summary["n_rejected"] == 1
        assert summary["rejections"][0]["smiles"] == "not_a_molecule"
        assert summary["rejections"][0]["reason"] in {r.value for r in RejectionReason}
        assert summary["rejections"][0]["message"]

    def test_the_rejected_row_keeps_its_original_index(self) -> None:
        """A caller must be able to point at the offending line of their own CSV."""
        smiles = ("not_a_molecule", *synthetic_library(seed=5, n_rows=4))
        cache = LibraryFeatureCache()
        envelope = cache.prepare(smiles, _digest_of(smiles))  # type: ignore[arg-type]
        assert envelope.rejections[0].row_index == 0

    def test_the_accepted_count_plus_the_rejected_count_is_every_input_row(self) -> None:
        smiles = (*synthetic_library(seed=9, n_rows=10), "", "?!?")
        cache = LibraryFeatureCache()
        envelope = cache.prepare(smiles, _digest_of(smiles))  # type: ignore[arg-type]
        summary = envelope.validation_summary()
        assert summary["n_accepted"] + summary["n_rejected"] == summary["n_input_rows"]

    def test_duplicate_structure_keys_are_counted(self) -> None:
        smiles = synthetic_library(seed=9, n_rows=5)
        doubled = smiles + smiles
        cache = LibraryFeatureCache()
        envelope = cache.prepare(doubled, _digest_of(doubled))  # type: ignore[arg-type]
        assert envelope.validation_summary()["duplicate_full_structure_keys"] == len(smiles)

    def test_stereoisomers_are_counted_as_skeleton_duplicates_only(self) -> None:
        smiles = ("C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O")
        cache = LibraryFeatureCache()
        envelope = cache.prepare(smiles, _digest_of(smiles))  # type: ignore[arg-type]
        summary = envelope.validation_summary()
        assert summary["duplicate_full_structure_keys"] == 0
        assert summary["duplicate_skeleton_structure_keys"] == 1


class TestTheCacheDoesNoChemistryItself:
    def test_every_chemical_operation_is_an_injected_callable(self) -> None:
        """SPEC.md §3: chemistry never happens outside ``chemops``.

        Replacing all three injected callables must leave the cache with nothing chemical
        of its own to do; if it reached into RDKit directly, these stand-ins could not
        satisfy it.
        """
        import numpy as np

        from chemops.standardize import standardize_many

        smiles = synthetic_library(seed=3, n_rows=4)
        real = standardize_many(list(smiles))
        calls: list[str] = []

        def fake_standardize(rows: object) -> object:
            calls.append("standardize")
            return real

        def fake_key(structure: object) -> object:
            calls.append("key")
            from chemops.identity import structure_key

            return structure_key(structure)  # type: ignore[arg-type]

        def fake_features(structures: object) -> object:
            calls.append("features")
            return np.ones((len(list(structures)), 32))  # type: ignore[call-overload]

        cache = LibraryFeatureCache(
            standardize=fake_standardize,  # type: ignore[arg-type]
            key_of=fake_key,  # type: ignore[arg-type]
            feature_builder=fake_features,  # type: ignore[arg-type]
        )
        envelope = cache.prepare(smiles, _digest_of(smiles))  # type: ignore[arg-type]

        assert "standardize" in calls
        assert "features" in calls
        assert envelope.matrix.shape[1] == 32
