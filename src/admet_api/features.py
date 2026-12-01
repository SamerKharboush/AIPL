"""Library-scoped feature cache.

Standardization, Structure Keys and fingerprints happen **once per library**; every
endpoint reads the same ``LibraryFeatures`` envelope.  There is no chemistry in this
module: every chemical operation is an injected callable from ``chemops`` (the defaults
are ``standardize_many``, ``structure_key`` and ``ecfp_counts``).  The cache counts those
calls so the once-per-library contract can be tested.

Rejected rows are carried into the envelope and reported; none is silently dropped.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from chemops.features import ecfp_counts
from chemops.identity import structure_key
from chemops.standardize import standardize_many
from chemops.types import RejectionReason, _Accepted

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from typing import Any

    from numpy.typing import NDArray

    from chemops.types import StandardizedStructure, StructureKey, ValidationResult
    from trustbioeval.types import DatasetDigest

SERVING_FINGERPRINT_BITS = 128
"""Small default ECFP width for serving.

A screening request does **not** state a width.  The width is a property of the cache's
injected ``feature_builder``, and every consumer reads it off the envelope's matrix, so
provenance can only ever record the width that was actually used to fit and predict.
"""

_DEFAULT_FEATURE_BUILDER = partial(ecfp_counts, n_bits=SERVING_FINGERPRINT_BITS)


@dataclass(frozen=True)
class AcceptedRow:
    """One accepted library row with its chemistry-derived identity."""

    row_index: int
    input_smiles: str
    structure: StandardizedStructure
    key: StructureKey


@dataclass(frozen=True)
class RowRejection:
    """A rejected library row.  Reason and message come verbatim from ``chemops``."""

    row_index: int
    input_smiles: str
    reason: RejectionReason
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_index": self.row_index,
            "smiles": self.input_smiles,
            "reason": self.reason.value,
            "message": self.message,
        }


@dataclass(frozen=True)
class LibraryFeatures:
    """The one standardized envelope shared by every endpoint for one library."""

    digest: DatasetDigest
    input_smiles: tuple[str, ...]
    accepted: tuple[AcceptedRow, ...]
    rejections: tuple[RowRejection, ...]
    matrix: NDArray[Any]

    @property
    def structures(self) -> tuple[StandardizedStructure, ...]:
        return tuple(row.structure for row in self.accepted)

    @property
    def cache_keys(self) -> tuple[tuple[str, str, str], ...]:
        """Keys under which this envelope is indexed: (library digest, full, skeleton)."""
        return tuple(
            (self.digest.hexdigest, row.key.full, row.key.skeleton) for row in self.accepted
        )

    def validation_summary(self) -> dict[str, Any]:
        """Rejections with reasons, plus duplicate Structure Keys.  Nothing is dropped."""
        counts = Counter(rejection.reason.value for rejection in self.rejections)
        full_keys = [row.key.full for row in self.accepted]
        skeleton_keys = [row.key.skeleton for row in self.accepted]
        key_counts = Counter(full_keys)
        skeleton_counts = Counter(skeleton_keys)
        return {
            "dataset_digest": {
                "algorithm": self.digest.algorithm,
                "hexdigest": self.digest.hexdigest,
                "n_rows": self.digest.n_rows,
            },
            "n_input_rows": len(self.input_smiles),
            "n_accepted": len(self.accepted),
            "n_rejected": len(self.rejections),
            "rejections_by_reason": {key: counts[key] for key in sorted(counts)},
            "rejections": [rejection.to_dict() for rejection in self.rejections],
            "duplicate_full_structure_keys": sum(count - 1 for count in key_counts.values()),
            "duplicate_skeleton_structure_keys": sum(
                count - 1 for count in skeleton_counts.values()
            ),
        }


class LibraryFeatureCache:
    """Cache keyed by library digest **and** StructureKey, with bounded chemistry calls.

    A ``DatasetDigest`` is order-independent by design (see ``trustbioeval.digest``: it
    sorts row representations before hashing, so a permutation of the same rows is the
    same dataset).  The cache therefore cannot treat "same digest, different row order" as
    a collision - that is the digest working as specified.  What it *must* still catch is a
    genuine collision: the same digest presented with a different **multiset** of rows,
    which would mean serving one library's features under another's pin.

    So an entry is keyed by the digest plus the exact row order, and the multiset behind
    each digest is remembered separately.  A permutation gets its own envelope, because row
    indices in ``validation_summary`` must point at the caller's own CSV lines; that costs
    one extra standardization pass for a re-ordered resubmission, which is the honest price
    of reporting the right line numbers.
    """

    def __init__(
        self,
        *,
        standardize: Callable[[Iterable[str]], list[ValidationResult]] = standardize_many,
        key_of: Callable[[StandardizedStructure], StructureKey] = structure_key,
        feature_builder: Callable[
            [Sequence[StandardizedStructure]], NDArray[Any]
        ] = _DEFAULT_FEATURE_BUILDER,
    ) -> None:
        self.standardize = standardize
        self.key_of = key_of
        self.feature_builder = feature_builder
        self.standardize_calls = 0
        self.key_calls = 0
        self.feature_calls = 0
        self._by_digest: dict[tuple[str, str], LibraryFeatures] = {}
        self._contents: dict[str, tuple[str, ...]] = {}
        self._by_key: dict[tuple[str, str, str], tuple[str, str]] = {}

    @staticmethod
    def _order_key(rows: tuple[str, ...]) -> str:
        """Hash of the exact row order, distinguishing permutations of one digest."""
        joined = "\n".join(rows).encode("utf-8")
        return hashlib.sha256(joined).hexdigest()

    def prepare(self, smiles: Sequence[str], digest: DatasetDigest) -> LibraryFeatures:
        """Standardize and featurize once per (digest, row order).

        Returns the cached envelope for a repeated submission.  A permutation of the same
        rows is a different envelope but not an error; a different *multiset* under the
        same digest is a true collision and is refused.
        """
        rows = tuple(smiles)
        entry_key = (digest.hexdigest, self._order_key(rows))

        known = self._contents.get(digest.hexdigest)
        if known is not None and known != tuple(sorted(rows)):
            raise ValueError(
                "library digest collision: the same digest was presented with a different "
                "set of SMILES rows; refusing to serve features under a pinned digest"
            )

        cached = self._by_digest.get(entry_key)
        if cached is not None:
            return cached

        results = self.standardize(rows)
        self.standardize_calls += 1
        if len(results) != len(rows):
            raise ValueError("chemops.standardize_many returned the wrong number of results")

        accepted: list[AcceptedRow] = []
        rejections: list[RowRejection] = []
        for index, (raw, result) in enumerate(zip(rows, results, strict=True)):
            if isinstance(result, _Accepted):
                key = self.key_of(result.structure)
                self.key_calls += 1
                accepted.append(
                    AcceptedRow(
                        row_index=index,
                        input_smiles=raw,
                        structure=result.structure,
                        key=key,
                    )
                )
            else:
                rejections.append(
                    RowRejection(
                        row_index=index,
                        input_smiles=raw,
                        reason=result.reason,
                        message=result.message,
                    )
                )

        matrix = np.asarray(self.feature_builder(tuple(row.structure for row in accepted)))
        self.feature_calls += 1
        if matrix.ndim != 2 or matrix.shape[0] != len(accepted):
            raise ValueError("feature_builder must return one finite row per accepted structure")

        envelope = LibraryFeatures(
            digest=digest,
            input_smiles=rows,
            accepted=tuple(accepted),
            rejections=tuple(rejections),
            matrix=matrix,
        )
        self._by_digest[entry_key] = envelope
        self._contents[digest.hexdigest] = tuple(sorted(rows))
        for cache_key in envelope.cache_keys:
            # A repeated key is reported by ``validation_summary``; it maps to the same
            # envelope here instead of becoming a second cache entry.
            self._by_key.setdefault(cache_key, entry_key)
        return envelope

    def lookup(self, cache_key: tuple[str, str, str]) -> LibraryFeatures:
        """Fetch the envelope pinned by (library digest, full key, skeleton key)."""
        entry_key = self._by_key.get(cache_key)
        if entry_key is None:
            raise KeyError(f"no cached library for StructureKey {cache_key!r}")
        return self._by_digest[entry_key]
