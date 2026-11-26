"""Dataset digest: stable, order-independent content hash.

docs/SPEC.md non-negotiable 4: every dataset is checksummed and pinned.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from trustbioeval.types import DatasetDigest

if TYPE_CHECKING:
    from collections.abc import Sequence


def dataset_digest(rows: Sequence[object]) -> DatasetDigest:
    """Compute a stable, order-independent content hash of dataset rows.

    The digest is stable across row permutations and changes when any value changes.
    Uses SHA-256 by default.

    Phase 2: full implementation with configurable serialization.
    """
    # Sort rows for order-independence, serialize to bytes, hash.
    sorted_reprs = sorted(repr(row) for row in rows)
    combined = "\n".join(sorted_reprs).encode("utf-8")
    hexdigest = hashlib.sha256(combined).hexdigest()
    return DatasetDigest(
        algorithm="sha256",
        hexdigest=hexdigest,
        n_rows=len(rows),
    )
