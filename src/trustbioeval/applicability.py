"""kNN Applicability Domain in embedding space.

Per ADR-0003 §Decision 3: explicit AD flags compounds where conformal guarantee is weakened.
Phase 2 implementation per PLAN.md.
"""

from __future__ import annotations

from typing import Any

from numpy.typing import NDArray


class KNNApplicabilityDomain:
    """kNN Applicability Domain using distance to training data in embedding space.

    Compounds outside the AD are flagged as out-of-domain, never silently passed.
    """

    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors

    def fit(self, train_embeddings: NDArray[Any]) -> None:
        """Fit the AD on training embeddings.

        Phase 2: store training embeddings, compute pairwise distances.
        """
        raise NotImplementedError("Phase 2: KNNApplicabilityDomain.fit()")

    def score(self, embeddings: NDArray[Any]) -> NDArray[Any]:
        """Score embeddings by mean distance to k nearest training neighbors.

        Returns an array of scores; higher = more out-of-domain.

        Phase 2: kNN distance computation.
        """
        raise NotImplementedError("Phase 2: KNNApplicabilityDomain.score()")

    def in_domain(
        self,
        embeddings: NDArray[Any],
        threshold: float,
    ) -> NDArray[Any]:
        """Return a boolean mask: True where score <= threshold (in domain).

        Phase 2: threshold comparison.
        """
        raise NotImplementedError("Phase 2: KNNApplicabilityDomain.in_domain()")
