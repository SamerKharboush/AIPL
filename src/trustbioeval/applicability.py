"""kNN Applicability Domain in embedding space.

Per ADR-0003 §Decision 3: explicit AD flags compounds where conformal guarantee is weakened.
Phase 2 per PLAN.md.  Metric: Euclidean (L2) distance in the supplied embedding space.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


class KNNApplicabilityDomain:
    """kNN Applicability Domain using distance to training data in embedding space.

    Compounds outside the AD are flagged as out-of-domain, never silently passed.
    Distance is Euclidean (L2).  ``score`` is the **mean** distance to the ``k`` nearest
    training points; higher means further from the training cloud, i.e. more
    out-of-domain.
    """

    def __init__(self, n_neighbors: int = 5) -> None:
        if n_neighbors < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}")
        self.n_neighbors = n_neighbors
        self._train: NDArray[Any] | None = None

    def fit(self, train_embeddings: NDArray[Any]) -> KNNApplicabilityDomain:
        """Fit the AD on training embeddings and return ``self``.

        Stores the training matrix; distances are computed on demand so ``score`` stays
        exact for any query set.
        """
        x = np.asarray(train_embeddings, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("train_embeddings must be 2-D (n_rows, n_dims)")
        if x.shape[0] == 0:
            raise ValueError("cannot fit an Applicability Domain on zero training rows")
        self._train = x
        return self

    def _require_fit(self) -> NDArray[Any]:
        if self._train is None:
            raise RuntimeError("KNNApplicabilityDomain must be fitted before use")
        return self._train

    def score(self, embeddings: NDArray[Any]) -> NDArray[Any]:
        """Score embeddings by mean distance to k nearest training neighbors.

        Returns an array of scores; higher = more out-of-domain.
        """
        train = self._require_fit()
        x = np.asarray(embeddings, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2:
            raise ValueError("embeddings must be 1-D or 2-D")
        if x.shape[1] != train.shape[1]:
            raise ValueError(
                f"dimension mismatch: query has {x.shape[1]}, training data has {train.shape[1]}"
            )
        k = min(self.n_neighbors, train.shape[0])
        # Squared L2 via the dot-product identity, chunked over queries to bound memory.
        out = np.empty(x.shape[0], dtype=np.float64)
        chunk = max(1, int(4_000_000 // max(1, train.shape[0])))
        for start in range(0, x.shape[0], chunk):
            block = x[start : start + chunk]
            d2 = (
                (block**2).sum(axis=1)[:, None]
                + (train**2).sum(axis=1)[None, :]
                - 2.0 * block @ train.T
            )
            np.maximum(d2, 0.0, out=d2)
            idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
            out[start : start + chunk] = np.sqrt(d2[np.arange(d2.shape[0])[:, None], idx]).mean(
                axis=1
            )
        return out

    def in_domain(
        self,
        embeddings: NDArray[Any],
        threshold: float,
    ) -> NDArray[Any]:
        """Return a boolean mask: True where score <= threshold (in domain).

        A score exactly at the threshold counts as in-domain.
        """
        return self.score(embeddings) <= threshold

    def threshold_from_train(self, percentile: float = 95.0) -> float:
        """Derive an AD threshold from the training set itself.

        Returns the ``percentile``-th percentile of the training set's own kNN scores
        (each training point scored against the other training points, i.e. leaving itself
        out).  A caller cannot pick an absolute distance meaningfully, so this is the
        usual rule; ``percentile=95`` means ~95% of training points are in-domain by
        construction.
        """
        train = self._require_fit()
        if not 0.0 <= percentile <= 100.0:
            raise ValueError(f"percentile must be in [0, 100], got {percentile}")
        if train.shape[0] < 2:
            return 0.0
        k = min(self.n_neighbors, train.shape[0] - 1)
        d2 = (
            (train**2).sum(axis=1)[:, None]
            + (train**2).sum(axis=1)[None, :]
            - 2.0 * train @ train.T
        )
        np.maximum(d2, 0.0, out=d2)
        np.fill_diagonal(d2, np.inf)  # a point is not its own neighbour
        idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
        knn = np.sqrt(d2[np.arange(d2.shape[0])[:, None], idx]).mean(axis=1)
        return float(np.percentile(knn, percentile))
