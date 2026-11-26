"""Abstract Predictor interface.

Phase 3 implementations: Branch A (Chemprop v2 + CheMeleon), Branch B (LightGBM),
Branch C (TabPFN-style head).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from admet_models.types import Prediction


class Predictor(ABC):
    """Abstract interface for an ADMET prediction model.

    All branches implement this interface.  Phase 3.
    """

    @abstractmethod
    def fit(
        self,
        features: NDArray[Any],
        labels: NDArray[Any],
        *,
        calibration_features: NDArray[Any] | None = None,
        calibration_labels: NDArray[Any] | None = None,
    ) -> None:
        """Train the model.

        ``calibration_features``/``calibration_labels`` are the dedicated calibration
        split (``chemops.splits`` ``Split.calibration``) that training never saw.
        Branch B **requires** them (docs/SPEC.md non-negotiable 2); a branch that does not
        need them may ignore them.
        """
        ...

    @abstractmethod
    def predict(
        self,
        features: NDArray[Any],
    ) -> NDArray[Any]:
        """Predict point estimates."""
        ...

    @abstractmethod
    def predict_with_uncertainty(
        self,
        features: NDArray[Any],
    ) -> list[Prediction]:
        """Predict with calibrated uncertainty and conformal intervals/sets.

        Per docs/SPEC.md non-negotiable 2.
        """
        ...

    @abstractmethod
    def embed(
        self,
        features: NDArray[Any],
    ) -> NDArray[Any]:
        """Compute embeddings for applicability domain analysis."""
        ...
