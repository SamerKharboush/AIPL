"""Branch C: TabPFN-style in-context head on fused features.  Interface only.

ADR-0002 §Decision specifies Branch C as a TabPFN-style in-context tabular model over
Branch-A embeddings concatenated with the top-k Branch-B descriptors.

This module is a **stub that names precisely what is missing**.  TabPFN is not
approximated with a substitute learner; a stand-in that pretended to be the architecture
would be a lie in the model registry.  Every method raises ``NotImplementedError``.

What is missing:
  * ``tabpfn`` — not installed and not an approved dependency.
  * Branch-A embeddings, which Branch C consumes as input — themselves unavailable
    (see ``branch_a``).

Discovery: ``BranchCPredictor.is_available()`` returns ``False``; ``registry.available()``
lists it so a caller can see it is registered but unusable; the stacking meta-learner
skips it with a recorded reason.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from admet_models.base import Predictor

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from admet_models.types import Endpoint, Prediction

_MISSING = (
    "Phase 3b: Branch C requires tabpfn plus Branch-A (CheMeleon) embeddings as input "
    "(ADR-0002); not yet an approved dependency"
)


class BranchCPredictor(Predictor):
    """Interface-only Branch C.  Every method raises ``NotImplementedError``."""

    def __init__(self, endpoint: Endpoint, *, seed: int) -> None:
        self.endpoint = endpoint
        self.seed = int(seed)

    def fit(
        self,
        features: NDArray[Any],
        labels: NDArray[Any],
        *,
        calibration_features: NDArray[Any] | None = None,
        calibration_labels: NDArray[Any] | None = None,
    ) -> None:
        raise NotImplementedError(_MISSING)

    def predict(self, features: NDArray[Any]) -> NDArray[Any]:
        raise NotImplementedError(_MISSING)

    def predict_with_uncertainty(self, features: NDArray[Any]) -> list[Prediction]:
        raise NotImplementedError(_MISSING)

    def embed(self, features: NDArray[Any]) -> NDArray[Any]:
        raise NotImplementedError(_MISSING)

    @classmethod
    def is_available(cls) -> bool:
        """Branch C is registered but not usable: tabpfn and Branch A are absent."""
        return False

    @classmethod
    def unavailable_reason(cls) -> str:
        """Human-readable reason a caller can surface verbatim."""
        return _MISSING
