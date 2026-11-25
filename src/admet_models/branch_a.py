"""Branch A: CheMeleon frozen embeddings + MLP head.  Interface only — not buildable today.

ADR-0002 §Decision specifies Branch A as a Chemprop v2 D-MPNN with CheMeleon
descriptor-pretrained weights, used as a frozen (or lightly fine-tuned) feature extractor
under an MLP head.

This module is a **stub that names precisely what is missing**.  It is not a stand-in: no
sklearn MLP is substituted and no approximation of the architecture is attempted.  A model
registry that claimed a stand-in were Branch A would be a lie (the failure mode the
project exists to avoid).  Every method raises ``NotImplementedError`` naming the
dependency and the ADR that specifies it.

What is missing:
  * ``chemprop>=2`` and ``torch`` — not installed and not approved dependencies.
  * CheMeleon pretrained checkpoints — require a licence review, which is a human
    decision, not an implementer's.

Discovery: ``BranchAPredictor.is_available()`` returns ``False`` and
``registry.available()`` lists it so a caller can see it is registered but unusable; the
stacking meta-learner skips it with a recorded reason (see ``stacking``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from admet_models.base import Predictor

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from admet_models.types import Endpoint, Prediction

_MISSING = (
    "Phase 3b: Branch A requires chemprop>=2 and torch, plus CheMeleon weights "
    "(ADR-0002); not yet an approved dependency"
)


class BranchAPredictor(Predictor):
    """Interface-only Branch A.  Every method raises ``NotImplementedError``."""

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
        """Branch A is registered but not usable: chemprop/torch/CheMeleon are absent."""
        return False

    @classmethod
    def unavailable_reason(cls) -> str:
        """Human-readable reason a caller can surface verbatim."""
        return _MISSING
