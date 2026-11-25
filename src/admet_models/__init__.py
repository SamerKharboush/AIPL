"""ADMET model interfaces and the always-available Branch B implementation.

Branch A (Chemprop v2 + CheMeleon) and Branch C (TabPFN-style head) are registered but
interface-only: they need packages and checkpoints that are not approved dependencies.
``registry.available()`` lists all three so a caller can discover them;
``Predictor.is_available()`` distinguishes the usable one.
"""

from admet_models.base import Predictor
from admet_models.branch_a import BranchAPredictor
from admet_models.branch_b import LightGBMPredictor
from admet_models.branch_c import BranchCPredictor
from admet_models.registry import available, get, register
from admet_models.stacking import StackedPredictor, StackingResult
from admet_models.types import Endpoint, Prediction, TaskType

register("branch_a", lambda **kw: BranchAPredictor(**kw))
register("branch_b", lambda **kw: LightGBMPredictor(**kw))
register("branch_c", lambda **kw: BranchCPredictor(**kw))

__all__ = [
    "BranchAPredictor",
    "BranchCPredictor",
    "Endpoint",
    "LightGBMPredictor",
    "Prediction",
    "Predictor",
    "StackedPredictor",
    "StackingResult",
    "TaskType",
    "available",
    "get",
    "register",
]
