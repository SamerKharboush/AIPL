"""Deterministic multi-endpoint prioritization over ``Prediction`` objects only.

Weights are an explicit input: the sign encodes direction (positive = higher value is
better, negative = lower value is better) and the magnitude is the importance.  No
endpoint is filled in implicitly; a missing or extra weight is an error, and the report
prints the exact weight map used for the order.

Penalty rule (stated here because a reader must be able to reconstruct the order):
per-endpoint desirability is min-max normalized across the submitted library, sign-flipped
for negative weights, multiplied by ``|weight|``, then multiplied by a confidence factor.
The factor starts at 1.0; an out-of-domain prediction multiplies it by
``OUT_OF_DOMAIN_FACTOR`` and a wide conformal output multiplies it by
``WIDE_INTERVAL_FACTOR``.  "Wide" means above the library's own
``WIDE_INTERVAL_QUANTILE``-quantile of conformal width/ambiguity for that endpoint.
Out-of-domain compounds are also emitted as visible Liability Flags, not merely scored
lower.  No chemistry and no metric computation happen here.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from typing import TYPE_CHECKING, Any

from admet_models.types import Prediction

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

OUT_OF_DOMAIN_FACTOR = 0.25
WIDE_INTERVAL_FACTOR = 0.5
WIDE_INTERVAL_QUANTILE = 0.75
PENALTY_RULE = (
    "score = sum(|weight| * direction_sign * min-max desirability across library * "
    "0.25^out_of_domain * 0.5^wide_conformal); weight sign encodes higher/lower-is-better; "
    "wide = conformal width above the library's 75th percentile (quantile 0.75)"
)


@dataclass(frozen=True)
class ConformalEvidence:
    """Conformal output with its stated target coverage.  Exactly one form is present."""

    target_coverage: float
    conformal_set: frozenset[int] | None
    conformal_interval: tuple[float, float] | None

    def __post_init__(self) -> None:
        if not 0.0 < self.target_coverage < 1.0:
            raise ValueError(f"target coverage must be in (0, 1), got {self.target_coverage!r}")
        if (self.conformal_set is None) == (self.conformal_interval is None):
            raise ValueError(
                "conformal evidence needs exactly one of conformal_set or conformal_interval"
            )
        if self.conformal_interval is not None:
            low, high = self.conformal_interval
            if not (isfinite(low) and isfinite(high) and low <= high):
                raise ValueError(f"invalid conformal interval: {self.conformal_interval!r}")

    @classmethod
    def from_prediction(
        cls, prediction: Prediction, *, target_coverage: float
    ) -> ConformalEvidence:
        return cls(
            target_coverage=target_coverage,
            conformal_set=prediction.conformal_set,
            conformal_interval=prediction.conformal_interval,
        )

    @property
    def width(self) -> float:
        """Interval width, or set ambiguity (candidate pairs) for a classification set."""
        if self.conformal_interval is not None:
            low, high = self.conformal_interval
            return high - low
        assert self.conformal_set is not None
        return len(self.conformal_set) / 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_coverage": self.target_coverage,
            "conformal_set": (
                sorted(self.conformal_set) if self.conformal_set is not None else None
            ),
            "conformal_interval": (
                list(self.conformal_interval) if self.conformal_interval is not None else None
            ),
        }


@dataclass(frozen=True)
class LiabilityFlag:
    """A flag that cannot be constructed without its full provenance.

    No field has a default: an endpoint, a value, its conformal evidence with target
    coverage, the AD status and the model version are all mandatory (the ``MetricValue``
    pattern from ``trustbioeval``).
    """

    compound_id: str
    endpoint: str
    predicted_value: float
    uncertainty: float
    evidence: ConformalEvidence
    in_domain: bool
    model_version: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.endpoint.strip():
            raise ValueError("a liability flag must name its endpoint")
        if not self.model_version.strip():
            raise ValueError("a liability flag must name the model version that produced it")
        if not self.reasons or any(not reason.strip() for reason in self.reasons):
            raise ValueError("a liability flag must state why it was raised")
        if not isfinite(self.predicted_value) or not isfinite(self.uncertainty):
            raise ValueError("a liability flag needs finite value and uncertainty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "compound_id": self.compound_id,
            "endpoint": self.endpoint,
            "predicted_value": self.predicted_value,
            "uncertainty": self.uncertainty,
            "conformal": self.evidence.to_dict(),
            "in_domain": self.in_domain,
            "model_version": self.model_version,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class CompoundPredictions:
    """One compound's predictions, keyed by endpoint name."""

    compound_id: str
    smiles: str
    predictions: tuple[Prediction, ...]


@dataclass(frozen=True)
class RankedCompound:
    compound_id: str
    smiles: str
    score: float
    rank: int
    out_of_domain: bool
    flags: tuple[LiabilityFlag, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "compound_id": self.compound_id,
            "smiles": self.smiles,
            "score": self.score,
            "rank": self.rank,
            "out_of_domain": self.out_of_domain,
            "flags": [flag.to_dict() for flag in self.flags],
        }


@dataclass(frozen=True)
class PrioritizedShortlist:
    """The complete ranking with the weights and penalty rule that produced it."""

    weights: tuple[tuple[str, float], ...]
    penalty_rule: str
    items: tuple[RankedCompound, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": [[name, value] for name, value in self.weights],
            "penalty_rule": self.penalty_rule,
            "items": [item.to_dict() for item in self.items],
        }


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, ceil(q * len(ordered)) - 1))]


def build_shortlist(
    compounds: Sequence[CompoundPredictions],
    weights: Mapping[str, float],
    *,
    target_coverage: float,
) -> PrioritizedShortlist:
    """Rank compounds and produce liability flags.  ``weights`` has no default."""
    if not compounds:
        raise ValueError("cannot prioritize an empty library")
    by_endpoint: dict[str, list[Prediction]] = {}
    for compound in compounds:
        for prediction in compound.predictions:
            by_endpoint.setdefault(prediction.endpoint, []).append(prediction)
    names = tuple(sorted(by_endpoint))
    if set(weights) != set(names):
        raise ValueError(
            "weights must name exactly the requested endpoints: "
            f"missing {sorted(set(names) - set(weights))}, "
            f"extra {sorted(set(weights) - set(names))}"
        )
    if any(not isfinite(weight) or weight == 0.0 for weight in weights.values()):
        raise ValueError("every weight must be finite and non-zero (sign encodes direction)")

    ordered_weights = tuple((name, float(weights[name])) for name in names)
    widths = {
        name: [_evidence(prediction, target_coverage).width for prediction in by_endpoint[name]]
        for name in names
    }
    wide_threshold = {
        name: _quantile(values, WIDE_INTERVAL_QUANTILE) for name, values in widths.items()
    }

    per_compound: dict[str, dict[str, Prediction]] = {
        compound.compound_id: {p.endpoint: p for p in compound.predictions}
        for compound in compounds
    }
    if any(len(mapping) != len(names) for mapping in per_compound.values()):
        raise ValueError("each compound needs exactly one prediction per endpoint")
    if len(per_compound) != len(compounds):
        raise ValueError("compound_ids must be unique")

    scores: dict[str, float] = {}
    flags: dict[str, list[LiabilityFlag]] = {}
    for compound in compounds:
        total = 0.0
        compound_flags: list[LiabilityFlag] = []
        for name, weight in ordered_weights:
            prediction = per_compound[compound.compound_id][name]
            values = [p.value for p in by_endpoint[name]]
            low, high = min(values), max(values)
            normalized = 0.5 if high == low else (prediction.value - low) / (high - low)
            desirability = normalized if weight > 0 else 1.0 - normalized
            evidence = _evidence(prediction, target_coverage)
            wide = evidence.width > wide_threshold[name]
            factor = 1.0
            reasons: list[str] = []
            if not prediction.in_domain:
                factor *= OUT_OF_DOMAIN_FACTOR
                reasons.append("out_of_applicability_domain")
            if wide:
                factor *= WIDE_INTERVAL_FACTOR
                reasons.append("wide_conformal_output")
            if evidence.conformal_set is not None and not evidence.conformal_set:
                reasons.append("empty_conformal_set")
            total += abs(weight) * desirability * factor
            if reasons:
                compound_flags.append(
                    LiabilityFlag(
                        compound_id=compound.compound_id,
                        endpoint=name,
                        predicted_value=prediction.value,
                        uncertainty=prediction.uncertainty,
                        evidence=evidence,
                        in_domain=prediction.in_domain,
                        model_version=prediction.model_version,
                        reasons=tuple(reasons),
                    )
                )
        scores[compound.compound_id] = total
        flags[compound.compound_id] = compound_flags

    ordered = sorted(compounds, key=lambda c: (-scores[c.compound_id], c.compound_id))
    items = tuple(
        RankedCompound(
            compound_id=compound.compound_id,
            smiles=compound.smiles,
            score=scores[compound.compound_id],
            rank=rank,
            out_of_domain=any(not p.in_domain for p in compound.predictions),
            flags=tuple(flags[compound.compound_id]),
        )
        for rank, compound in enumerate(ordered, start=1)
    )
    return PrioritizedShortlist(
        weights=ordered_weights,
        penalty_rule=PENALTY_RULE,
        items=items,
    )


def _evidence(prediction: Prediction, target_coverage: float) -> ConformalEvidence:
    return ConformalEvidence.from_prediction(prediction, target_coverage=target_coverage)
