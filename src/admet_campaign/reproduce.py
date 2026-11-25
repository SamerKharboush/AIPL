"""Exit test for PLAN.md Phase 4: reproduce a campaign from the lockfile.

A digest mismatch is a hard failure, never a tolerance question.  Seeds, split kind and
model version are provenance too: a record from a different run is not the same record.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from admet_campaign.runner import EndpointRecord


@dataclass(frozen=True)
class MetricDiff:
    """One metric's agreement check, including its CI bounds."""

    name: str
    value_a: float
    value_b: float
    ci_low_a: float
    ci_low_b: float
    ci_high_a: float
    ci_high_b: float
    max_abs_difference: float
    tolerance: float

    @property
    def within_tolerance(self) -> bool:
        return self.max_abs_difference <= self.tolerance


@dataclass(frozen=True)
class ReproducibilityDiff:
    """Structured diff of two records.  ``reproduced`` is false on any hard failure."""

    digest_match: bool
    seed_match: bool
    split_kind_match: bool
    model_version_match: bool
    endpoint_match: bool
    agreements: tuple[MetricDiff, ...]
    disagreements: tuple[MetricDiff, ...]
    missing_metrics: tuple[str, ...]
    hard_failures: tuple[str, ...]

    @property
    def reproduced(self) -> bool:
        return not (self.hard_failures or self.disagreements or self.missing_metrics)


def verify_reproducible(
    record_a: EndpointRecord,
    record_b: EndpointRecord,
    tolerance: float,
) -> ReproducibilityDiff:
    """Compare two gated records.  ``tolerance`` applies to metric values and CI bounds only.

    It never applies to the dataset digest, seed, split kind or model version.  Those are
    identity, not measurement noise.
    """
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError(f"tolerance must be finite and >= 0, got {tolerance!r}")

    digest_match = record_a.digest == record_b.digest
    seed_match = record_a.seed == record_b.seed
    split_kind_match = record_a.split_kind == record_b.split_kind
    model_version_match = record_a.model_version == record_b.model_version
    endpoint_match = record_a.endpoint_name == record_b.endpoint_name

    hard_failures: list[str] = []
    if not digest_match:
        hard_failures.append(
            f"dataset digest mismatch: {record_a.digest.algorithm}:{record_a.digest.hexdigest} "
            f"vs {record_b.digest.algorithm}:{record_b.digest.hexdigest}"
        )
    if not seed_match:
        hard_failures.append(f"seed mismatch: {record_a.seed} vs {record_b.seed}")
    if not split_kind_match:
        hard_failures.append(f"split kind mismatch: {record_a.split_kind} vs {record_b.split_kind}")
    if not model_version_match:
        hard_failures.append(
            f"model version mismatch: {record_a.model_version} vs {record_b.model_version}"
        )
    if not endpoint_match:
        hard_failures.append(
            f"endpoint mismatch: {record_a.endpoint_name} vs {record_b.endpoint_name}"
        )

    by_name_b = {metric.name: metric for metric in record_b.result.metrics}
    names_a = [metric.name for metric in record_a.result.metrics]
    names_b = [metric.name for metric in record_b.result.metrics]
    missing = tuple(
        name
        for name in [*names_a, *names_b]
        if name not in by_name_b or name not in {m.name for m in record_a.result.metrics}
    )
    hard_failures.extend(f"metric {name!r} missing from one record" for name in missing)

    agreements: list[MetricDiff] = []
    disagreements: list[MetricDiff] = []
    for metric in record_a.result.metrics:
        other = by_name_b.get(metric.name)
        if other is None:
            continue
        difference = max(
            abs(metric.value - other.value),
            abs(metric.ci_low - other.ci_low),
            abs(metric.ci_high - other.ci_high),
        )
        diff = MetricDiff(
            name=metric.name,
            value_a=metric.value,
            value_b=other.value,
            ci_low_a=metric.ci_low,
            ci_low_b=other.ci_low,
            ci_high_a=metric.ci_high,
            ci_high_b=other.ci_high,
            max_abs_difference=difference,
            tolerance=tolerance,
        )
        (agreements if diff.within_tolerance else disagreements).append(diff)

    return ReproducibilityDiff(
        digest_match=digest_match,
        seed_match=seed_match,
        split_kind_match=split_kind_match,
        model_version_match=model_version_match,
        endpoint_match=endpoint_match,
        agreements=tuple(agreements),
        disagreements=tuple(disagreements),
        missing_metrics=missing,
        hard_failures=tuple(hard_failures),
    )
