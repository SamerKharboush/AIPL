"""The campaign runner: standardize, split, audit, fit, predict, gate.

Nothing here computes a chemistry value or an endpoint metric.  Chemistry comes from
``chemops``; every number that leaves this module came through
``trustbioeval.gate.evaluate``.  The runner only wires those boundaries together and
records their provenance.

A gate refusal is an output, not a log line.  ``run_campaign`` records it and moves on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from admet_campaign.sources import CorpusRecord, DatasetSource
from admet_models.branch_b import LightGBMPredictor, require_lgbm_params
from admet_models.types import Endpoint, TaskType
from chemops.features import ecfp_counts, maplight_feature_union
from chemops.identity import structure_key
from chemops.scaffolds import bemis_murcko_scaffold
from chemops.splits import split_random, split_scaffold, split_temporal
from chemops.standardize import standardize
from chemops.types import SplitKind, _Accepted
from trustbioeval.audit import audit_split
from trustbioeval.gate import evaluate
from trustbioeval.metrics import MIN_SURVIVING_RESAMPLES
from trustbioeval.repair import repair_test_set
from trustbioeval.risk_coverage import confidence_from_uncertainty
from trustbioeval.types import (
    EvaluationResult,
    LeakageAuditError,
    LeakageFinding,
    LeakageReport,
    Severity,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray

    from admet_campaign.tracking import CampaignTracker
    from chemops.types import Split, StandardizedStructure
    from trustbioeval.types import DatasetDigest


@dataclass
class _AuditKey:
    """Mutable view of a Structure Key for trustbioeval's structural protocol."""

    full: str
    skeleton: str


@dataclass(frozen=True)
class RepairTrace:
    """What the runner did about leakage repair for one seed.

    ``status`` is one of ``not_needed``, ``repaired``, ``cap_refused`` or ``still_dirty``.
    ``removed_test_indices`` are the repair candidate's positions in the original test
    array; they are only applied when ``applied`` is true.
    """

    enabled: bool
    attempted: bool
    applied: bool
    status: str
    n_test_before: int
    n_test_after: int
    removed_test_indices: tuple[int, ...]
    removed_by_reason: Mapping[str, int]
    pre_repair_findings: tuple[LeakageFinding, ...]
    max_repair_fraction: float

    @property
    def fraction_removed(self) -> float:
        """Removed (or candidate) fraction of the test set, with no division by zero."""
        return len(self.removed_test_indices) / self.n_test_before if self.n_test_before else 0.0


class _LeakageRefusalError(LeakageAuditError):
    """A gate refusal carrying the repair assessment for that seed."""

    def __init__(self, message: str, *, repair: RepairTrace) -> None:
        super().__init__(message)
        self.repair = repair


@dataclass(frozen=True)
class CampaignConfig:
    """Explicit run configuration.  Seed, split kind and model version have no defaults.

    ``lgbm_params`` is equally required: real values come from nested CV, and no
    shipped config may supply a test-scale capacity silently.  ``seeds`` must
    contain at least three entries (ADR-0003).  Real runs keep the MapLight feature
    union and the audit's own ECFP4 counts; small synthetic tests may pass a cheaper
    ``feature_builder`` and fewer bootstrap resamples.
    """

    split_kind: SplitKind
    seeds: tuple[int, ...]
    model_version: str
    lgbm_params: Mapping[str, Any]
    feature_builder: Callable[[Sequence[StandardizedStructure]], NDArray[Any]] = (
        maplight_feature_union
    )
    n_bootstrap: int = 1000
    n_members: int = 5
    test_fraction: float = 0.2
    validation_fraction: float = 0.1
    calibration_fraction: float = 0.3
    fingerprint_bits: int = 512
    near_duplicate_threshold: float = 0.85
    repair_leakage: bool = False
    """Opt-in only.  Refusal stays the default protocol; repair must be disclosed."""
    max_repair_fraction: float = 0.10
    """A larger trim changes what population the test set represents, so it refuses."""

    def __post_init__(self) -> None:
        require_lgbm_params(self.lgbm_params)
        if len(self.seeds) < 3:
            raise ValueError(f"seeds must have >= 3 entries per ADR-0003, got {len(self.seeds)}")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be distinct; a repeated seed is not a second run")
        if not self.model_version.strip():
            raise ValueError("model_version must be a non-empty provenance label")
        # Held to the metrics module's own floor, not a laxer local one: a config that
        # accepts n_bootstrap=5 only fails after standardizing, splitting, auditing and
        # fitting, which is an expensive way to learn the value was never usable.
        if self.n_bootstrap < MIN_SURVIVING_RESAMPLES:
            raise ValueError(
                f"n_bootstrap must be >= {MIN_SURVIVING_RESAMPLES} to form a percentile CI, "
                f"got {self.n_bootstrap}"
            )
        if self.n_members < 2:
            raise ValueError(f"n_members must be >= 2 for an ensemble spread, got {self.n_members}")
        if not 0.0 <= self.max_repair_fraction <= 1.0:
            raise ValueError(
                f"max_repair_fraction must be in [0, 1], got {self.max_repair_fraction}"
            )


@dataclass(frozen=True)
class EndpointRecord:
    """One gated endpoint/seed result.  All provenance fields are mandatory and checked."""

    endpoint_name: str
    task: str
    split_kind: str
    seed: int
    model_version: str
    lgbm_params: Mapping[str, Any]
    digest: DatasetDigest
    branch_artifact_version: str
    result: EvaluationResult
    repair: RepairTrace | None = None

    def __post_init__(self) -> None:
        require_lgbm_params(self.lgbm_params)
        if self.result.digest != self.digest:
            raise ValueError("EndpointRecord digest differs from the gated result digest")
        if self.result.seed != self.seed:
            raise ValueError("EndpointRecord seed differs from the gated result seed")
        if self.result.split_kind != self.split_kind:
            raise ValueError("EndpointRecord split kind differs from the gated result")
        if self.result.model_version != self.model_version:
            raise ValueError("EndpointRecord model version differs from the gated result")
        if not self.result.metrics:
            raise ValueError("EndpointRecord cannot hold a result with no metrics")
        for metric in self.result.metrics:
            if metric.n_bootstrap < 1:
                raise ValueError(f"metric {metric.name!r} reports no bootstrap resamples")
            if not (
                math.isfinite(metric.value)
                and math.isfinite(metric.ci_low)
                and math.isfinite(metric.ci_high)
                and metric.ci_low <= metric.ci_high
            ):
                raise ValueError(f"metric {metric.name!r} has a non-finite or inverted CI")


@dataclass(frozen=True)
class RefusalRecord:
    """A gate refusal, kept as an output with its own provenance."""

    endpoint_name: str
    task: str
    split_kind: str
    seed: int
    model_version: str
    digest: DatasetDigest
    reason: str
    repair: RepairTrace | None = None

    def __post_init__(self) -> None:
        if not self.reason.strip():
            raise ValueError("a refusal record must state the reason")


@dataclass(frozen=True)
class UnavailableSource:
    """A registered source that cannot be fetched here, with the reason stated."""

    name: str
    reason: str


@dataclass(frozen=True)
class CampaignResult:
    """Gated records, refusals and unavailable sources — never a silent omission."""

    records: tuple[EndpointRecord, ...]
    refusals: tuple[RefusalRecord, ...]
    unavailable: tuple[UnavailableSource, ...]


@dataclass(frozen=True)
class SeedAggregate:
    """Mean and spread across seeds.  The best seed is never selected or reported."""

    metric_name: str
    mean: float
    spread: float
    std: float
    low: float
    high: float
    values: tuple[float, ...]


def _standardize_rows(
    rows: Sequence[Any],
) -> tuple[list[StandardizedStructure], list[str]]:
    structures: list[StandardizedStructure] = []
    rejections: list[str] = []
    for row in rows:
        result = standardize(row.smiles)
        if isinstance(result, _Accepted):
            structures.append(result.structure)
        else:
            rejections.append(f"{row.smiles!r}: {result.reason.value} ({result.message})")
    return structures, rejections


def _dates(rows: Sequence[Any]) -> list[str]:
    validated: list[str] = []
    for row in rows:
        if row.date is None:
            raise ValueError(
                f"temporal split requires an ISO date on every row; {row.smiles!r} has none"
            )
        validated.append(row.date)
    return validated


def _blocking_details(report: LeakageReport) -> str:
    """The findings that make a gate refuse, in the gate's own order."""
    order = (Severity.INFO, Severity.WARNING, Severity.CRITICAL)
    blocking = [
        finding
        for finding in report.findings
        if order.index(finding.severity) >= order.index(Severity.WARNING)
    ]
    return "; ".join(f"[{f.severity.value}] {f.message}" for f in blocking)


def _make_split(
    structures: Sequence[StandardizedStructure],
    rows: Sequence[Any],
    *,
    config: CampaignConfig,
    seed: int,
) -> Split:
    shared: dict[str, Any] = {
        "seed": seed,
        "test_fraction": config.test_fraction,
        "validation_fraction": config.validation_fraction,
        "calibration_fraction": config.calibration_fraction,
    }
    if config.split_kind is SplitKind.RANDOM:
        return split_random(structures, **shared)
    if config.split_kind is SplitKind.SCAFFOLD:
        return split_scaffold(structures, **shared)
    if config.split_kind is SplitKind.TEMPORAL:
        return split_temporal(structures, _dates(rows), **shared)
    raise ValueError(f"unsupported split kind: {config.split_kind!r}")


def run_endpoint(
    corpus: CorpusRecord,
    *,
    config: CampaignConfig,
    seed: int,
    tracker: CampaignTracker | None = None,
) -> EndpointRecord:
    """Run one endpoint for one seed through the whole audited path.

    Raises ``LeakageAuditError`` (from the gate) on a dirty split.  The caller decides
    whether to record that refusal; this function never turns a refusal into a result.
    ``tracker`` is injected at this boundary so the numeric packages stay free of MLflow.
    """
    structures, rejections = _standardize_rows(corpus.rows)
    if rejections:
        raise ValueError(
            f"{corpus.endpoint_name}: {len(rejections)} SMILES rejected by chemops; "
            f"first few: {rejections[:5]}"
        )

    raw_labels: NDArray[Any] = np.asarray([row.label for row in corpus.rows], dtype=np.float64)
    if corpus.task_type is TaskType.BINARY:
        labels: NDArray[Any] = raw_labels.astype(int)
        task = "binary"
        primary_metric = "auroc"
    elif corpus.task_type is TaskType.REGRESSION:
        labels = raw_labels
        task = "regression"
        primary_metric = "mae"
    else:
        raise ValueError(f"unsupported task type: {corpus.task_type!r}")

    features = np.asarray(config.feature_builder(structures), dtype=np.float64)
    if features.ndim != 2 or features.shape[0] != len(structures):
        raise ValueError("feature_builder must return one finite row per structure")

    split = _make_split(structures, corpus.rows, config=config, seed=seed)
    train_idx = list(split.train)
    calibration_idx = list(split.calibration or [])
    test_idx = list(split.test)
    if not train_idx or not calibration_idx or not test_idx:
        raise ValueError("split has an empty train, calibration or test set")

    keys = [structure_key(structure) for structure in structures]
    train_keys = [_AuditKey(keys[i].full, keys[i].skeleton) for i in train_idx]
    fingerprints = ecfp_counts(structures, n_bits=config.fingerprint_bits)
    scaffolds = [bemis_murcko_scaffold(structure) for structure in structures]
    dates = _dates(corpus.rows) if config.split_kind is SplitKind.TEMPORAL else None
    audit_inputs: dict[str, Any] = {
        "train_fingerprints": fingerprints[train_idx],
        "test_fingerprints": fingerprints[test_idx],
        "near_duplicate_threshold": config.near_duplicate_threshold,
        "scaffold_smiles_train": [scaffolds[i] for i in train_idx],
        "scaffold_smiles_test": [scaffolds[i] for i in test_idx],
    }
    if dates is not None:
        audit_inputs["train_dates"] = [dates[i] for i in train_idx]
        audit_inputs["test_dates"] = [dates[i] for i in test_idx]
    leakage_report = audit_split(
        train_keys,
        [_AuditKey(keys[i].full, keys[i].skeleton) for i in test_idx],
        **audit_inputs,
    )

    repair = RepairTrace(
        enabled=config.repair_leakage,
        attempted=False,
        applied=False,
        status="not_needed",
        n_test_before=len(test_idx),
        n_test_after=len(test_idx),
        removed_test_indices=(),
        removed_by_reason={"near_duplicate": 0, "scaffold_shared": 0},
        pre_repair_findings=(),
        max_repair_fraction=config.max_repair_fraction,
    )
    if config.repair_leakage and not leakage_report.is_clean(Severity.WARNING):
        outcome = repair_test_set(
            train_fingerprints=fingerprints[train_idx],
            test_fingerprints=fingerprints[test_idx],
            train_scaffolds=[scaffolds[i] for i in train_idx],
            test_scaffolds=[scaffolds[i] for i in test_idx],
            near_duplicate_threshold=config.near_duplicate_threshold,
            repair_scaffolds=True,
        )
        pre_findings = tuple(leakage_report.findings)
        within_cap = outcome.n_test_after >= outcome.n_test_before * (
            1.0 - config.max_repair_fraction
        )
        repair = RepairTrace(
            enabled=True,
            attempted=True,
            applied=within_cap,
            status="repaired" if within_cap else "cap_refused",
            n_test_before=outcome.n_test_before,
            n_test_after=outcome.n_test_after if within_cap else outcome.n_test_before,
            removed_test_indices=outcome.removed_test_indices,
            removed_by_reason=outcome.removed_by_reason,
            pre_repair_findings=pre_findings,
            max_repair_fraction=config.max_repair_fraction,
        )
        if not within_cap:
            fraction = len(outcome.removed_test_indices) / outcome.n_test_before
            raise _LeakageRefusalError(
                f"Leakage repair refused: removing {len(outcome.removed_test_indices)}/"
                f"{outcome.n_test_before} test rows ({fraction:.2%}) exceeds "
                f"max_repair_fraction {config.max_repair_fraction:.2%}. "
                f"Pre-repair findings: {_blocking_details(leakage_report)}",
                repair=repair,
            )

        if outcome.removed_test_indices:
            removed = set(outcome.removed_test_indices)
            test_idx = [i for position, i in enumerate(test_idx) if position not in removed]
            split = replace(split, test=tuple(test_idx))
            audit_inputs["test_fingerprints"] = fingerprints[test_idx]
            audit_inputs["scaffold_smiles_test"] = [scaffolds[i] for i in test_idx]
            if dates is not None:
                audit_inputs["test_dates"] = [dates[i] for i in test_idx]
            leakage_report = audit_split(
                train_keys,
                [_AuditKey(keys[i].full, keys[i].skeleton) for i in test_idx],
                **audit_inputs,
            )

        if not leakage_report.is_clean(Severity.WARNING):
            repair = replace(repair, status="still_dirty", n_test_after=len(test_idx))
            raise _LeakageRefusalError(
                "Split still has leakage findings at or above warning after repair: "
                f"{_blocking_details(leakage_report)}",
                repair=repair,
            )

    endpoint = Endpoint(
        name=corpus.endpoint_name,
        task_type=corpus.task_type,
        unit="",
        primary_metric=primary_metric,
    )
    model = LightGBMPredictor(
        endpoint,
        seed=seed,
        n_members=config.n_members,
        lgbm_params=config.lgbm_params,
    )
    model.fit(
        features[train_idx],
        labels[train_idx],
        calibration_features=features[calibration_idx],
        calibration_labels=labels[calibration_idx],
    )
    predictions = model.predict_with_uncertainty(features[test_idx])
    point: NDArray[Any] = np.asarray([p.value for p in predictions], dtype=np.float64)
    # The gate's risk-coverage curve ranks by confidence descending, so the ensemble's
    # uncertainty has to be inverted first.  Passing the raw uncertainty here reported
    # the error over the model's *least* confident rows as its error at coverage.
    confidence: NDArray[Any] = confidence_from_uncertainty(
        np.asarray([p.uncertainty for p in predictions], dtype=np.float64)
    )

    gate_inputs: dict[str, Any] = {"confidences": confidence}
    if corpus.task_type is TaskType.BINARY:
        sets: list[set[int]] = []
        for prediction in predictions:
            if prediction.conformal_set is None:
                raise ValueError("binary prediction has no conformal set; refusing to evaluate")
            sets.append(set(prediction.conformal_set))
        gate_inputs["conformal_sets"] = sets
        gate_inputs["conformal_groups"] = labels[test_idx]
    else:
        intervals = []
        for prediction in predictions:
            if prediction.conformal_interval is None:
                raise ValueError("regression prediction has no conformal interval; refusing")
            intervals.append(prediction.conformal_interval)
        gate_inputs["lower"] = np.asarray([interval[0] for interval in intervals], dtype=np.float64)
        gate_inputs["upper"] = np.asarray([interval[1] for interval in intervals], dtype=np.float64)

    try:
        result = evaluate(
            predictions=point,
            labels=labels[test_idx],
            split=split,
            leakage_report=leakage_report,
            digest=corpus.digest,
            split_kind=config.split_kind.value,
            seed=seed,
            model_version=config.model_version,
            task=task,
            n_bootstrap=config.n_bootstrap,
            **gate_inputs,
        )
    except LeakageAuditError as exc:
        raise _LeakageRefusalError(str(exc), repair=repair) from exc
    record = EndpointRecord(
        endpoint_name=corpus.endpoint_name,
        task=task,
        split_kind=config.split_kind.value,
        seed=seed,
        model_version=config.model_version,
        lgbm_params=config.lgbm_params,
        digest=corpus.digest,
        branch_artifact_version=model.model_version,
        result=result,
        repair=repair,
    )
    if tracker is not None:
        tracker.record(record, config=config)
    return record


def run_campaign(
    sources: Sequence[DatasetSource],
    *,
    config: CampaignConfig,
    tracker: CampaignTracker | None = None,
) -> CampaignResult:
    """Run every available source for every seed.  A refusal is reported, never dropped.

    A caller that wants MLflow provenance passes :class:`MLflowCampaignTracker` here;
    the campaign's own result never depends on tracking being available.
    """
    records: list[EndpointRecord] = []
    refusals: list[RefusalRecord] = []
    unavailable: list[UnavailableSource] = []

    for source in sources:
        if not source.is_available():
            unavailable.append(
                UnavailableSource(name=source.name, reason=source.unavailable_reason())
            )
            continue
        corpus = source.fetch()
        for seed in config.seeds:
            try:
                records.append(run_endpoint(corpus, config=config, seed=seed, tracker=tracker))
            except LeakageAuditError as exc:
                refusal = RefusalRecord(
                    endpoint_name=corpus.endpoint_name,
                    task=corpus.task_type.value,
                    split_kind=config.split_kind.value,
                    seed=seed,
                    model_version=config.model_version,
                    digest=corpus.digest,
                    reason=str(exc),
                    repair=exc.repair if isinstance(exc, _LeakageRefusalError) else None,
                )
                refusals.append(refusal)
                if tracker is not None:
                    tracker.refusal(refusal, config=config)
    return CampaignResult(
        records=tuple(records),
        refusals=tuple(refusals),
        unavailable=tuple(unavailable),
    )


def aggregate_seeds(records: Sequence[EndpointRecord]) -> tuple[SeedAggregate, ...]:
    """Mean and spread per metric across seeds, in first-seen metric order.

    Summary statistics over already-gated values are not endpoint metrics; no metric is
    computed here.  ``spread`` is the observed range and ``std`` the population standard
    deviation.  There is deliberately no function that selects a winning seed.
    """
    if not records:
        return ()
    first = records[0]
    if any(
        (r.endpoint_name, r.split_kind, r.digest.hexdigest)
        != (
            first.endpoint_name,
            first.split_kind,
            first.digest.hexdigest,
        )
        for r in records
    ):
        raise ValueError("aggregate_seeds needs records from one endpoint, split and digest")
    names = [metric.name for metric in first.result.metrics]
    if any([m.name for m in r.result.metrics] != names for r in records):
        raise ValueError("records do not report the same metrics; refusing to average them")

    out: list[SeedAggregate] = []
    for name in names:
        values = tuple(
            next(m.value for m in record.result.metrics if m.name == name) for record in records
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"metric {name!r} has a non-finite value across seeds")
        out.append(
            SeedAggregate(
                metric_name=name,
                mean=float(np.mean(values)),
                spread=float(max(values) - min(values)),
                std=float(np.std(values)),
                low=float(min(values)),
                high=float(max(values)),
                values=values,
            )
        )
    return tuple(out)
