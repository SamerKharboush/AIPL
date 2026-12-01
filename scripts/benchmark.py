"""Run the benchmark campaign for one endpoint on one split kind.

    uv run python -m scripts.benchmark --endpoint ames_mutagenicity --split scaffold

One endpoint per process, deliberately: the MapLight feature union is 4825 columns, so a
20,000-structure corpus needs most of a gigabyte, and running the campaign in-process for
every endpoint in turn would hold all of them at once. A process per endpoint also makes
the campaign restartable -- a run that dies on endpoint nine does not cost the first
eight -- and each result file stands alone.

What this script does and does not decide
-----------------------------------------
It chooses hyperparameters, because ``admet_models.branch_b.require_lgbm_params``
refuses to let a capacity be defaulted silently. Selection runs through
``trustbioeval.nested_cv.NestedCVRunner`` on the training portion only: the test rows of
the split are passed as ``test_mask`` and are invisible to selection, so the reported
score is not the score of a configuration chosen with knowledge of the test set.

It decides nothing else. Every number written out came back from
``trustbioeval.gate.evaluate`` by way of ``admet_campaign.runner``, and a gate refusal is
recorded as a refusal rather than retried on a looser setting. The opt-in
``--repair-leakage`` flag removes leaking test rows only, re-audits, and records what was
removed; without it, a dirty split is still refused.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np

from admet_campaign.runner import CampaignConfig, aggregate_seeds, run_campaign
from admet_campaign.sources import LocalCsvSource
from admet_models.types import TaskType
from chemops.features import ecfp_counts, maplight_feature_union
from chemops.splits import split_scaffold, split_temporal
from chemops.standardize import standardize
from chemops.types import SplitKind, _Accepted
from trustbioeval.nested_cv import NestedCVRunner

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from admet_campaign.runner import CampaignResult, RepairTrace
    from chemops.types import StandardizedStructure
    from trustbioeval.types import LeakageFinding

MANIFEST = Path("docs") / "benchmark" / "curation_manifest.json"
RESULTS_DIR = Path("docs") / "benchmark" / "results"
CACHE_DIR = Path(".scratch") / "benchmark-cache"

SEEDS: tuple[int, ...] = (11, 23, 37)
"""Three seeds, the floor ADR-0003 sets. Recorded with every number."""

MODEL_VERSION = "branch_b-lightgbm-maplight-v1"
FeatureSet = Literal["maplight", "ecfp"]

TEST_FRACTION = 0.2
CALIBRATION_FRACTION = 0.3
"""Conformal calibration gets 30% of every corpus.

This is the price of non-negotiable 2. A leaderboard entry spends that 30% on training;
this platform spends it on a calibrated conformal set or interval for every prediction.
The trade is deliberate and it costs accuracy, so it is named here rather than buried in
a default.
"""

VALIDATION_FRACTION = 0.0
"""No validation block, because nothing in the campaign path reads one.

``CampaignConfig`` defaults this to 0.1, but ``admet_campaign.runner.run_endpoint`` uses
only ``split.train``, ``split.calibration`` and ``split.test`` -- ``split.validation`` is
never read, and hyperparameter selection happens through nested CV on the training pool
instead. Leaving the default in place would quietly withhold a tenth of every corpus
from training in exchange for nothing. Setting it to zero is not a loosening of the
protocol: the rows move into train, and the test and calibration blocks keep their
sizes.
"""

# Candidate capacities for nested CV.  Deliberately small: selection costs
# len(grid) x 5 folds x 3 seeds fits per endpoint, and a wider grid buys less than it
# costs here.  learning_rate moves with n_estimators so the pairs are comparable.
HYPERPARAMETER_GRID: tuple[dict[str, Any], ...] = (
    {"n_estimators": 200, "num_leaves": 31, "learning_rate": 0.1},
    {"n_estimators": 600, "num_leaves": 31, "learning_rate": 0.05},
    {"n_estimators": 600, "num_leaves": 63, "learning_rate": 0.05},
    {"n_estimators": 1200, "num_leaves": 63, "learning_rate": 0.02},
)

# Threading that does not cost reproducibility.
#
# The shipped LightGBMPredictor defaults to n_jobs=1, which is trivially reproducible
# and leaves most of a many-core machine idle.  Turning threads on with
# deterministic=True and force_row_wise=True was checked rather than assumed: on
# bbb_penetration the threaded ensemble's predictions are bit-identical both across
# repeated threaded runs and against the single-threaded path (max absolute difference
# exactly 0).  So this buys wall-clock time and changes no number.  It is recorded in
# every result's lgbm_params, so a re-run gets the same answer from the same provenance.
_THREADING: dict[str, Any] = {
    "n_jobs": -1,
    "deterministic": True,
    "force_row_wise": True,
}
_SELECTION_THREADING = _THREADING


@dataclass(frozen=True)
class EndpointSpec:
    """The manifest entry for one curated endpoint."""

    name: str
    csv: Path
    task_type: TaskType
    digest: str
    has_dates: bool
    unit: str
    benchmark_note: str

    @classmethod
    def from_manifest(cls, name: str, manifest_path: Path) -> EndpointSpec:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest["endpoints"]:
            if entry["endpoint"] == name:
                return cls(
                    name=name,
                    csv=Path(entry["csv"]),
                    task_type=(
                        TaskType.BINARY if entry["task"] == "binary" else TaskType.REGRESSION
                    ),
                    digest=entry["dataset_digest"],
                    has_dates=bool(entry["dates_present"]),
                    unit=entry["unit"],
                    benchmark_note=entry.get("benchmark_note", ""),
                )
        available = sorted(e["endpoint"] for e in manifest["endpoints"])
        raise SystemExit(f"endpoint {name!r} is not in {manifest_path}; have: {available}")


def _structures(rows: Sequence[Any]) -> list[StandardizedStructure]:
    """Standardize the curated rows, refusing to proceed if any is rejected.

    The curated CSV already holds standardized SMILES, so a rejection here would mean
    standardization is not idempotent on this corpus -- which would make the split and
    the digest describe different molecule sets.  That is worth stopping for.
    """
    out: list[StandardizedStructure] = []
    rejected: list[str] = []
    for row in rows:
        result = standardize(row.smiles)
        if isinstance(result, _Accepted):
            out.append(result.structure)
        else:
            rejected.append(f"{row.smiles!r}: {result.message}")
    if rejected:
        raise SystemExit(
            f"{len(rejected)} curated SMILES failed to re-standardize; first few: {rejected[:3]}"
        )
    return out


def _features(
    name: str,
    digest: str,
    structures: Sequence[StandardizedStructure],
    *,
    feature_set: FeatureSet = "maplight",
) -> NDArray[Any]:
    """Build and cache the selected feature set without sharing incompatible matrices.

    Cached as float32 to halve the file; the campaign casts to float64 on read, exactly
    as it would without a cache.  The digest is in the filename, so a recurated corpus
    can never be scored against a stale matrix.
    """
    if feature_set not in ("maplight", "ecfp"):
        raise ValueError(f"unsupported feature set: {feature_set!r}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    feature_suffix = "" if feature_set == "maplight" else f".{feature_set}"
    path = CACHE_DIR / f"{name}{feature_suffix}.{digest[:12]}.npy"
    if path.is_file():
        # Memory-mapped, so the float32 matrix is not resident alongside the float64
        # copy the campaign builds from it.  On the largest corpus that is ~400 MB of
        # resident memory that stays in reclaimable page cache instead, which is the
        # difference between finishing and being killed on a loaded machine.
        cached: NDArray[Any] = np.load(path, mmap_mode="r")
        expected_width = 512 if feature_set == "ecfp" else None
        if (
            cached.ndim == 2
            and cached.shape[0] == len(structures)
            and (expected_width is None or cached.shape[1] == expected_width)
        ):
            return cached
        del cached
        path.unlink()
    started = time.monotonic()
    built = (
        maplight_feature_union(structures)
        if feature_set == "maplight"
        else ecfp_counts(structures, n_bits=512)
    )
    matrix = np.asarray(built, dtype=np.float32)
    print(f"  featurized {matrix.shape} in {time.monotonic() - started:.0f}s")
    np.save(path, matrix)
    # Drop the in-RAM copy and come back through the same mmap as a cache hit, so the
    # first run and a resumed run have identical memory behaviour.
    del matrix
    mapped: NDArray[Any] = np.load(path, mmap_mode="r")
    return mapped


def result_path(
    endpoint: str,
    split_name: str,
    *,
    feature_set: FeatureSet = "maplight",
    repair_leakage: bool = False,
) -> Path:
    """Keep ablation and repaired outputs separate from the default audited results."""
    feature_suffix = "" if feature_set == "maplight" else f".{feature_set}"
    repair_suffix = ".repair" if repair_leakage else ""
    return RESULTS_DIR / f"{endpoint}.{split_name}{feature_suffix}{repair_suffix}.json"


def _dates_or_fail(spec: Any, rows: Sequence[Any]) -> list[str] | None:
    """Return one date per row for a dated endpoint, or refuse.

    ``split_temporal`` pairs dates with structures by position, so a missing date can
    neither be dropped (that shifts every later row onto the wrong date) nor passed
    through as ``None``.  A dated corpus with a hole in it is a curation bug, and the
    campaign stops rather than ordering the split on a guess.
    """
    if not spec.has_dates:
        return None
    missing = [index for index, row in enumerate(rows) if not row.date]
    if missing:
        raise SystemExit(
            f"{spec.name}: {len(missing)} row(s) carry no date but the endpoint is "
            f"scored on a temporal split (first at index {missing[0]})"
        )
    return [str(row.date) for row in rows]


def _deterministic_split(
    structures: Sequence[StandardizedStructure],
    dates: Sequence[str] | None,
    kind: SplitKind,
    config_seed: int,
) -> Any:
    """Build the split used to mask the test rows away from selection.

    Both the scaffold and the temporal split are deterministic given the corpus: the
    scaffold assignment is driven by group size and the temporal one by date order, and
    neither consumes the seed (it is recorded for provenance only).  So one split
    defines the same test rows for every seed, and masking those rows once is enough to
    keep selection clear of the test set for the whole campaign.
    """
    shared: dict[str, Any] = {
        "seed": config_seed,
        "test_fraction": TEST_FRACTION,
        "validation_fraction": VALIDATION_FRACTION,
        "calibration_fraction": CALIBRATION_FRACTION,
    }
    if kind is SplitKind.SCAFFOLD:
        return split_scaffold(structures, **shared)
    if dates is None:
        raise SystemExit("temporal split requested but the corpus carries no dates")
    return split_temporal(structures, list(dates), **shared)


def _make_estimator(task_type: TaskType) -> Any:
    """Build the per-configuration estimator used for selection only.

    A single LightGBM model, not the five-member ensemble the campaign fits: selection
    only has to rank configurations, and fitting five members per fold would multiply
    the cost of selection by five without changing the ranking.
    """
    from lightgbm import LGBMClassifier, LGBMRegressor

    def build(configuration: dict[str, Any]) -> Any:
        params = {"verbose": -1, **_SELECTION_THREADING, **configuration}
        if task_type is TaskType.BINARY:
            model = LGBMClassifier(random_state=0, **params)

            class _ProbaWrapper:
                """Score binary candidates on probability, not on the 0/1 decision."""

                def fit(self, features: NDArray[Any], labels: NDArray[Any]) -> None:
                    model.fit(features, labels)

                def predict(self, features: NDArray[Any]) -> NDArray[Any]:
                    proba: NDArray[Any] = model.predict_proba(features)[:, 1]
                    return proba

            return _ProbaWrapper()
        return LGBMRegressor(random_state=0, **params)

    return build


def _selection_score(task_type: TaskType) -> Any:
    """Higher-is-better score for selection: AUROC for binary, negative MAE otherwise."""
    from sklearn.metrics import roc_auc_score

    def score(labels: NDArray[Any], predictions: NDArray[Any]) -> float:
        if task_type is TaskType.BINARY:
            if len({int(v) for v in np.asarray(labels).tolist()}) < 2:
                return float("nan")
            return float(roc_auc_score(labels, predictions))
        return -float(np.mean(np.abs(np.asarray(predictions) - np.asarray(labels))))

    return score


def select_hyperparameters(
    spec: EndpointSpec,
    features: NDArray[Any],
    labels: NDArray[Any],
    held_out: NDArray[Any],
    max_rows: int,
    *,
    feature_set: FeatureSet = "maplight",
) -> dict[str, Any]:
    """Pick a capacity by nested CV, cached per endpoint across every split kind.

    Two things make this stricter than passing a ``test_mask``:

    * **The held-out rows are never in the array.** ``held_out`` marks the test rows of
      every split kind this endpoint will be scored on, and those rows are removed
      before the runner is called. Selection cannot see a test row because no test row
      is passed to it -- a structural guarantee rather than a masking convention.
    * **One selection per endpoint, not per split.** Selecting separately per split kind
      would let the scaffold run and the temporal run disagree about capacity, and the
      difference between the two numbers would then confound split difficulty with a
      hyperparameter change.

    The selection pool is capped at ``max_rows``, drawn with a fixed seed. Candidate
    rankings here sit within a thousandth of each other well before the pool is
    exhausted, so spending hours of fitting to rank them on every available row buys
    nothing; the cap is recorded in the cache file so the choice is auditable.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    feature_suffix = "" if feature_set == "maplight" else f".{feature_set}"
    path = CACHE_DIR / f"hparams.{spec.name}{feature_suffix}.{spec.digest[:12]}.json"
    if path.is_file():
        chosen: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))["selected"]
        print(f"  hyperparameters (cached): {chosen}")
        return chosen

    pool = np.nonzero(~held_out)[0]
    if pool.size > max_rows:
        pool = np.random.default_rng(SEEDS[0]).choice(pool, size=max_rows, replace=False)
        pool.sort()
    print(f"  selecting on {pool.size} rows ({int(held_out.sum())} test rows removed, not masked)")

    runner = NestedCVRunner(n_inner_folds=5, seeds=list(SEEDS))
    started = time.monotonic()
    result = runner.run(
        features[pool].astype(np.float64),
        labels[pool],
        list(HYPERPARAMETER_GRID),
        make_estimator=_make_estimator(spec.task_type),
        score=_selection_score(spec.task_type),
        test_mask=None,
    )
    elapsed = time.monotonic() - started
    selected = dict(result.selected)
    print(f"  selected {selected} in {elapsed:.0f}s")
    path.write_text(
        json.dumps(
            {
                "endpoint": spec.name,
                "dataset_digest": spec.digest,
                "feature_set": feature_set,
                "selected": selected,
                "grid": list(HYPERPARAMETER_GRID),
                "mean_inner_score_by_config": {
                    key: round(float(np.mean(values)), 5)
                    for key, values in result.config_scores.items()
                },
                "selection_metric": "auroc" if spec.task_type is TaskType.BINARY else "neg_mae",
                "n_inner_folds": result.n_inner_folds,
                "seeds": list(result.seeds),
                "test_rows_removed_before_selection": int(held_out.sum()),
                "selection_pool_rows": int(pool.size),
                "selection_pool_cap": max_rows,
                "selection_seconds": round(elapsed, 1),
                "note": (
                    "The test rows of every split kind this endpoint is scored on were "
                    "removed from the array before selection ran, so no inner fold "
                    "could contain one. Selection is shared across split kinds so that "
                    "a scaffold-vs-temporal difference is a split difference only."
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return selected


def _metric_json(metric: Any) -> dict[str, Any]:
    return {
        "name": metric.name,
        "value": metric.value,
        "ci_low": metric.ci_low,
        "ci_high": metric.ci_high,
        "n_bootstrap": metric.n_bootstrap,
        "n_degenerate": metric.n_degenerate,
    }


def _finding_json(finding: LeakageFinding) -> dict[str, Any]:
    return {
        "kind": finding.kind,
        "severity": finding.severity.value,
        "message": finding.message,
        "count": finding.count,
    }


class _CarriesRepair(Protocol):
    """The part of a record or a refusal that repair provenance is read from.

    ``EndpointRecord`` and ``RefusalRecord`` share no base class, so iterating over both
    at once widens to ``object``.  Read-only properties match a frozen dataclass field.
    """

    @property
    def seed(self) -> int: ...

    @property
    def repair(self) -> RepairTrace | None: ...


def _scored_test_rows(campaign: CampaignResult, split_test_rows: int) -> int:
    """How many test molecules the reported metrics actually describe.

    Without repair this is the split's own test count.  With repair it is smaller, and
    reporting the pre-repair count here would state a denominator the metrics were not
    computed on.  Every seed shares one split, so the applied counts agree; the smallest
    is taken rather than assumed, so a future per-seed repair cannot overstate it.
    """
    applied = [
        record.repair.n_test_after
        for record in campaign.records
        if record.repair is not None and record.repair.applied
    ]
    return min(applied) if applied else split_test_rows


def _repair_json(
    campaign: CampaignResult, *, enabled: bool, max_repair_fraction: float
) -> dict[str, Any]:
    """Serialize repair provenance for every seed, records and refusals alike."""
    per_seed: list[dict[str, Any]] = []
    entries: tuple[_CarriesRepair, ...] = (*campaign.records, *campaign.refusals)
    for entry in entries:
        trace = entry.repair
        if trace is None:
            continue
        per_seed.append(
            {
                "seed": entry.seed,
                "enabled": trace.enabled,
                "attempted": trace.attempted,
                "applied": trace.applied,
                "status": trace.status,
                "removed_test_rows": len(trace.removed_test_indices) if trace.applied else 0,
                "candidate_removed_test_rows": len(trace.removed_test_indices),
                "removed_test_indices": list(trace.removed_test_indices),
                "removed_by_reason": dict(trace.removed_by_reason),
                "n_test_before": trace.n_test_before,
                "n_test_after": trace.n_test_after,
                "fraction_removed": trace.fraction_removed,
                "pre_repair_findings": [_finding_json(f) for f in trace.pre_repair_findings],
            }
        )
    per_seed.sort(key=lambda entry: entry["seed"])
    return {
        "enabled": bool(enabled),
        "max_repair_fraction": float(max_repair_fraction),
        "per_seed": per_seed,
    }


def run(
    endpoint: str,
    split_name: str,
    *,
    n_bootstrap: int,
    track: bool,
    max_selection_rows: int,
    repair_leakage: bool,
    feature_set: FeatureSet = "maplight",
) -> int:
    spec = EndpointSpec.from_manifest(endpoint, MANIFEST)
    kind = SplitKind.SCAFFOLD if split_name == "scaffold" else SplitKind.TEMPORAL
    if kind is SplitKind.TEMPORAL and not spec.has_dates:
        raise SystemExit(f"{endpoint} carries no dates; a temporal split is not defined for it")

    print(f"== {endpoint} / {split_name}")
    source = LocalCsvSource(
        spec.csv,
        endpoint_name=spec.name,
        task_type=spec.task_type,
        smiles_column="smiles",
        label_column="label",
        date_column="date" if spec.has_dates else None,
        expected_digest=spec.digest,
    )
    corpus = source.fetch()
    print(f"  corpus {len(corpus.rows)} rows, digest {corpus.digest.hexdigest[:12]}")

    structures = _structures(corpus.rows)
    features = _features(spec.name, spec.digest, structures, feature_set=feature_set)
    labels: NDArray[Any] = np.asarray([row.label for row in corpus.rows], dtype=np.float64)
    if spec.task_type is TaskType.BINARY:
        labels = labels.astype(int)

    dates = _dates_or_fail(spec, corpus.rows)
    split = _deterministic_split(structures, dates, kind, SEEDS[0])
    test_mask: NDArray[np.bool_] = np.zeros(len(structures), dtype=bool)
    test_mask[list(split.test)] = True
    print(
        f"  split train={len(split.train)} val={len(split.validation)} "
        f"cal={len(split.calibration or [])} test={int(test_mask.sum())}"
    )

    # Hold out the test rows of *every* split kind this endpoint will be scored on, not
    # just the one being run now.  Selection is cached and shared across split kinds, so
    # a row that is a test row for the temporal run must be withheld during the scaffold
    # run's selection too -- otherwise the later temporal number would rest on a
    # capacity chosen with its own test rows in view.
    held_out = test_mask.copy()
    kinds_scored = [SplitKind.SCAFFOLD] + ([SplitKind.TEMPORAL] if spec.has_dates else [])
    for other in kinds_scored:
        if other is kind:
            continue
        other_split = _deterministic_split(structures, dates, other, SEEDS[0])
        held_out[list(other_split.test)] = True

    selected = select_hyperparameters(
        spec,
        features,
        labels,
        held_out,
        max_selection_rows,
        feature_set=feature_set,
    )

    # The campaign casts to float64, so hold only that copy from here on.  On the
    # largest corpora the float32 cache is several hundred megabytes and keeping both
    # alive is the difference between fitting and swapping.
    cached_features = np.asarray(features, dtype=np.float64)
    del features

    def feature_builder(given: Sequence[StandardizedStructure]) -> NDArray[Any]:
        if len(given) != cached_features.shape[0]:
            raise ValueError(
                f"feature cache holds {cached_features.shape[0]} rows but the campaign "
                f"passed {len(given)} structures"
            )
        return cached_features

    # What the models were actually fitted with, threading included, so the recorded
    # provenance is the thing a re-run would need rather than a tidied subset of it.
    effective_params = {**selected, **_THREADING}
    model_version = (
        MODEL_VERSION if feature_set == "maplight" else f"branch_b-lightgbm-{feature_set}-v1"
    )

    config = CampaignConfig(
        split_kind=kind,
        seeds=SEEDS,
        model_version=model_version,
        lgbm_params=effective_params,
        feature_builder=feature_builder,
        n_bootstrap=n_bootstrap,
        n_members=5,
        test_fraction=TEST_FRACTION,
        validation_fraction=VALIDATION_FRACTION,
        calibration_fraction=CALIBRATION_FRACTION,
        repair_leakage=repair_leakage,
    )

    tracker = None
    if track:
        from admet_campaign.tracking import MLflowCampaignTracker

        tracker = MLflowCampaignTracker()

    started = time.monotonic()
    campaign = run_campaign([source], config=config, tracker=tracker)
    elapsed = time.monotonic() - started
    print(
        f"  campaign {len(campaign.records)} record(s), "
        f"{len(campaign.refusals)} refusal(s) in {elapsed:.0f}s"
    )

    aggregates = aggregate_seeds(list(campaign.records)) if campaign.records else ()
    for aggregate in aggregates:
        print(
            f"    {aggregate.metric_name:<34} mean={aggregate.mean:.4f} "
            f"spread={aggregate.spread:.4f}"
        )

    payload: dict[str, Any] = {
        "endpoint": spec.name,
        "unit": spec.unit,
        "task": spec.task_type.value,
        "split_kind": split_name,
        "dataset_digest": spec.digest,
        "n_rows": len(corpus.rows),
        "n_test_rows": _scored_test_rows(campaign, int(test_mask.sum())),
        "n_test_rows_before_repair": int(test_mask.sum()),
        "repair": _repair_json(
            campaign, enabled=repair_leakage, max_repair_fraction=config.max_repair_fraction
        ),
        "seeds": list(SEEDS),
        "model_version": model_version,
        "feature_set": feature_set,
        "lgbm_params": effective_params,
        "capacity_selected_by_nested_cv": selected,
        "n_bootstrap": n_bootstrap,
        "n_members": 5,
        "benchmark_note": spec.benchmark_note,
        "campaign_seconds": round(elapsed, 1),
        "records": [
            {
                "seed": record.seed,
                "branch_artifact_version": record.branch_artifact_version,
                "metrics": [_metric_json(metric) for metric in record.result.metrics],
                "leakage_findings": [
                    _finding_json(finding) for finding in record.result.leakage_report.findings
                ],
                "checks_run": list(record.result.leakage_report.checks_run),
            }
            for record in campaign.records
        ],
        "refusals": [
            {"seed": refusal.seed, "reason": refusal.reason} for refusal in campaign.refusals
        ],
        "across_seeds": [
            {
                "metric": aggregate.metric_name,
                "mean": aggregate.mean,
                "std": aggregate.std,
                "spread": aggregate.spread,
                "low": aggregate.low,
                "high": aggregate.high,
                "values": list(aggregate.values),
            }
            for aggregate in aggregates
        ],
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = result_path(
        spec.name,
        split_name,
        feature_set=feature_set,
        repair_leakage=repair_leakage,
    )
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"  wrote {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--split", choices=("scaffold", "temporal"), default="scaffold")
    parser.add_argument(
        "--feature-set",
        choices=("maplight", "ecfp"),
        default="maplight",
        help="model features; ECFP ablations are isolated from the default MapLight results",
    )
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument(
        "--max-selection-rows",
        type=int,
        default=4000,
        help="cap the nested-CV selection pool at this many rows (default: %(default)s)",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="skip MLflow logging (the run is still gated and still written to JSON)",
    )
    parser.add_argument(
        "--repair-leakage",
        action="store_true",
        help=(
            "opt in to removing leaking test rows before re-audit; refusal stays the "
            "default and every repaired result is marked as such"
        ),
    )
    args = parser.parse_args()
    return run(
        args.endpoint,
        args.split,
        n_bootstrap=args.n_bootstrap,
        track=not args.no_track,
        max_selection_rows=args.max_selection_rows,
        repair_leakage=args.repair_leakage,
        feature_set=args.feature_set,
    )


if __name__ == "__main__":
    raise SystemExit(main())
