"""How much of a reported ADMET score is the split?

    uv run python -m scripts.split_sensitivity --endpoint bbb_penetration

Holds the corpus, the features, the model, the hyperparameters, the fractions and the
seed fixed, and changes **only** how the test set is chosen. Anything that moves is
attributable to the split.

Why this script exists
----------------------
The platform's scaffold-split numbers come out well below published leaderboard figures
for the same underlying collections, and there are two candidate explanations: the model
is worse, or the evaluation is harder. Those have opposite consequences, so guessing
between them is not acceptable. Running both splits settles it.

The random arm is reported **together with the leakage audit's verdict on it**, because
the point is not that a random split scores better -- of course it does -- but that the
score comes from a split this platform refuses to evaluate. A number from a refused
split is printed here as evidence about the protocol, and it is never written into
``docs/benchmark/results`` or into any report the API serves.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from admet_campaign.sources import LocalCsvSource
from admet_models.branch_b import LightGBMPredictor
from admet_models.types import Endpoint, TaskType
from chemops.features import ecfp_counts
from chemops.identity import structure_key
from chemops.scaffolds import bemis_murcko_scaffold
from chemops.splits import split_random, split_scaffold
from scripts.benchmark import (
    CACHE_DIR,
    CALIBRATION_FRACTION,
    MANIFEST,
    SEEDS,
    TEST_FRACTION,
    VALIDATION_FRACTION,
    EndpointSpec,
    _features,
    _structures,
)
from trustbioeval.audit import audit_split
from trustbioeval.types import Severity

if TYPE_CHECKING:
    from numpy.typing import NDArray

OUT = Path("docs") / "benchmark" / "split_sensitivity.json"


@dataclass
class _AuditKey:
    full: str
    skeleton: str


@dataclass(frozen=True)
class Arm:
    """One split kind's outcome, including whether the audit would allow it."""

    split: str
    n_train: int
    n_test: int
    primary_metric: str
    primary_value: float
    coverage_overall: float | None
    coverage_by_class: dict[str, float]
    audit_clean: bool
    audit_findings: list[dict[str, Any]]


def _audit(
    structures: list[Any],
    train: list[int],
    test: list[int],
    threshold: float,
) -> Any:
    keys = [structure_key(s) for s in structures]
    fingerprints = ecfp_counts(structures, n_bits=512)
    scaffolds = [bemis_murcko_scaffold(s) for s in structures]
    return audit_split(
        [_AuditKey(keys[i].full, keys[i].skeleton) for i in train],
        [_AuditKey(keys[i].full, keys[i].skeleton) for i in test],
        train_fingerprints=fingerprints[train],
        test_fingerprints=fingerprints[test],
        near_duplicate_threshold=threshold,
        scaffold_smiles_train=[scaffolds[i] for i in train],
        scaffold_smiles_test=[scaffolds[i] for i in test],
    )


def _score(
    task_type: TaskType,
    labels: NDArray[Any],
    point: NDArray[Any],
) -> tuple[str, float]:
    if task_type is TaskType.BINARY:
        from sklearn.metrics import roc_auc_score

        return "auroc", float(roc_auc_score(labels, point))
    return "mae", float(np.mean(np.abs(point - labels)))


def run_arm(
    name: str,
    split: Any,
    *,
    structures: list[Any],
    features: NDArray[Any],
    labels: NDArray[Any],
    endpoint: Endpoint,
    params: dict[str, Any],
    threshold: float,
) -> Arm:
    train = list(split.train)
    calibration = list(split.calibration or [])
    test = list(split.test)

    model = LightGBMPredictor(endpoint, seed=SEEDS[0], n_members=5, lgbm_params=params)
    model.fit(
        features[train],
        labels[train],
        calibration_features=features[calibration],
        calibration_labels=labels[calibration],
    )
    predictions = model.predict_with_uncertainty(features[test])
    point: NDArray[Any] = np.asarray([p.value for p in predictions], dtype=np.float64)
    y = labels[test]
    metric_name, metric_value = _score(endpoint.task_type, y, point)

    coverage_overall: float | None = None
    by_class: dict[str, float] = {}
    if endpoint.task_type is TaskType.BINARY:
        covered = np.array(
            [int(int(y[i]) in set(p.conformal_set or ())) for i, p in enumerate(predictions)]
        )
        coverage_overall = float(covered.mean())
        for cls in sorted({int(v) for v in y.tolist()}):
            by_class[str(cls)] = float(covered[y == cls].mean())
    else:
        inside = []
        for i, prediction in enumerate(predictions):
            interval = prediction.conformal_interval
            if interval is None:
                continue
            inside.append(int(interval[0] <= y[i] <= interval[1]))
        if inside:
            coverage_overall = float(np.mean(inside))

    report = _audit(structures, train, test, threshold)
    return Arm(
        split=name,
        n_train=len(train),
        n_test=len(test),
        primary_metric=metric_name,
        primary_value=metric_value,
        coverage_overall=coverage_overall,
        coverage_by_class=by_class,
        audit_clean=report.is_clean(Severity.WARNING),
        audit_findings=[
            {
                "kind": finding.kind,
                "severity": finding.severity.value,
                "message": finding.message,
                "count": finding.count,
            }
            for finding in report.findings
            if finding.severity is not Severity.INFO
        ],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.85)
    args = parser.parse_args()

    spec = EndpointSpec.from_manifest(args.endpoint, MANIFEST)
    corpus = LocalCsvSource(
        spec.csv,
        endpoint_name=spec.name,
        task_type=spec.task_type,
        smiles_column="smiles",
        label_column="label",
        date_column="date" if spec.has_dates else None,
        expected_digest=spec.digest,
    ).fetch()
    structures = _structures(corpus.rows)
    features = _features(spec.name, spec.digest, structures).astype(np.float64)
    labels: NDArray[Any] = np.asarray([row.label for row in corpus.rows], dtype=np.float64)
    if spec.task_type is TaskType.BINARY:
        labels = labels.astype(int)

    hparams_path = CACHE_DIR / f"hparams.{spec.name}.{spec.digest[:12]}.json"
    if not hparams_path.is_file():
        raise SystemExit(
            f"no selected hyperparameters at {hparams_path}; "
            f"run `python -m scripts.benchmark --endpoint {spec.name}` first so both arms "
            "use the capacity nested CV chose rather than a hand-picked one"
        )
    params = json.loads(hparams_path.read_text(encoding="utf-8"))["selected"]

    endpoint = Endpoint(
        name=spec.name,
        task_type=spec.task_type,
        unit=spec.unit,
        primary_metric="auroc" if spec.task_type is TaskType.BINARY else "mae",
    )
    fractions = {
        "test_fraction": TEST_FRACTION,
        "validation_fraction": VALIDATION_FRACTION,
        "calibration_fraction": CALIBRATION_FRACTION,
    }

    arms = [
        run_arm(
            "scaffold",
            split_scaffold(structures, seed=SEEDS[0], **fractions),
            structures=structures,
            features=features,
            labels=labels,
            endpoint=endpoint,
            params=params,
            threshold=args.near_duplicate_threshold,
        ),
        run_arm(
            "random",
            split_random(structures, seed=SEEDS[0], **fractions),
            structures=structures,
            features=features,
            labels=labels,
            endpoint=endpoint,
            params=params,
            threshold=args.near_duplicate_threshold,
        ),
    ]

    print(f"== {spec.name}: everything fixed but the split")
    for arm in arms:
        coverage = "--" if arm.coverage_overall is None else f"{arm.coverage_overall:.3f}"
        per_class = " ".join(f"class{k}={v:.3f}" for k, v in arm.coverage_by_class.items())
        verdict = "ALLOWED" if arm.audit_clean else "REFUSED by the leakage audit"
        print(
            f"  {arm.split:<9} n_train={arm.n_train:<6} "
            f"{arm.primary_metric}={arm.primary_value:.4f}  "
            f"coverage={coverage} {per_class}  [{verdict}]"
        )
        for finding in arm.audit_findings:
            print(f"      {finding['severity']}: {finding['message'][:150]}")

    payload = {
        "endpoint": spec.name,
        "task": spec.task_type.value,
        "dataset_digest": spec.digest,
        "n_rows": len(corpus.rows),
        "seed": SEEDS[0],
        "lgbm_params": params,
        "fractions": fractions,
        "near_duplicate_threshold": args.near_duplicate_threshold,
        "arms": [
            {
                "split": arm.split,
                "n_train": arm.n_train,
                "n_test": arm.n_test,
                "primary_metric": arm.primary_metric,
                "primary_value": arm.primary_value,
                "conformal_coverage_overall": arm.coverage_overall,
                "conformal_coverage_by_class": arm.coverage_by_class,
                "audit_clean": arm.audit_clean,
                "audit_findings": arm.audit_findings,
            }
            for arm in arms
        ],
        "reading": (
            "Only the split differs between the arms. A random split of a real ADMET "
            "corpus scores far better and is refused by the leakage audit; the scaffold "
            "number is the one this platform reports. Nothing from the random arm is "
            "written to docs/benchmark/results or served by the API."
        ),
    }
    existing: dict[str, Any] = {}
    if OUT.is_file():
        existing = json.loads(OUT.read_text(encoding="utf-8"))
    existing[spec.name] = payload
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(f"  wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
