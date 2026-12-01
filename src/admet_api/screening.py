"""Screening orchestration: one cached library, many endpoints, complete provenance.

CSV ingestion, digest pinning and the standardize - split - audit - fit - gate path are
``admet_campaign``'s, not a second implementation here.  ``run_endpoint`` supplies the
gated Model Card inputs; the fitted predictor used for the unlabelled library is built
from the same campaign config and the same campaign split helpers.  The only local audit
call is on a gate refusal, to surface the actual ``LeakageReport`` that the gate used:
``LeakageAuditError`` itself carries only a message.

No accuracy figure is invented here. Metrics in the report come from a gated campaign
run on the explicitly supplied labelled corpus; they do not establish a leaderboard
comparison or claim that the broader benchmark campaign is complete.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from admet_api.features import LibraryFeatureCache
from admet_api.prioritize import CompoundPredictions, build_shortlist
from admet_api.provenance import (
    API_VERSION,
    EndpointProvenance,
    Provenance,
    canonical_json,
    environment_block,
)
from admet_campaign.runner import (
    CampaignConfig,
    _AuditKey,
    _dates,
    _make_split,
    _standardize_rows,
    run_endpoint,
)
from admet_campaign.sources import LocalCsvSource
from admet_models.branch_a import BranchAPredictor
from admet_models.branch_b import LightGBMPredictor, require_lgbm_params
from admet_models.branch_c import BranchCPredictor
from admet_models.model_card import generate_model_card
from admet_models.types import Endpoint, Prediction, TaskType
from chemops.features import ecfp_counts
from chemops.identity import structure_key
from chemops.scaffolds import bemis_murcko_scaffold
from chemops.types import SplitKind
from trustbioeval.audit import audit_split
from trustbioeval.digest import dataset_digest
from trustbioeval.risk_coverage import confidence_from_uncertainty, risk_coverage_curve
from trustbioeval.types import LeakageAuditError, LeakageReport

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from admet_api.features import LibraryFeatures
    from admet_api.prioritize import PrioritizedShortlist
    from admet_campaign.tracking import CampaignTracker
    from trustbioeval.types import DatasetDigest

MIN_BOOTSTRAP = 40
"""Serving-side floor for a CI on the gated synthetic corpus (no result without a CI)."""


class _BranchClass(Protocol):
    """The branch-discovery surface, typed so strict mypy sees the classmethod."""

    @classmethod
    def is_available(cls) -> bool: ...


_BRANCHES: dict[str, type[_BranchClass]] = {
    "branch_a": BranchAPredictor,
    "branch_b": LightGBMPredictor,
    "branch_c": BranchCPredictor,
}


class UnavailableEndpointError(ValueError):
    """A requested branch is registered but cannot run here.  Never a silent fallback."""

    def __init__(self, endpoint: str, reason: str) -> None:
        super().__init__(f"endpoint {endpoint!r} unavailable: {reason}")
        self.endpoint = endpoint
        self.reason = reason


class ScreeningLeakageRefusalError(LeakageAuditError):
    """A gate refusal carrying the ``LeakageReport`` behind the message."""

    def __init__(self, message: str, *, endpoint: str, report: LeakageReport) -> None:
        super().__init__(message)
        self.endpoint = endpoint
        self.report = report


@dataclass(frozen=True)
class EndpointSpec:
    """One endpoint's explicit, pinned configuration.  Identity fields have no defaults."""

    name: str
    task_type: TaskType
    branch: str
    training_csv: str
    expected_digest: str
    date_column: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "task_type": self.task_type.value,
            "branch": self.branch,
            "training_csv": self.training_csv,
            "expected_digest": self.expected_digest,
            "date_column": self.date_column,
        }

    @classmethod
    def from_dict(cls, blob: Mapping[str, Any]) -> EndpointSpec:
        return cls(
            name=str(blob["name"]),
            task_type=TaskType(str(blob["task_type"])),
            branch=str(blob["branch"]),
            training_csv=str(blob["training_csv"]),
            expected_digest=str(blob["expected_digest"]),
            date_column=blob.get("date_column"),
        )


@dataclass(frozen=True)
class ScreeningRequest:
    """A fully explicit screening submission.  Seed and all model fields are required.

    ``lgbm_params`` is required with the capacity values chosen by nested CV; no layer
    supplies a hand-chosen fallback.
    """

    library_smiles: tuple[str, ...]
    library_digest: DatasetDigest
    seed: int
    split_kind: SplitKind
    target_coverage: float
    endpoints: tuple[EndpointSpec, ...]
    weights: Mapping[str, float]
    model_version: str
    lgbm_params: Mapping[str, Any]
    n_members: int
    n_bootstrap: int

    def __post_init__(self) -> None:
        require_lgbm_params(self.lgbm_params)
        if not self.library_smiles:
            raise ValueError("a screening library must have at least one row")
        if not 0.0 < self.target_coverage < 1.0:
            raise ValueError(f"target coverage must be in (0, 1), got {self.target_coverage!r}")
        if not self.endpoints:
            raise ValueError("at least one endpoint is required")
        if not self.model_version.strip():
            raise ValueError("model_version must be a non-empty provenance label")
        if self.n_members < 2:
            raise ValueError(f"n_members must be >= 2, got {self.n_members}")
        if self.n_bootstrap < MIN_BOOTSTRAP:
            raise ValueError(f"n_bootstrap must be >= {MIN_BOOTSTRAP}, got {self.n_bootstrap}")
        names = [spec.name for spec in self.endpoints]
        if len(names) != len(set(names)):
            raise ValueError("endpoint names must be unique")
        if set(self.weights) != set(names):
            raise ValueError("weights must name exactly the requested endpoints")

    def to_dict(self) -> dict[str, Any]:
        return {
            "library_digest": self.library_digest.hexdigest,
            "library_smiles": list(self.library_smiles),
            "seed": self.seed,
            "split_kind": self.split_kind.value,
            "target_coverage": self.target_coverage,
            "endpoints": [spec.to_dict() for spec in self.endpoints],
            "weights": {name: float(value) for name, value in sorted(self.weights.items())},
            "model_version": self.model_version,
            "lgbm_params": dict(sorted(self.lgbm_params.items())),
            "n_members": self.n_members,
            "n_bootstrap": self.n_bootstrap,
        }


def derive_job_id(request: ScreeningRequest) -> str:
    """JobId from request content plus seed — no UUID, no clock, no library name."""
    import hashlib

    payload = canonical_json(request.to_dict())
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def request_from_provenance(provenance: Provenance) -> ScreeningRequest:
    """Rebuild a submission from a report's provenance block alone."""
    specs = tuple(
        EndpointSpec.from_dict(
            {
                "name": endpoint.name,
                "task_type": endpoint.task_type.value,
                "branch": endpoint.branch,
                "training_csv": endpoint.training_csv,
                "expected_digest": endpoint.expected_digest or endpoint.digest,
                "date_column": endpoint.date_column,
            }
        )
        for endpoint in provenance.endpoints
    )
    smiles = tuple(provenance.library_smiles)
    return ScreeningRequest(
        library_smiles=smiles,
        library_digest=dataset_digest(smiles),
        seed=provenance.seed,
        split_kind=SplitKind(provenance.split_kind),
        target_coverage=provenance.target_coverage,
        endpoints=specs,
        weights=dict(provenance.weights),
        model_version=provenance.model_version_label,
        lgbm_params=provenance.lgbm_params,
        n_members=provenance.n_members,
        n_bootstrap=provenance.n_bootstrap,
    )


@dataclass(frozen=True)
class EndpointOutcome:
    """Per-endpoint artefacts and calibration-scoped risk-coverage curve."""

    name: str
    task_type: TaskType
    branch: str
    training_digest: str
    model_version: str
    gated_model_version: str
    model_card: str
    target_coverage: float
    risk_coverage: dict[str, Any]


@dataclass(frozen=True)
class ScreeningResult:
    """Everything the report renderers need, including the full provenance block."""

    request: ScreeningRequest
    provenance: Provenance
    features: LibraryFeatures
    outcomes: tuple[EndpointOutcome, ...]
    compounds: tuple[CompoundPredictions, ...]
    shortlist: PrioritizedShortlist

    @property
    def liability_flags(self) -> tuple[Any, ...]:
        return tuple(flag for item in self.shortlist.items for flag in item.flags)


def _branch_class(name: str) -> type[_BranchClass]:
    if name not in _BRANCHES:
        raise UnavailableEndpointError(
            name, f"unknown branch {name!r}; registered: {sorted(_BRANCHES)}"
        )
    return _BRANCHES[name]


def branch_unavailable_reason(branch: type[_BranchClass]) -> str:
    """Use the branch's own reason verbatim; Branch B has none because it is available."""
    reason = getattr(branch, "unavailable_reason", None)
    if callable(reason):
        return str(reason())
    return f"{branch.__name__} is unavailable and states no reason"


def _check_branch(spec: EndpointSpec) -> None:
    branch = _branch_class(spec.branch)
    if not branch.is_available():
        raise UnavailableEndpointError(spec.name, branch_unavailable_reason(branch))


def _campaign_config(request: ScreeningRequest, *, fingerprint_bits: int) -> CampaignConfig:
    if fingerprint_bits < 16:
        raise ValueError(f"feature cache width must be >= 16, got {fingerprint_bits}")
    return CampaignConfig(
        split_kind=request.split_kind,
        # Derived seeds, never an implicit default: the single caller seed is explicit and
        # the campaign contract needs three distinct seeds for its own gate contract.
        seeds=(request.seed, request.seed + 1, request.seed + 2),
        model_version=request.model_version,
        feature_builder=partial(ecfp_counts, n_bits=fingerprint_bits),
        n_bootstrap=request.n_bootstrap,
        n_members=request.n_members,
        lgbm_params=request.lgbm_params,
        fingerprint_bits=fingerprint_bits,
    )


def _refusal_report(corpus: Any, *, config: CampaignConfig, seed: int) -> LeakageReport:
    """Re-derive the audit report so a refusal can be surfaced with real findings."""
    structures, _ = _standardize_rows(corpus.rows)
    split = _make_split(structures, corpus.rows, config=config, seed=seed)
    keys = [structure_key(structure) for structure in structures]
    fingerprints = ecfp_counts(structures, n_bits=config.fingerprint_bits)
    scaffolds = [bemis_murcko_scaffold(structure) for structure in structures]
    train_idx = list(split.train)
    test_idx = list(split.test)
    audit_inputs: dict[str, Any] = {
        "train_fingerprints": fingerprints[train_idx],
        "test_fingerprints": fingerprints[test_idx],
        "near_duplicate_threshold": config.near_duplicate_threshold,
        "scaffold_smiles_train": [scaffolds[i] for i in train_idx],
        "scaffold_smiles_test": [scaffolds[i] for i in test_idx],
    }
    if config.split_kind is SplitKind.TEMPORAL:
        dates = _dates(corpus.rows)
        audit_inputs["train_dates"] = [dates[i] for i in train_idx]
        audit_inputs["test_dates"] = [dates[i] for i in test_idx]
    return audit_split(
        [_AuditKey(keys[i].full, keys[i].skeleton) for i in train_idx],
        [_AuditKey(keys[i].full, keys[i].skeleton) for i in test_idx],
        **audit_inputs,
    )


def _fit_serving_predictor(
    corpus: Any,
    *,
    request: ScreeningRequest,
    spec: EndpointSpec,
    config: CampaignConfig,
) -> tuple[LightGBMPredictor, dict[str, Any]]:
    """Fit the predictor used on the library, reusing campaign split helpers."""
    structures, rejections = _standardize_rows(corpus.rows)
    if rejections:
        raise ValueError(
            f"{spec.name}: {len(rejections)} training SMILES rejected by chemops; "
            f"first: {rejections[:3]}"
        )
    features = np.asarray(config.feature_builder(structures), dtype=np.float64)
    split = _make_split(structures, corpus.rows, config=config, seed=request.seed)
    train_idx = list(split.train)
    calibration_idx = list(split.calibration or [])
    labels = np.asarray([row.label for row in corpus.rows], dtype=np.float64)
    endpoint = Endpoint(
        name=spec.name,
        task_type=spec.task_type,
        unit="",
        primary_metric="auroc" if spec.task_type is TaskType.BINARY else "mae",
    )
    model = LightGBMPredictor(
        endpoint,
        seed=request.seed,
        n_members=request.n_members,
        alpha=1.0 - request.target_coverage,
        lgbm_params=request.lgbm_params,
    )
    model.fit(
        features[train_idx],
        labels[train_idx],
        calibration_features=features[calibration_idx],
        calibration_labels=labels[calibration_idx],
    )
    calibrations = model.predict_with_uncertainty(features[calibration_idx])
    errors: NDArray[np.float64] = np.asarray(
        [
            abs(float(p.value) - float(labels[calibration_idx[i]]))
            for i, p in enumerate(calibrations)
        ],
        dtype=np.float64,
    )
    # risk_coverage_curve sorts by confidence descending, so the ensemble spread has to
    # be inverted.  Shared with admet_campaign.runner: these two paths disagreed once,
    # and the campaign reported the error over the least confident rows for it.
    confidences: NDArray[np.float64] = confidence_from_uncertainty(
        np.asarray([p.uncertainty for p in calibrations], dtype=np.float64)
    )
    curve = risk_coverage_curve(errors, confidences)
    return model, {
        "scope": "labelled calibration split of the pinned training corpus; NOT the "
        "unlabelled uploaded library and NOT a benchmark result",
        "coverages": curve.coverages,
        "risks": curve.risks,
        "n_rows": int(errors.size),
        "target_coverage": request.target_coverage,
    }


def run_screening(
    request: ScreeningRequest,
    cache: LibraryFeatureCache,
    *,
    tracker: CampaignTracker | None = None,
) -> ScreeningResult:
    """Run every requested endpoint over one cached library and assemble the report data.

    ``tracker`` is the MLflow boundary; the API's job layer always injects it, while
    direct callers can stay tracker-free.  No tracking call enters the numeric packages.
    """
    for spec in request.endpoints:
        _check_branch(spec)
    envelope = cache.prepare(request.library_smiles, request.library_digest)
    if not envelope.accepted:
        raise ValueError("library has no accepted rows; no prediction can be reported")

    cache_width = int(envelope.matrix.shape[1])
    config = _campaign_config(request, fingerprint_bits=cache_width)
    outcomes: list[EndpointOutcome] = []
    model_versions: list[tuple[str, str]] = []
    per_endpoint: dict[str, list[Prediction]] = {}

    for spec in request.endpoints:
        source = LocalCsvSource(
            spec.training_csv,
            endpoint_name=spec.name,
            task_type=spec.task_type,
            expected_digest=spec.expected_digest,
            date_column=spec.date_column,
        )
        if not source.is_available():
            raise UnavailableEndpointError(spec.name, source.unavailable_reason())
        corpus = source.fetch()
        try:
            record = run_endpoint(corpus, config=config, seed=request.seed, tracker=tracker)
        except LeakageAuditError as exc:
            report = _refusal_report(corpus, config=config, seed=request.seed)
            raise ScreeningLeakageRefusalError(
                f"endpoint {spec.name!r}: {exc}", endpoint=spec.name, report=report
            ) from exc

        model, curve = _fit_serving_predictor(corpus, request=request, spec=spec, config=config)
        predictions = model.predict_with_uncertainty(envelope.matrix)
        per_endpoint[spec.name] = list(predictions)
        model_versions.append((spec.name, model.model_version))
        digest = corpus.digest
        card = generate_model_card(
            record.result,
            endpoint_name=spec.name,
            task=spec.task_type.value,
            model_version=record.model_version,
            lgbm_params=config.lgbm_params,
            training_data=(
                "Labelled corpus pinned by dataset digest, used only to produce these "
                "harness outputs; no leaderboard comparison is claimed. "
                f"Dataset Digest `{digest.algorithm}:{digest.hexdigest}` ({digest.n_rows} rows)."
            ),
            split_kind=request.split_kind.value,
            uncertainty_method=(
                "Ensemble of LightGBM members (tree analogue of ADR-0003's ensemble; not "
                "MC dropout); per-row uncertainty plus Mondrian conformal output from Branch B."
            ),
            calibration=(
                "The harness evaluation metrics use ADR-0003's fixed 90% audit target. "
                f"The serving conformal output uses the requested {request.target_coverage:.0%} "
                "target on a dedicated calibration split; these levels are distinct."
            ),
            applicability_domain=(
                "kNN Applicability Domain in Branch-B MapLight-style feature space; "
                "Branch-A embedding space is unavailable, so no Branch-A AD claim is made."
            ),
            limitations=[
                "This request-specific fit is not validated by the benchmark results for other "
                "pinned corpora; outputs are model outputs, not validated accuracy.",
                "Research screening only; not experimental validation or clinical assessment.",
                "No published leaderboard number is cited, so no delta is claimed.",
            ],
            unavailable_branches=[
                ("BranchAPredictor", BranchAPredictor.unavailable_reason()),
                ("BranchCPredictor", BranchCPredictor.unavailable_reason()),
            ],
        )
        outcomes.append(
            EndpointOutcome(
                name=spec.name,
                task_type=spec.task_type,
                branch=spec.branch,
                training_digest=f"{digest.algorithm}:{digest.hexdigest}",
                model_version=model.model_version,
                gated_model_version=record.model_version,
                model_card=card,
                target_coverage=request.target_coverage,
                risk_coverage=curve,
            )
        )

    compounds = tuple(
        CompoundPredictions(
            compound_id=f"row-{row.row_index}",
            smiles=row.input_smiles,
            predictions=tuple(per_endpoint[spec.name][i] for spec in request.endpoints),
        )
        for i, row in enumerate(envelope.accepted)
    )
    shortlist = build_shortlist(
        compounds,
        request.weights,
        target_coverage=request.target_coverage,
    )
    lock_hash, versions = environment_block()
    provenance = Provenance(
        api_version=API_VERSION,
        uv_lock_sha256=lock_hash,
        package_versions=versions,
        library_digest=request.library_digest.hexdigest,
        library_smiles=tuple(request.library_smiles),
        seed=request.seed,
        split_kind=request.split_kind.value,
        target_coverage=request.target_coverage,
        endpoints=tuple(
            EndpointProvenance(
                name=spec.name,
                task_type=spec.task_type,
                branch=spec.branch,
                training_csv=spec.training_csv,
                expected_digest=spec.expected_digest,
                date_column=spec.date_column,
                digest=spec.expected_digest,
            )
            for spec in request.endpoints
        ),
        weights=tuple(sorted(request.weights.items())),
        model_versions=tuple(sorted(model_versions)),
        model_version_label=request.model_version,
        lgbm_params=dict(request.lgbm_params),
        fingerprint_bits=cache_width,
        n_members=request.n_members,
        n_bootstrap=request.n_bootstrap,
        job_id=derive_job_id(request),
    )
    return ScreeningResult(
        request=request,
        provenance=provenance,
        features=envelope,
        outcomes=tuple(outcomes),
        compounds=compounds,
        shortlist=shortlist,
    )
