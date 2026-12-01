"""Provenance carried by every API response.

A ``Provenance`` pins a report to its inputs, its fitted artefacts and its locked
environment.  It contains no wall-clock value: two identical runs must hash and compare
identically.  JSON is emitted with sorted keys so dict insertion order can never change
the bytes.

The uploaded library is included as its ordered SMILES rows, not only as a digest.  That
makes a report re-runnable from its own provenance block: ``request_from_provenance`` in
``admet_api.screening`` needs nothing else.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from admet_models.types import TaskType

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

API_VERSION = "0.1.0-phase5a"
"""API contract version, distinct from the wheel version."""

FIRST_PARTY_PACKAGES: tuple[str, ...] = (
    "chemops",
    "trustbioeval",
    "admet_models",
    "admet_api",
)
"""The four first-party packages whose installed versions are reported."""

_DISTRIBUTION = "admet-intelligence-platform"


@dataclass(frozen=True)
class EndpointProvenance:
    """One endpoint's fully explicit, re-runnable configuration."""

    name: str
    task_type: TaskType
    branch: str
    training_csv: str
    expected_digest: str | None = None
    date_column: str | None = None
    digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "task_type": self.task_type.value,
            "branch": self.branch,
            "training_csv": self.training_csv,
            "expected_digest": self.expected_digest,
            "date_column": self.date_column,
            "digest": self.digest,
        }

    @classmethod
    def from_dict(cls, blob: Mapping[str, Any]) -> EndpointProvenance:
        return cls(
            name=str(blob["name"]),
            task_type=TaskType(str(blob["task_type"])),
            branch=str(blob["branch"]),
            training_csv=str(blob["training_csv"]),
            expected_digest=_optional_str(blob.get("expected_digest")),
            date_column=_optional_str(blob.get("date_column")),
            digest=_optional_str(blob.get("digest")),
        )


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)


def canonical_json(value: Any) -> str:
    """Deterministic JSON: sorted keys, compact separators, no timestamps."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclass(frozen=True)
class Provenance:
    """Everything needed to identify and re-run one screening response."""

    api_version: str
    uv_lock_sha256: str
    package_versions: tuple[tuple[str, str], ...]
    library_digest: str
    library_smiles: tuple[str, ...]
    seed: int
    split_kind: str
    target_coverage: float
    endpoints: tuple[EndpointProvenance, ...]
    weights: tuple[tuple[str, float], ...]
    model_versions: tuple[tuple[str, str], ...]
    model_version_label: str
    lgbm_params: dict[str, Any]
    fingerprint_bits: int
    n_members: int
    n_bootstrap: int
    job_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "api_version": self.api_version,
            "uv_lock_sha256": self.uv_lock_sha256,
            "package_versions": [list(item) for item in self.package_versions],
            "library_digest": self.library_digest,
            "library_smiles": list(self.library_smiles),
            "seed": self.seed,
            "split_kind": self.split_kind,
            "target_coverage": self.target_coverage,
            "endpoints": [endpoint.to_dict() for endpoint in self.endpoints],
            "weights": [list(item) for item in self.weights],
            "model_versions": [list(item) for item in self.model_versions],
            "model_version_label": self.model_version_label,
            "lgbm_params": dict(sorted(self.lgbm_params.items())),
            "fingerprint_bits": self.fingerprint_bits,
            "n_members": self.n_members,
            "n_bootstrap": self.n_bootstrap,
            "job_id": self.job_id,
        }

    def to_json(self) -> str:
        """Byte-identical for equal provenance values, whatever the dict order at input."""
        return canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, blob: Mapping[str, Any]) -> Provenance:
        return cls(
            api_version=str(blob["api_version"]),
            uv_lock_sha256=str(blob["uv_lock_sha256"]),
            package_versions=tuple(
                (str(name), str(version)) for name, version in blob["package_versions"]
            ),
            library_digest=str(blob["library_digest"]),
            library_smiles=tuple(str(smiles) for smiles in blob["library_smiles"]),
            seed=int(blob["seed"]),
            split_kind=str(blob["split_kind"]),
            target_coverage=float(blob["target_coverage"]),
            endpoints=tuple(EndpointProvenance.from_dict(item) for item in blob["endpoints"]),
            weights=tuple((str(name), float(value)) for name, value in blob["weights"]),
            model_versions=tuple(
                (str(name), str(version)) for name, version in blob["model_versions"]
            ),
            model_version_label=str(blob["model_version_label"]),
            lgbm_params=dict(blob["lgbm_params"]),
            fingerprint_bits=int(blob["fingerprint_bits"]),
            n_members=int(blob["n_members"]),
            n_bootstrap=int(blob["n_bootstrap"]),
            job_id=str(blob["job_id"]),
        )

    @classmethod
    def from_json(cls, blob: str | bytes) -> Provenance:
        return cls.from_dict(json.loads(blob))


def provenance_from_report(json_blob: str | bytes) -> Provenance:
    """Read the provenance block back out of a Screening Report JSON blob."""
    report = json.loads(json_blob)
    if not isinstance(report, dict) or "provenance" not in report:
        raise ValueError("report has no provenance block; it cannot be regenerated")
    return Provenance.from_dict(report["provenance"])


def _installed_versions(names: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Installed versions for first-party packages, in a fixed sorted order.

    All four packages ship in one wheel in this repository; where a per-package
    distribution is absent, the wheel's version is reported with that fact made explicit
    in the value.  No guessing and no import-time clock.
    """
    try:
        wheel_version = importlib.metadata.version(_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        wheel_version = "not-installed"
    out: list[tuple[str, str]] = []
    for name in names:
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = f"{wheel_version} (shared {_DISTRIBUTION} wheel)"
        out.append((name, version))
    return tuple(sorted(out, key=lambda item: item[0]))


def lockfile_hash() -> str:
    """SHA-256 of uv.lock, or an explicit missing-file marker (never an estimate)."""
    lock = Path(__file__).resolve().parents[2] / "uv.lock"
    if not lock.is_file():
        return "uv.lock not found"
    return hashlib.sha256(lock.read_bytes()).hexdigest()


def environment_block() -> tuple[str, tuple[tuple[str, str], ...]]:
    """Environment half of a provenance record, computed from installed artefacts."""
    return lockfile_hash(), _installed_versions(FIRST_PARTY_PACKAGES)
