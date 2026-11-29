"""Build pinned endpoint corpora from the raw files described in :mod:`specs`.

The output of this module is a set of CSVs under ``data/raw`` with a fixed schema --
``smiles,label`` plus ``date`` where the source carries a year -- and one manifest
recording, per endpoint, the source file and its SHA-256, every row that was dropped and
why, how many structures were collapsed, and the resulting ``dataset_digest``.

Why deduplication collapses at the **skeleton** level
-----------------------------------------------------
``trustbioeval.audit.check_structure_key_crossing`` treats a match on *either* the full
InChIKey or its 14-character skeleton block as a leakage crossing, at ``CRITICAL``
severity (ADR-0001 decision 1). A corpus that still contains two stereoisomers or two
tautomers of one compound will therefore refuse to evaluate the moment the split puts
them on opposite sides. Collapsing at the skeleton level during curation is what makes
the corpus splittable at all; doing it here, once, with the collapse counted in the
manifest, is honest in a way that relaxing the audit later would not be.

Standardization happens before deduplication, so salt forms, charge states and
tautomers of one compound collapse together rather than surviving as distinct rows.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from admet_campaign.sources import LocalCsvSource
from admet_models.types import TaskType
from chemops.standardize import standardize
from chemops.types import _Accepted
from scripts.curation.specs import SPECS, CurationSpec

if TYPE_CHECKING:
    from collections.abc import Sequence

    from scripts.curation.specs import RawRow


@dataclass
class _Structure:
    """All measurements that collapsed onto one Structure Key skeleton."""

    smiles: str
    values: list[float] = field(default_factory=list)
    years: list[int] = field(default_factory=list)
    raw_smiles: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class CurationOutcome:
    """What curation produced for one endpoint, including everything discarded."""

    name: str
    path: Path
    task_type: str
    unit: str
    n_raw_rows: int
    n_rejected: int
    rejections_by_reason: dict[str, int]
    n_structures: int
    n_collapsed_replicates: int
    n_label_conflicts_dropped: int
    n_rows_without_year: int
    has_dates: bool
    digest: str
    label_summary: dict[str, float]
    sources: dict[str, str]
    provenance: str
    transform: str
    aggregation: str
    benchmark_note: str

    def to_json(self) -> dict[str, object]:
        return {
            "endpoint": self.name,
            "csv": self.path.as_posix(),
            "task": self.task_type,
            "unit": self.unit,
            "dataset_digest": self.digest,
            "rows": {
                "raw_measurements": self.n_raw_rows,
                "rejected_by_chemops": self.n_rejected,
                "rejections_by_reason": self.rejections_by_reason,
                "replicates_collapsed": self.n_collapsed_replicates,
                "label_conflicts_dropped": self.n_label_conflicts_dropped,
                "final_structures": self.n_structures,
                "rows_without_year": self.n_rows_without_year,
            },
            "dates_present": self.has_dates,
            "label_summary": self.label_summary,
            "sources": self.sources,
            "provenance": self.provenance,
            "value_transform": self.transform,
            "replicate_aggregation": self.aggregation,
            "benchmark_note": self.benchmark_note,
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binary_label(values: Sequence[float]) -> float | None:
    """Majority vote over replicate binary labels; None when tied.

    A tie is a genuine disagreement between sources about the same structure. Breaking
    it arbitrarily would put a coin-flip label into the test set and charge the model
    for getting it wrong, so the structure is dropped and counted.
    """
    counts = Counter(values)
    positives = counts.get(1.0, 0)
    negatives = counts.get(0.0, 0)
    if positives == negatives:
        return None
    return 1.0 if positives > negatives else 0.0


def curate_one(spec: CurationSpec, raw_root: Path, out_dir: Path) -> CurationOutcome:
    """Curate one endpoint and write its pinned CSV."""
    raw_rows: list[RawRow] = list(spec.loader(raw_root))
    if not raw_rows:
        raise ValueError(f"{spec.name}: loader produced no rows from {raw_root}")

    # Standardize each distinct raw SMILES string once; many corpora repeat them.
    distinct = sorted({row.smiles for row in raw_rows})
    standardized: dict[str, tuple[str, str] | None] = {}
    rejections: Counter[str] = Counter()
    for smiles in distinct:
        result = standardize(smiles)
        if isinstance(result, _Accepted):
            structure = result.structure
            standardized[smiles] = (structure.smiles, structure.inchikey_skeleton)
        else:
            standardized[smiles] = None
            rejections[result.reason.value] += 1

    by_key: dict[str, _Structure] = {}
    n_rejected_rows = 0
    n_without_year = 0
    for row in raw_rows:
        resolved = standardized[row.smiles]
        if resolved is None:
            n_rejected_rows += 1
            continue
        canonical, skeleton = resolved
        entry = by_key.setdefault(skeleton, _Structure(smiles=canonical))
        entry.values.append(row.value)
        entry.raw_smiles.add(row.smiles)
        if row.year is None:
            n_without_year += 1
        else:
            entry.years.append(row.year)

    use_dates = spec.temporal
    rows_out: list[dict[str, str]] = []
    conflicts = 0
    collapsed = 0
    labels: list[float] = []
    for _skeleton, entry in sorted(by_key.items()):
        collapsed += len(entry.values) - 1
        if spec.task_type is TaskType.BINARY:
            label = _binary_label(entry.values)
            if label is None:
                conflicts += 1
                continue
        else:
            label = float(statistics.median(entry.values))
            if not math.isfinite(label):
                conflicts += 1
                continue
        if use_dates:
            if not entry.years:
                # A dated endpoint needs a date on every row; a structure whose every
                # measurement lacks a year cannot take part in a temporal split.
                conflicts += 1
                continue
            # The earliest year is when this structure first entered the literature,
            # which is what a temporal split must order on.
            record = {
                "smiles": entry.smiles,
                "label": repr(label),
                "date": f"{min(entry.years):04d}-01-01",
            }
        else:
            record = {"smiles": entry.smiles, "label": repr(label)}
        rows_out.append(record)
        labels.append(label)

    if not rows_out:
        raise ValueError(f"{spec.name}: curation produced no usable structures")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{spec.name}.csv"
    fieldnames = ["smiles", "label", "date"] if use_dates else ["smiles", "label"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows_out)

    # Pin by the same content digest the campaign will recompute on read.
    source = LocalCsvSource(
        path,
        endpoint_name=spec.name,
        task_type=spec.task_type,
        date_column="date" if use_dates else None,
    )
    digest = source.fetch().digest.hexdigest

    if spec.task_type is TaskType.BINARY:
        positives = sum(1 for value in labels if value == 1.0)
        summary = {
            "positives": float(positives),
            "negatives": float(len(labels) - positives),
            "positive_rate": round(positives / len(labels), 4),
        }
    else:
        summary = {
            "min": round(min(labels), 4),
            "median": round(float(statistics.median(labels)), 4),
            "max": round(max(labels), 4),
            "stdev": round(float(statistics.pstdev(labels)), 4),
        }

    return CurationOutcome(
        name=spec.name,
        path=path,
        task_type=spec.task_type.value,
        unit=spec.unit,
        n_raw_rows=len(raw_rows),
        n_rejected=n_rejected_rows,
        rejections_by_reason=dict(sorted(rejections.items())),
        n_structures=len(rows_out),
        n_collapsed_replicates=collapsed,
        n_label_conflicts_dropped=conflicts,
        n_rows_without_year=n_without_year,
        has_dates=use_dates,
        digest=digest,
        label_summary=summary,
        sources={name: _sha256(raw_root / name) for name in spec.sources},
        provenance=spec.provenance,
        transform=spec.transform,
        aggregation=spec.aggregation,
        benchmark_note=spec.benchmark_note,
    )


def curate_all(
    raw_root: Path,
    out_dir: Path,
    manifest_path: Path,
    *,
    only: Sequence[str] | None = None,
) -> list[CurationOutcome]:
    """Curate every spec (or the named subset) and write the manifest.

    A subset run *merges* into the manifest already on disk rather than replacing it.
    Replacing would silently delete the entries for every endpoint not named, and those
    entries are what pins each committed benchmark result to its corpus -- re-curating
    one endpoint after a failure would leave the other thirteen results referring to a
    digest the manifest no longer records.  A full run (``only is None``) still writes
    the manifest outright, because then every endpoint has just been recomputed.
    """
    selected = [spec for spec in SPECS if only is None or spec.name in only]
    if not selected:
        raise ValueError(f"no spec matched {list(only or ())}")
    outcomes = [curate_one(spec, raw_root, out_dir) for spec in selected]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    entries: dict[str, dict[str, Any]] = {}
    if only is not None and manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = {entry["endpoint"]: entry for entry in previous.get("endpoints", [])}
    entries.update({outcome.name: outcome.to_json() for outcome in outcomes})

    # Keep the manifest in SPECS order however it was assembled, so a subset run does
    # not reorder it and produce a misleading diff.
    position = {spec.name: index for index, spec in enumerate(SPECS)}
    # Only the directory *name* is recorded, never its absolute path: the per-endpoint
    # `sources` entries are relative and carry a sha256 each, which is the provenance a
    # reader can act on.  An absolute path would publish the curator's home directory
    # while adding nothing reproducible.
    manifest = {
        "raw_root": raw_root.name,
        "endpoints": sorted(
            entries.values(),
            key=lambda entry: position.get(entry["endpoint"], len(position)),
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return outcomes
