"""Per-endpoint curation rules for the raw corpora.

Each :class:`CurationSpec` states, in one place and in executable form, exactly how a
third-party file becomes a labelled endpoint corpus: which rows are kept, which unit
convention is accepted, how a measured value is transformed, and how replicate
measurements of one structure are combined.

Three rules govern every spec and are the reason this file is explicit rather than
clever:

* **One assay convention per endpoint.** Rows reported in a different unit are dropped,
  never converted, unless the conversion is exact and unit-only. Mixing an in-vivo
  clearance in mL/min/kg with a microsomal intrinsic clearance in mL/min/g would
  produce a single column that means two different things.
* **No predicted column is ever read as a label.** ``delaney 2004.txt`` ships an
  ``ESOL predicted`` column and ``LogD_AZ_raw_data.csv`` ships ``SLogD``; both are model
  outputs. Training on them would measure agreement with another model, not accuracy.
* **A censored measurement is dropped, not clamped.** ``> 100`` is not a measurement of
  100. Keeping censored rows at their bound inflates the apparent accuracy of whatever
  is fitted to them.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from admet_models.types import TaskType

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path


@dataclass(frozen=True)
class RawRow:
    """One measurement as read from a third-party file, before any chemistry."""

    smiles: str
    value: float
    year: int | None = None


@dataclass(frozen=True)
class CurationSpec:
    """How one endpoint corpus is built from a raw file."""

    name: str
    task_type: TaskType
    unit: str
    sources: tuple[str, ...]
    loader: Callable[[Path], Iterator[RawRow]]
    provenance: str
    """What the corpus is and where it came from, for the report."""
    transform: str
    """The value transformation applied by the loader, stated for the report."""
    aggregation: str
    """How replicate measurements of one structure are combined."""
    benchmark_note: str = ""
    """If this corpus underlies a published benchmark, which one -- and the caveat."""
    temporal: bool = False
    """Whether rows carry a usable year, enabling a temporal split."""


def _year(raw: str | None) -> int | None:
    """Parse a ChEMBL ``Document Year`` cell (``'2008.0'``) into an int, or None."""
    text = (raw or "").strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _finite(value: str | None) -> float | None:
    text = (value or "").strip()
    if not text:
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _chembl_rows(
    path: Path,
    *,
    units: frozenset[str],
    assay_substring: str | None = None,
) -> Iterator[tuple[str, float, int | None]]:
    """Yield ``(smiles, value, year)`` for ChEMBL rows passing the filters.

    Only exact relations are accepted; see the censoring rule in the module docstring.
    """
    exact = "'='"
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if (row.get("Standard Relation") or "").strip() != exact:
                continue
            if (row.get("Standard Units") or "").strip() not in units:
                continue
            if assay_substring is not None:
                description = (row.get("Assay Description") or "").lower()
                if assay_substring.lower() not in description:
                    continue
            value = _finite(row.get("Standard Value"))
            if value is None:
                continue
            smiles = (row.get("Smiles") or "").strip()
            if not smiles:
                continue
            yield smiles, value, _year(row.get("Document Year"))


# ---------------------------------------------------------------------------
# Tier 1 -- corpora that underlie published benchmarks
# ---------------------------------------------------------------------------


def _load_ames_xu(root: Path) -> Iterator[RawRow]:
    path = root / "ames" / "Xu" / "xu.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            smiles = (row.get("SMILES") or "").strip()
            label = (row.get("Labels") or "").strip().lower()
            if not smiles or label not in ("mutagens", "non-mutagens"):
                continue
            yield RawRow(smiles=smiles, value=1.0 if label == "mutagens" else 0.0)


def _load_ames_hansen(root: Path) -> Iterator[RawRow]:
    path = root / "ames" / "benchmark" / "smiles_cas_N6512.smi"
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = [part.strip() for part in line.split("\t")]
            if len(parts) < 3 or not parts[0] or parts[2] not in ("0", "1"):
                continue
            yield RawRow(smiles=parts[0], value=float(parts[2]))


def _load_bbb_martins(root: Path) -> Iterator[RawRow]:
    path = root / "bbb" / "bbb_martins.tab"
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            smiles = (row.get("Drug") or "").strip().strip('"')
            label = (row.get("Y") or "").strip()
            if not smiles or label not in ("0", "1"):
                continue
            yield RawRow(smiles=smiles, value=float(label))


def _load_bbb_b3db(root: Path) -> Iterator[RawRow]:
    path = root / "bbb" / "classification_extended_test.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            smiles = (row.get("Smiles") or "").strip()
            label = (row.get("value") or "").strip()
            if not smiles or label not in ("0", "1"):
                continue
            yield RawRow(smiles=smiles, value=float(label))


def _load_lipophilicity_az(root: Path) -> Iterator[RawRow]:
    path = root / "logd" / "LogD_AZ_raw_data.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            smiles = (row.get("smiles") or "").strip()
            # AZ_LogD7.4 is the measurement; SLogD in the same file is a prediction.
            value = _finite(row.get("AZ_LogD7.4"))
            if not smiles or value is None:
                continue
            yield RawRow(smiles=smiles, value=value)


def _load_esol_delaney(root: Path) -> Iterator[RawRow]:
    path = root / "solubility" / "delaney 2004.txt"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            smiles = (row.get("SMILES") or "").strip()
            # The measured column only; "ESOL predicted ..." in the same file is a model.
            value = _finite(row.get("measured log(solubility:mol/L)"))
            if not smiles or value is None:
                continue
            yield RawRow(smiles=smiles, value=value)


def _load_aqueous_ons(root: Path) -> Iterator[RawRow]:
    path = root / "solubility" / "water_solubility_data.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            smiles = (row.get("Smiles") or "").strip()
            value = _finite(row.get("LogS"))
            if not smiles or value is None:
                continue
            yield RawRow(smiles=smiles, value=value)


# ---------------------------------------------------------------------------
# Tier 2 -- ChEMBL extracts, curated here, carrying a publication year
# ---------------------------------------------------------------------------


def _load_logd_chembl(root: Path) -> Iterator[RawRow]:
    path = root / "logd" / "chembl_logd_raw_data.csv"
    # LogD is dimensionless, so ChEMBL leaves Standard Units empty for it.
    for smiles, value, year in _chembl_rows(path, units=frozenset({""})):
        if -5.0 <= value <= 10.0:
            yield RawRow(smiles=smiles, value=value, year=year)


def _load_ppb_chembl(root: Path) -> Iterator[RawRow]:
    path = root / "ppb" / "chembl_ppb_raw_data.csv"
    for smiles, value, year in _chembl_rows(path, units=frozenset({"%"})):
        if 0.0 <= value <= 100.0:
            yield RawRow(smiles=smiles, value=value, year=year)


def _load_clearance_chembl(root: Path) -> Iterator[RawRow]:
    path = root / "cl" / "chembl_cl_raw_data.csv"
    # mL/min/kg is whole-body clearance; the mL/min/g rows in the same file are
    # microsomal intrinsic clearance, a different quantity.  Only one may be kept.
    for smiles, value, year in _chembl_rows(path, units=frozenset({"mL.min-1.kg-1"})):
        if value > 0.0:
            yield RawRow(smiles=smiles, value=math.log10(value), year=year)


def _load_solubility_chembl(root: Path) -> Iterator[RawRow]:
    path = root / "solubility" / "chembl_sol_raw_data.csv"
    # nM only.  The ug/mL rows cannot be converted without assuming a molecular
    # weight per record, and mixing the two conventions in one column is worse than
    # dropping the smaller group.
    for smiles, value, year in _chembl_rows(path, units=frozenset({"nM"})):
        if value > 0.0:
            # nM -> log10(mol/L).
            yield RawRow(smiles=smiles, value=math.log10(value) - 9.0, year=year)


def _cyp_loader(isoform: str) -> Callable[[Path], Iterator[RawRow]]:
    def load(root: Path) -> Iterator[RawRow]:
        path = root / "cyp" / "chembl_cyp_raw_data.csv"
        rows = _chembl_rows(path, units=frozenset({"nM"}), assay_substring=isoform)
        for smiles, value, year in rows:
            if value > 0.0:
                # pIC50 = 9 - log10(IC50 in nM).
                yield RawRow(smiles=smiles, value=9.0 - math.log10(value), year=year)

    return load


_MAJORITY = "majority label per structure; a tied structure is dropped."
_MEDIAN = "median per structure."
_MEDIAN_DATED = "median per structure; the earliest year is kept as the date."
_ROW_COUNT_CAVEAT = (
    "Row counts differ after standardization and deduplication, so a published "
    "leaderboard number is a reference point, not a like-for-like score."
)

SPECS: tuple[CurationSpec, ...] = (
    CurationSpec(
        name="ames_mutagenicity",
        task_type=TaskType.BINARY,
        unit="",
        sources=("ames/Xu/xu.csv",),
        loader=_load_ames_xu,
        provenance=(
            "Xu et al. Ames mutagenicity collection: Salmonella typhimurium reverse "
            "mutation outcome per compound, labelled mutagen / non-mutagen."
        ),
        transform="mutagens -> 1, non-mutagens -> 0.",
        aggregation=_MAJORITY,
        benchmark_note="The collection behind TDC's AMES benchmark. " + _ROW_COUNT_CAVEAT,
    ),
    CurationSpec(
        name="ames_mutagenicity_hansen",
        task_type=TaskType.BINARY,
        unit="",
        sources=("ames/benchmark/smiles_cas_N6512.smi",),
        loader=_load_ames_hansen,
        provenance=(
            "Hansen et al. Ames benchmark (N=6512): an independently assembled "
            "mutagenicity set, used here as a second corpus for the same endpoint."
        ),
        transform="label column used as-is (0/1).",
        aggregation=_MAJORITY,
        benchmark_note=(
            "Independent of the Xu collection, so it supports an external-corpus check "
            "on the same endpoint rather than only an internal split."
        ),
    ),
    CurationSpec(
        name="bbb_penetration",
        task_type=TaskType.BINARY,
        unit="",
        sources=("bbb/bbb_martins.tab",),
        loader=_load_bbb_martins,
        provenance=(
            "Martins et al. blood-brain-barrier penetration set: binary BBB+ / BBB- "
            "label per compound."
        ),
        transform="label column used as-is (0/1).",
        aggregation=_MAJORITY,
        benchmark_note="The collection behind TDC's BBB_Martins benchmark. " + _ROW_COUNT_CAVEAT,
    ),
    CurationSpec(
        name="bbb_penetration_b3db",
        task_type=TaskType.BINARY,
        unit="",
        sources=("bbb/classification_extended_test.csv",),
        loader=_load_bbb_b3db,
        provenance=(
            "B3DB blood-brain-barrier database, classification subset: a larger, "
            "independently curated BBB set."
        ),
        transform="value column used as-is (0/1).",
        aggregation=_MAJORITY,
        benchmark_note="Independent of the Martins set; supports an external-corpus check.",
    ),
    CurationSpec(
        name="lipophilicity_logd74",
        task_type=TaskType.REGRESSION,
        unit="log D (octanol/water, pH 7.4)",
        sources=("logd/LogD_AZ_raw_data.csv",),
        loader=_load_lipophilicity_az,
        provenance=(
            "AstraZeneca LogD7.4 measurements deposited in ChEMBL: octanol/water "
            "distribution coefficient at pH 7.4."
        ),
        transform=(
            "AZ_LogD7.4 used directly. The SLogD column in the same file is a "
            "prediction and is never read."
        ),
        aggregation=_MEDIAN,
        benchmark_note=(
            "The collection behind TDC's Lipophilicity_AstraZeneca benchmark. " + _ROW_COUNT_CAVEAT
        ),
    ),
    CurationSpec(
        name="aqueous_solubility_esol",
        task_type=TaskType.REGRESSION,
        unit="log S (mol/L)",
        sources=("solubility/delaney 2004.txt",),
        loader=_load_esol_delaney,
        provenance="Delaney (2004) ESOL set: measured aqueous solubility as log mol/L.",
        transform=(
            "measured log(solubility:mol/L) used directly. The ESOL predicted column "
            "in the same file is a model output and is never read."
        ),
        aggregation=_MEDIAN,
        benchmark_note=(
            "ESOL/Delaney is a long-standing solubility benchmark, so published errors "
            "are a reference point. " + _ROW_COUNT_CAVEAT
        ),
    ),
    CurationSpec(
        name="aqueous_solubility_ons",
        task_type=TaskType.REGRESSION,
        unit="log S (mol/L)",
        sources=("solubility/water_solubility_data.csv",),
        loader=_load_aqueous_ons,
        provenance=(
            "Open Notebook Science aqueous solubility challenge compilation, with "
            "per-record literature references."
        ),
        transform="LogS used directly.",
        aggregation=_MEDIAN,
        benchmark_note="Independent of ESOL; supports an external-corpus check.",
    ),
    CurationSpec(
        name="logd_chembl",
        task_type=TaskType.REGRESSION,
        unit="log D",
        sources=("logd/chembl_logd_raw_data.csv",),
        loader=_load_logd_chembl,
        provenance=(
            "ChEMBL LogD measurements across many publications, each carrying its document year."
        ),
        transform=(
            "exact ('=') measurements only, restricted to -5..10 log units. Censored "
            "rows ('>', '<', '>=') are dropped, not treated as their bound."
        ),
        aggregation=_MEDIAN_DATED,
        temporal=True,
    ),
    CurationSpec(
        name="plasma_protein_binding",
        task_type=TaskType.REGRESSION,
        unit="% bound",
        sources=("ppb/chembl_ppb_raw_data.csv",),
        loader=_load_ppb_chembl,
        provenance="ChEMBL plasma protein binding measurements reported as percent bound.",
        transform=(
            "exact ('=') measurements in % only, restricted to 0..100. The two rows "
            "reported in mg/ml and ug/ml are a different quantity and are dropped."
        ),
        aggregation=_MEDIAN_DATED,
        temporal=True,
    ),
    CurationSpec(
        name="clearance_invivo",
        task_type=TaskType.REGRESSION,
        unit="log10 mL/min/kg",
        sources=("cl/chembl_cl_raw_data.csv",),
        loader=_load_clearance_chembl,
        provenance="ChEMBL whole-body clearance measurements in mL/min/kg.",
        transform=(
            "mL/min/kg only, log10-transformed. The mL/min/g rows in the same file are "
            "microsomal intrinsic clearance -- a different quantity -- and are dropped."
        ),
        aggregation="median of the log10 values per structure; earliest year as the date.",
        temporal=True,
    ),
    CurationSpec(
        name="aqueous_solubility_chembl",
        task_type=TaskType.REGRESSION,
        unit="log S (mol/L)",
        sources=("solubility/chembl_sol_raw_data.csv",),
        loader=_load_solubility_chembl,
        provenance="ChEMBL solubility measurements reported in nM.",
        transform=(
            "exact ('=') measurements in nM only, converted to log10 mol/L. The ug/mL "
            "rows need a per-record molecular weight to convert and are dropped rather "
            "than mixed into the same column."
        ),
        aggregation=_MEDIAN_DATED,
        temporal=True,
    ),
    CurationSpec(
        name="cyp3a4_inhibition",
        task_type=TaskType.REGRESSION,
        unit="pIC50",
        sources=("cyp/chembl_cyp_raw_data.csv",),
        loader=_cyp_loader("CYP3A4"),
        provenance="ChEMBL CYP3A4 inhibition IC50 values, selected by assay description.",
        transform="exact ('=') IC50 in nM, converted to pIC50 = 9 - log10(IC50 nM).",
        aggregation=_MEDIAN_DATED,
        temporal=True,
    ),
    CurationSpec(
        name="cyp2d6_inhibition",
        task_type=TaskType.REGRESSION,
        unit="pIC50",
        sources=("cyp/chembl_cyp_raw_data.csv",),
        loader=_cyp_loader("CYP2D6"),
        provenance="ChEMBL CYP2D6 inhibition IC50 values, selected by assay description.",
        transform="exact ('=') IC50 in nM, converted to pIC50 = 9 - log10(IC50 nM).",
        aggregation=_MEDIAN_DATED,
        temporal=True,
    ),
    CurationSpec(
        name="cyp2c9_inhibition",
        task_type=TaskType.REGRESSION,
        unit="pIC50",
        sources=("cyp/chembl_cyp_raw_data.csv",),
        loader=_cyp_loader("CYP2C9"),
        provenance="ChEMBL CYP2C9 inhibition IC50 values, selected by assay description.",
        transform="exact ('=') IC50 in nM, converted to pIC50 = 9 - log10(IC50 nM).",
        aggregation=_MEDIAN_DATED,
        temporal=True,
    ),
)

SPECS_BY_NAME: dict[str, CurationSpec] = {spec.name: spec for spec in SPECS}
