"""Synthetic campaign fixtures.  Nothing here is named after a real ADMET endpoint.

A modest set of real ring systems is decorated programmatically with a fixed set of
substituents; every generated SMILES must parse and standardize through ``chemops``.
The corpus is stratified by measured Bemis-Murcko scaffold so the split guards are
exercised against whole distinct scaffolds, not an acyclic soup.  Labels are a
deterministic function of the standardized structure plus a little seeded noise.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from admet_campaign.sources import CorpusRecord, CorpusRow
from admet_models.types import TaskType
from chemops.identity import structure_key
from chemops.scaffolds import bemis_murcko_scaffold
from chemops.standardize import standardize
from chemops.types import _Accepted
from trustbioeval.digest import dataset_digest

if TYPE_CHECKING:
    from collections.abc import Sequence
    from os import PathLike

    from chemops.types import StandardizedStructure

_BASE_DATE_ORDINAL = date(2020, 1, 1).toordinal()

# Each template is one ring system with a free attachment point.  Decoration is
# programmatic: 30 ring systems x 18 substituents = 540 generated SMILES.
_CORE_TEMPLATES: tuple[str, ...] = (
    "{s}c1ccccc1",
    "{s}c1ccccn1",
    "{s}c1cccnc1",
    "{s}c1ccncc1",
    "{s}c1nccnc1",
    "{s}c1cnccn1",
    "{s}c1ccnnc1",
    "{s}c1cccs1",
    "{s}c1ccco1",
    "{s}c1cc[nH]c1",
    "{s}c1ncc[nH]1",
    "{s}c1cn[nH]c1",
    "{s}c1ccc2ccccc2c1",
    "{s}c1ccc2[nH]ccc2c1",
    "{s}c1ccc2ncccc2c1",
    "{s}c1ccc2cnccc2c1",
    "{s}c1ccc2[nH]cnc2c1",
    "{s}c1ccc2occc2c1",
    "{s}c1ccc2sccc2c1",
    "{s}C1CCNCC1",
    "{s}C1CNCCN1",
    "{s}C1CCOCC1",
    "{s}C1CSCCN1",
    "{s}C1CCNC1",
    "{s}C1CCCO1",
    "{s}C1CCCCC1",
    "{s}C1CCCC1",
    "{s}C1CCCCCC1",
    "{s}C1CCC2CCCCC2C1",
    "{s}C1CC2CCC1CC2",
)

_DECORATIONS: tuple[str, ...] = (
    "C",
    "CC",
    "CCC",
    "C(C)C",
    "CCCC",
    "OC",
    "OCC",
    "N",
    "NC",
    "N(C)C",
    "F",
    "Cl",
    "Br",
    "N#CC",
    "C(=O)O",
    "C(=O)N",
    "FC(F)(F)C",
    "S(=O)(=O)N",
)

_SIGNAL_TOKENS: tuple[str, ...] = ("F", "Cl", "Br", "N#C", "C(=O)", "S(=O)")

_N_SCAFFOLDS = 20
"""Scaffold groups used by a corpus; 20 groups x 8 rows keeps every split bucket whole."""


def _generated_pool() -> tuple[tuple[str, StandardizedStructure], ...]:
    """Generate and validate every decorated SMILES.  A bad decoration fails loudly."""
    out: list[tuple[str, StandardizedStructure]] = []
    for template in _CORE_TEMPLATES:
        for decoration in _DECORATIONS:
            smiles = template.format(s=decoration)
            result = standardize(smiles)
            if not isinstance(result, _Accepted):
                raise AssertionError(
                    f"synthetic decoration failed chemops standardization: {smiles!r}: "
                    f"{result.reason.value} ({result.message})"
                )
            out.append((smiles, result.structure))
    return tuple(out)


@lru_cache(maxsize=1)
def _pool_by_scaffold() -> tuple[tuple[str, tuple[tuple[str, str], ...]], ...]:
    """Dedup by Structure Key, then group by measured Bemis-Murcko scaffold.

    Each group holds ``(input SMILES, standardized SMILES)`` pairs.  Groups and their
    members are ordered deterministically; no ``set`` iteration reaches the corpus.
    """
    seen: set[tuple[str, str]] = set()
    groups: dict[str, list[tuple[str, str]]] = {}
    for smiles, structure in _generated_pool():
        key = structure_key(structure)
        identity = (key.full, key.skeleton)
        if identity in seen:
            continue
        seen.add(identity)
        scaffold = bemis_murcko_scaffold(structure)
        if not scaffold:
            raise AssertionError(f"acyclic SMILES in the synthetic pool: {smiles!r}")
        groups.setdefault(scaffold, []).append((smiles, structure.smiles))
    ordered = tuple(sorted(groups.items(), key=lambda item: item[0]))
    chosen = ordered[:_N_SCAFFOLDS]
    if len(chosen) < _N_SCAFFOLDS:
        raise AssertionError(f"synthetic pool has only {len(chosen)} distinct scaffolds")
    return tuple((scaffold, tuple(members)) for scaffold, members in chosen)


def pool_statistics() -> tuple[int, float]:
    """Measured diversity of the generated pool: distinct scaffolds, acyclic fraction."""
    pool = _generated_pool()
    scaffolds = {bemis_murcko_scaffold(structure) for _, structure in pool}
    acyclic = sum(not bemis_murcko_scaffold(structure) for _, structure in pool)
    return len(scaffolds), acyclic / len(pool)


def _signal(standardized_smiles: str) -> float:
    """Deterministic structure-derived signal for the synthetic label.

    Decoration tokens carrying halogens, nitriles, carbonyls or sulfonamides are the
    positive class.  The same decorations occur on every scaffold, so a scaffold-split
    test set still contains both classes and a model trained on other scaffolds can
    learn the signal from the fingerprint bits those decorations produce.
    """
    return float(any(token in standardized_smiles for token in _SIGNAL_TOKENS))


def synthetic_corpus(
    *,
    seed: int,
    n_rows: int,
    task_type: TaskType,
    with_dates: bool = True,
) -> CorpusRecord:
    """Build a scaffold-stratified labelled corpus with seeded labels and dates.

    Rows are grouped by scaffold and dates increase across those groups, so a temporal
    split also separates whole scaffolds.  ``n_rows`` is allocated evenly across the
    scaffold groups; with 160 rows (20 groups x 8) and the campaign's default fractions
    every bucket is non-empty and no scaffold crosses a boundary.
    """
    groups = _pool_by_scaffold()
    capacity = sum(len(members) for _, members in groups)
    if n_rows > capacity:
        raise ValueError(f"requested {n_rows} rows but the synthetic pool has {capacity}")
    if n_rows < len(groups):
        raise ValueError(f"requested {n_rows} rows: need at least one per scaffold group")

    rng = np.random.default_rng(seed)
    smiles: list[str] = []
    signals: list[float] = []
    base, extra = divmod(n_rows, len(groups))
    for group_index, (_, members) in enumerate(groups):
        take = base + (1 if group_index < extra else 0)
        positive = [m for m in members if _signal(m[1]) == 1.0]
        negative = [m for m in members if _signal(m[1]) == 0.0]
        n_positive = take // 2 + (1 if take % 2 and group_index % 2 == 0 else 0)
        n_negative = take - n_positive
        if len(positive) < n_positive or len(negative) < n_negative:
            raise AssertionError("synthetic scaffold group cannot supply a balanced sample")
        pos_idx = sorted(rng.choice(len(positive), size=n_positive, replace=False))
        neg_idx = sorted(rng.choice(len(negative), size=n_negative, replace=False))
        picked = [positive[int(i)] for i in pos_idx] + [negative[int(i)] for i in neg_idx]
        for input_smiles, standardized_smiles in picked:
            smiles.append(input_smiles)
            signals.append(_signal(standardized_smiles))

    if task_type is TaskType.BINARY:
        labels = np.asarray(signals, dtype=np.float64)
        flipped = rng.random(n_rows) < 0.03
        labels[flipped] = 1.0 - labels[flipped]
    elif task_type is TaskType.REGRESSION:
        labels = np.asarray(signals, dtype=np.float64) + rng.normal(0.0, 0.05, size=n_rows)
    else:
        raise ValueError(f"unsupported task type: {task_type!r}")
    return _finish(smiles, labels, with_dates, task_type)


def _finish(
    smiles: list[str],
    labels: np.ndarray,
    with_dates: bool,
    task_type: TaskType,
) -> CorpusRecord:
    rows = tuple(
        CorpusRow(
            smiles=smiles[i],
            label=float(labels[i]),
            date=date.fromordinal(_BASE_DATE_ORDINAL + i).isoformat() if with_dates else None,
        )
        for i in range(len(smiles))
    )
    endpoint_name = "synthetic_binary" if task_type is TaskType.BINARY else "synthetic_regression"
    return CorpusRecord(
        endpoint_name=endpoint_name,
        task_type=task_type,
        rows=rows,
        digest=dataset_digest(rows),
    )


def corpus_with_crossing(corpus: CorpusRecord, *, n_copies: int) -> CorpusRecord:
    """Plant a train/test Structure Key crossing by repeating one structure in many rows.

    Copies are spread across the whole date range so a temporal split sees the donor on
    both sides of the boundary.  The gate must refuse this corpus.
    """
    donor = corpus.rows[0].smiles
    half = n_copies // 2
    indices = set(range(half)) | set(range(len(corpus.rows) - half, len(corpus.rows)))
    rows = tuple(
        CorpusRow(smiles=donor if i in indices else row.smiles, label=row.label, date=row.date)
        for i, row in enumerate(corpus.rows)
    )
    return replace(corpus, rows=rows, digest=dataset_digest(rows))


def write_corpus_csv(path: str | PathLike[str], corpus: CorpusRecord | Sequence[CorpusRow]) -> Path:
    """Write a corpus (or a permutation of its rows) to CSV."""
    target = Path(path)
    rows = corpus.rows if isinstance(corpus, CorpusRecord) else corpus
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["smiles", "label", "date"])
        for row in rows:
            writer.writerow([row.smiles, row.label, row.date or ""])
    return target
