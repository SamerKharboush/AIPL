"""Dataset sources.  The source decides what corpus a result is pinned to.

``LocalCsvSource`` is real and is the source the campaign will actually use first.
``TDCSource``, ``PolarisSource`` and ``ASAPOpenADMETSource`` are interface-only, in the
same style as ``admet_models.branch_a``: each names exactly what is missing instead of
approximating a download.  No source here fetches from the network.

Digest pinning is the point (docs/SPEC.md non-negotiable 4).  A pinned source refuses a
changed corpus; it never warns and carries on.
"""

from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from admet_models.types import TaskType
from trustbioeval.digest import dataset_digest
from trustbioeval.types import DatasetDigest

if TYPE_CHECKING:
    from os import PathLike
    from typing import Any


class DigestMismatchError(ValueError):
    """A corpus changed under a pinned digest.  Never recoverable by ignoring it."""


@dataclass(frozen=True)
class CorpusRow:
    """One labelled molecule.  ``date`` is optional; temporal splits require it."""

    smiles: str
    label: float
    date: str | None = None


@dataclass(frozen=True)
class CorpusRecord:
    """A fetched corpus, pinned to the content hash of its rows."""

    endpoint_name: str
    task_type: TaskType
    rows: tuple[CorpusRow, ...]
    digest: DatasetDigest


class DatasetSource(ABC):
    """A named, discoverable source of one labelled endpoint corpus."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable endpoint/source name."""

    @abstractmethod
    def fetch(self) -> CorpusRecord:
        """Read the corpus and pin it by digest."""

    @abstractmethod
    def is_available(self) -> bool:
        """Whether ``fetch`` can run here, without trying to run it."""

    @abstractmethod
    def unavailable_reason(self) -> str:
        """Why this source cannot be used, stated verbatim for a report."""


_TDC_MISSING = (
    "TDC corpus not available: pytdc is not an approved dependency and fetching a TDC "
    "dataset requires network access, which this harness does not have. A human must "
    "vendor and pin the dataset before this source can be enabled."
)


class TDCSource(DatasetSource):
    """Interface-only TDC source.  ``fetch`` never approximates a download."""

    def __init__(self, endpoint_name: str, *, task_type: TaskType) -> None:
        self.endpoint_name = endpoint_name
        self.task_type = task_type

    @property
    def name(self) -> str:
        return self.endpoint_name

    def fetch(self) -> CorpusRecord:
        raise NotImplementedError(_TDC_MISSING)

    def is_available(self) -> bool:
        return False

    def unavailable_reason(self) -> str:
        return _TDC_MISSING


_POLARIS_MISSING = (
    "Polaris corpus not available: no approved client package name is known to this "
    "harness (no package is guessed here), and fetching from Polaris requires network "
    "access, which this harness does not have. A human must establish access, then "
    "vendor and pin the corpus before this source can be enabled."
)

_ASAP_OPENADMET_MISSING = (
    "ASAP/OpenADMET temporal blind set not available: no approved client package name "
    "is known to this harness (no package is guessed here), and fetching requires "
    "network access, which this harness does not have. It is a blind challenge set: "
    "labels may not be obtainable at all outside the challenge window, and even if "
    "obtained the terms may forbid redistribution, which conflicts with SPEC.md §2's "
    "exclusion of licence-encumbered training data. A human must settle the access "
    "terms before this source can be enabled."
)


class PolarisSource(DatasetSource):
    """Interface-only Polaris source.  ``fetch`` never approximates a download."""

    def __init__(self, endpoint_name: str, *, task_type: TaskType) -> None:
        self.endpoint_name = endpoint_name
        self.task_type = task_type

    @property
    def name(self) -> str:
        return self.endpoint_name

    def fetch(self) -> CorpusRecord:
        raise NotImplementedError(_POLARIS_MISSING)

    def is_available(self) -> bool:
        return False

    def unavailable_reason(self) -> str:
        return _POLARIS_MISSING


class ASAPOpenADMETSource(DatasetSource):
    """Interface-only ASAP/OpenADMET blind source.  No label or API surface is assumed."""

    def __init__(self, endpoint_name: str, *, task_type: TaskType) -> None:
        self.endpoint_name = endpoint_name
        self.task_type = task_type

    @property
    def name(self) -> str:
        return self.endpoint_name

    def fetch(self) -> CorpusRecord:
        raise NotImplementedError(_ASAP_OPENADMET_MISSING)

    def is_available(self) -> bool:
        return False

    def unavailable_reason(self) -> str:
        return _ASAP_OPENADMET_MISSING


class LocalCsvSource(DatasetSource):
    """A real CSV source: one SMILES column, one label column, optional ISO date column."""

    def __init__(
        self,
        path: str | PathLike[str],
        *,
        endpoint_name: str,
        task_type: TaskType,
        smiles_column: str = "smiles",
        label_column: str = "label",
        date_column: str | None = None,
        expected_digest: str | DatasetDigest | None = None,
    ) -> None:
        self._path = Path(path)
        self.endpoint_name = endpoint_name
        self.task_type = task_type
        self.smiles_column = smiles_column
        self.label_column = label_column
        self.date_column = date_column
        if isinstance(expected_digest, DatasetDigest):
            self._expected_hex: str | None = expected_digest.hexdigest
        elif expected_digest is None:
            self._expected_hex = None
        else:
            self._expected_hex = expected_digest.strip().lower()
            if not self._expected_hex:
                raise ValueError("expected_digest must be a non-empty hexdigest")

    @property
    def name(self) -> str:
        return self.endpoint_name

    @property
    def expected_digest(self) -> str | None:
        return self._expected_hex

    def is_available(self) -> bool:
        return self._path.is_file()

    def unavailable_reason(self) -> str:
        if self.is_available():
            return f"CSV available: {self._path}"
        return f"CSV not found: {self._path}"

    def fetch(self) -> CorpusRecord:
        """Read the CSV, compute its digest, and refuse a mismatch to the pin.

        The digest is computed by ``trustbioeval.digest.dataset_digest`` over the parsed
        rows.  That function sorts row representations before hashing, so a permutation
        of rows does not change the digest; changing one cell does.
        """
        if not self.is_available():
            raise FileNotFoundError(self.unavailable_reason())
        with self._path.open("r", encoding="utf-8", newline="") as handle:
            reader: Any = csv.DictReader(handle)
            fieldnames = reader.fieldnames or ()
            needed = [self.smiles_column, self.label_column]
            if self.date_column is not None:
                needed.append(self.date_column)
            missing = [column for column in needed if column not in fieldnames]
            if missing:
                raise ValueError(f"CSV {self._path} missing column(s): {missing}")

            rows: list[CorpusRow] = []
            for line_no, raw in enumerate(reader, start=2):
                smiles = str(raw[self.smiles_column] or "").strip()
                if not smiles:
                    raise ValueError(f"{self._path}:{line_no}: empty SMILES cell")
                try:
                    label = float(raw[self.label_column])
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{self._path}:{line_no}: label {raw[self.label_column]!r} is not a number"
                    ) from exc
                if self.task_type is TaskType.BINARY and label not in (0.0, 1.0):
                    raise ValueError(
                        f"{self._path}:{line_no}: binary label must be 0 or 1, got {label!r}"
                    )
                date = None
                if self.date_column is not None:
                    date = str(raw[self.date_column] or "").strip()
                    if not date:
                        raise ValueError(f"{self._path}:{line_no}: empty date cell")
                rows.append(CorpusRow(smiles=smiles, label=label, date=date))
        if not rows:
            raise ValueError(f"CSV {self._path} has no data rows")

        digest = dataset_digest(rows)
        if self._expected_hex is not None and digest.hexdigest != self._expected_hex:
            raise DigestMismatchError(
                f"dataset digest mismatch for {self.endpoint_name!r}: "
                f"expected {self._expected_hex}, got {digest.hexdigest}. "
                "The corpus changed under a pinned result; refusing to use it."
            )
        return CorpusRecord(
            endpoint_name=self.endpoint_name,
            task_type=self.task_type,
            rows=tuple(rows),
            digest=digest,
        )
