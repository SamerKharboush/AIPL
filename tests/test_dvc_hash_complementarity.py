"""DVC's file hash and the dataset digest are complementary, not redundant.

The tracked CSV is pinned by DVC at the byte level and by ``dataset_digest`` at the
content level.  Reversing the data rows must change the first and leave the second
unchanged; a test that only checked one of them would not see the difference.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from admet_campaign.sources import LocalCsvSource
from admet_models.types import TaskType
from trustbioeval.digest import dataset_digest

_TRACKED_CSV = Path(__file__).resolve().parents[1] / "data" / "raw" / "synthetic_pipeline_smoke.csv"


def _file_hash(path: Path) -> str:
    """The same byte-level MD5 DVC records for a file, computed without DVC."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def _content_digest(path: Path) -> str:
    """The order-independent digest, computed from the parsed corpus rows."""
    source = LocalCsvSource(
        path, endpoint_name="synthetic_pipeline_smoke", task_type=TaskType.BINARY
    )
    return dataset_digest(source.fetch().rows).hexdigest


def test_row_permutation_changes_the_file_hash_but_not_the_dataset_digest(
    tmp_path: Path,
) -> None:
    raw = _TRACKED_CSV.read_bytes().splitlines(keepends=True)
    assert len(raw) > 2, "the tracked fixture needs a header and at least two data rows"
    reordered = tmp_path / "reversed_rows.csv"
    reordered.write_bytes(raw[0] + b"".join(reversed(raw[1:])))

    assert _file_hash(reordered) != _file_hash(_TRACKED_CSV)
    assert _content_digest(reordered) == _content_digest(_TRACKED_CSV)
