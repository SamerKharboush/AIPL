"""DVC's file hash and the dataset digest are complementary, not redundant.

A corpus is pinned twice: by DVC at the byte level and by ``dataset_digest`` at the
content level.  Reversing the data rows must change the first and leave the second
unchanged; a test that checked only one of them would not see the difference.

The property is checked on a corpus this module writes itself, so it runs everywhere.
It deliberately does **not** depend on ``data/raw``: that path is DVC-tracked and
therefore git-ignored (see the DVC-generated ``data/.gitignore``), so it is absent from a
fresh clone and absent in CI, where the DVC cache and remote are git-ignored too and
nothing can restore it.  An earlier version of this test read that file directly and
passed only on a machine that happened to have it.  The real pinned corpus is still
checked, as a second test that skips when it is not materialised.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from admet_campaign.sources import LocalCsvSource
from admet_models.types import TaskType
from trustbioeval.digest import dataset_digest

_TRACKED_CSV = Path(__file__).resolve().parents[1] / "data" / "raw" / "synthetic_pipeline_smoke.csv"

_SELF_CONTAINED_CSV = b"smiles,label\nc1ccccc1,0\nCCO,1\nCC(=O)O,0\n"
"""Three data rows: enough that reversing them is a real permutation."""


def _file_hash(data: bytes) -> str:
    """The same byte-level MD5 DVC records for a file, computed without DVC."""
    return hashlib.md5(data).hexdigest()


def _content_digest(path: Path) -> str:
    """The order-independent digest, computed from the parsed corpus rows."""
    source = LocalCsvSource(
        path, endpoint_name="synthetic_pipeline_smoke", task_type=TaskType.BINARY
    )
    return dataset_digest(source.fetch().rows).hexdigest


def _assert_complementary(original: bytes, tmp_path: Path) -> None:
    """Permuting rows must move the byte hash and leave the content digest fixed."""
    rows = original.splitlines(keepends=True)
    assert len(rows) > 2, "need a header and at least two data rows to permute"
    reversed_bytes = rows[0] + b"".join(reversed(rows[1:]))
    assert reversed_bytes != original, "the permutation must actually change the bytes"

    first = tmp_path / "original.csv"
    second = tmp_path / "reversed_rows.csv"
    first.write_bytes(original)
    second.write_bytes(reversed_bytes)

    assert _file_hash(reversed_bytes) != _file_hash(original)
    assert _content_digest(second) == _content_digest(first)


def test_row_permutation_changes_the_file_hash_but_not_the_dataset_digest(
    tmp_path: Path,
) -> None:
    _assert_complementary(_SELF_CONTAINED_CSV, tmp_path)


@pytest.mark.skipif(
    not _TRACKED_CSV.exists(),
    reason=(
        "data/raw is DVC-tracked and git-ignored, so it is absent from a fresh clone; "
        "the same property is covered unconditionally by the self-contained test above"
    ),
)
def test_the_property_also_holds_for_the_real_dvc_pinned_corpus(tmp_path: Path) -> None:
    _assert_complementary(_TRACKED_CSV.read_bytes(), tmp_path)
