"""Curate the raw third-party corpora into pinned endpoint CSVs.

    uv run python -m scripts.curate --raw-root <dir>

Writes one ``smiles,label[,date]`` CSV per endpoint into ``data/raw`` and a manifest
into ``docs/benchmark/curation_manifest.json``. The CSVs are DVC-tracked and never
committed; the manifest is committed, because it is the provenance record that ties a
reported number to a corpus.

Re-running on the same raw files reproduces the same CSVs and the same digests.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.curation.build import curate_all

_DEFAULT_RAW_ROOT = Path.home() / "Documents" / "GitHub" / "raw_data"
_DEFAULT_OUT = Path("data") / "raw"
_DEFAULT_MANIFEST = Path("docs") / "benchmark" / "curation_manifest.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=_DEFAULT_RAW_ROOT,
        help="directory holding the raw corpora (default: %(default)s)",
    )
    parser.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT)
    parser.add_argument("--manifest", type=Path, default=_DEFAULT_MANIFEST)
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="curate only these endpoint names (default: all)",
    )
    args = parser.parse_args()

    if not args.raw_root.is_dir():
        parser.error(f"raw root does not exist: {args.raw_root}")

    outcomes = curate_all(
        args.raw_root,
        args.out_dir,
        args.manifest,
        only=args.only,
    )

    width = max(len(outcome.name) for outcome in outcomes)
    print(f"{'endpoint':<{width}}  {'task':<10} {'rows':>7} {'dropped':>8}  digest")
    for outcome in outcomes:
        dropped = outcome.n_rejected + outcome.n_label_conflicts_dropped
        print(
            f"{outcome.name:<{width}}  {outcome.task_type:<10} "
            f"{outcome.n_structures:>7} {dropped:>8}  {outcome.digest[:12]}"
        )
    print(f"\nmanifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
