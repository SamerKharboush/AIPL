"""Run the whole benchmark campaign, one subprocess per endpoint and split kind.

    uv run python -m scripts.benchmark_all

Every endpoint in the manifest is scored on a scaffold split, and every endpoint that
carries dates is additionally scored on a temporal split. Each run is a separate
process, so a corpus that exhausts memory or raises cannot take the rest of the campaign
with it, and a re-run skips the endpoints that already have a result file.

A run that fails is recorded and the campaign continues. The failures are printed
together at the end and are not silently dropped -- an endpoint missing from the report
because its run died is indistinguishable, in the report alone, from one that was never
requested.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from scripts.benchmark import MANIFEST, result_path


def _planned(manifest_path: Path) -> list[tuple[str, str]]:
    """Plan the runs smallest corpus first.

    The order matters because this campaign gets interrupted. A run can be stopped by
    the machine running short of memory, and the cost of that is whatever had not been
    written yet. Going smallest-first banks the most completed endpoints per hour
    survived, and leaves the one corpus most likely to be killed -- the largest -- for
    last, where it costs the least.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = sorted(
        manifest["endpoints"],
        key=lambda entry: entry["rows"]["final_structures"],
    )
    plan: list[tuple[str, str]] = []
    for entry in entries:
        plan.append((entry["endpoint"], "scaffold"))
        if entry.get("dates_present"):
            plan.append((entry["endpoint"], "temporal"))
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--max-selection-rows", type=int, default=4000)
    parser.add_argument(
        "--feature-set",
        choices=("maplight", "ecfp"),
        default="maplight",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-run endpoints that already have a result file",
    )
    parser.add_argument("--no-track", action="store_true")
    parser.add_argument(
        "--repair-leakage",
        action="store_true",
        help="run the explicitly repaired comparison; results are stored separately",
    )
    args = parser.parse_args()

    if not MANIFEST.is_file():
        raise SystemExit(f"no manifest at {MANIFEST}; run `python -m scripts.curate` first")

    plan = _planned(MANIFEST)
    print(f"planned: {len(plan)} run(s)")
    failures: list[tuple[str, str, int]] = []
    skipped = 0
    started_all = time.monotonic()

    for endpoint, split in plan:
        out = result_path(
            endpoint,
            split,
            feature_set=args.feature_set,
            repair_leakage=args.repair_leakage,
        )
        if out.is_file() and not args.force:
            print(f"-- skip {endpoint}/{split} (already has {out.name})")
            skipped += 1
            continue
        command = [
            sys.executable,
            "-u",
            "-m",
            "scripts.benchmark",
            "--endpoint",
            endpoint,
            "--split",
            split,
            "--n-bootstrap",
            str(args.n_bootstrap),
            "--max-selection-rows",
            str(args.max_selection_rows),
            "--feature-set",
            args.feature_set,
        ]
        if args.no_track:
            command.append("--no-track")
        if args.repair_leakage:
            command.append("--repair-leakage")
        started = time.monotonic()
        completed = subprocess.run(command, check=False)
        elapsed = time.monotonic() - started
        if completed.returncode != 0:
            print(
                f"!! {endpoint}/{split} FAILED (exit {completed.returncode}) after {elapsed:.0f}s"
            )
            failures.append((endpoint, split, completed.returncode))
        else:
            print(f"-- {endpoint}/{split} done in {elapsed:.0f}s")

    total = time.monotonic() - started_all
    done = len(plan) - len(failures) - skipped
    print(
        f"\ncampaign finished in {total / 60:.0f} min: {done} run(s) completed, "
        f"{skipped} skipped, {len(failures)} failed"
    )
    for endpoint, split, code in failures:
        print(f"  FAILED {endpoint}/{split} exit {code}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
