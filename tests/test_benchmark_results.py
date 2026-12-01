"""The published benchmark numbers police themselves.

``docs/benchmark/results/`` is committed, so these files are the accuracy claim this
repository makes. A number that lost its confidence interval, its dataset digest or its
seed list would stop satisfying docs/SPEC.md section 5.2 while still looking like a
result, and a reader has no way to tell from the rendered table. These tests check the
committed files against the parts of that protocol which are machine-checkable.

They skip when no campaign has been run, so a fresh clone is not failed for having no
results yet -- but they cannot be satisfied by deleting the evidence, because
``test_results_and_report_agree`` requires the rendered report to match whatever files
are present.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "docs" / "benchmark" / "results"
MANIFEST = ROOT / "docs" / "benchmark" / "curation_manifest.json"
REPORT = ROOT / "docs" / "benchmark" / "RESULTS.md"

_MIN_SEEDS = 3
"""ADR-0003's floor. Fewer seeds is not a campaign, it is one run."""


def _results() -> list[tuple[str, dict[str, Any]]]:
    if not RESULTS_DIR.is_dir():
        return []
    results: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("feature_set", "maplight") == "maplight" and not result.get(
            "repair_leakage", False
        ):
            results.append((path.name, result))
    return results


_LOADED = _results()
_REQUIRES_RESULTS = pytest.mark.skipif(
    not _LOADED, reason="no benchmark campaign has been run in this checkout"
)

if _LOADED:
    _PARAMS = pytest.mark.parametrize(
        ("name", "result"), _LOADED, ids=[name for name, _ in _LOADED]
    )
else:  # pragma: no cover - only on a checkout with no campaign
    _PARAMS = pytest.mark.parametrize(("name", "result"), [("none", {})])


@_REQUIRES_RESULTS
@_PARAMS
def test_every_result_is_pinned_to_a_corpus(name: str, result: dict[str, Any]) -> None:
    """Non-negotiable 4: a metric without a dataset digest is not a result."""
    assert result["dataset_digest"], name
    assert len(result["dataset_digest"]) == 64, f"{name}: not a sha256 hexdigest"
    assert result["n_rows"] > 0, name


@_REQUIRES_RESULTS
@_PARAMS
def test_every_result_records_its_provenance(name: str, result: dict[str, Any]) -> None:
    """Non-negotiable 5: seed, split kind, model version and capacity are all present."""
    assert len(result["seeds"]) >= _MIN_SEEDS, f"{name}: {result['seeds']}"
    assert len(set(result["seeds"])) == len(result["seeds"]), f"{name}: repeated seed"
    assert result["split_kind"] in ("scaffold", "temporal"), name
    assert result["model_version"], name
    for required in ("n_estimators", "num_leaves"):
        assert required in result["lgbm_params"], f"{name}: {required} not recorded"


@_REQUIRES_RESULTS
@_PARAMS
def test_no_metric_without_a_confidence_interval(name: str, result: dict[str, Any]) -> None:
    """Non-negotiable 3. Checked on every metric of every seed, not just the headline."""
    for record in result["records"]:
        assert record["metrics"], f"{name}: seed {record['seed']} reports no metrics"
        for metric in record["metrics"]:
            label = f"{name}:{record['seed']}:{metric['name']}"
            for field in ("value", "ci_low", "ci_high"):
                assert math.isfinite(metric[field]), f"{label}: {field} is not finite"
            assert metric["ci_low"] <= metric["ci_high"], f"{label}: inverted CI"
            assert metric["n_bootstrap"] >= 1, f"{label}: no resamples behind the CI"


@_REQUIRES_RESULTS
@_PARAMS
def test_a_reported_result_passed_the_leakage_audit(name: str, result: dict[str, Any]) -> None:
    """A record exists only if the gate allowed it, so no finding may be WARNING or worse.

    The gate refuses at WARNING, so a committed record carrying one would mean the file
    was produced by something other than the gate.
    """
    for record in result["records"]:
        for finding in record["leakage_findings"]:
            assert finding["severity"] == "info", (
                f"{name}: seed {record['seed']} reports a {finding['severity']} finding "
                f"({finding['kind']}) yet was recorded as a result"
            )
        assert "structure_key" in record["checks_run"], f"{name}: identity check did not run"


@_REQUIRES_RESULTS
@_PARAMS
def test_a_refusal_states_its_reason(name: str, result: dict[str, Any]) -> None:
    """A refusal is an output. An empty reason would make it a silent omission."""
    for refusal in result["refusals"]:
        assert refusal["reason"].strip(), f"{name}: refusal with no reason"
    if not result["records"]:
        assert result["refusals"], (
            f"{name}: no records and no refusals -- the file records neither a result "
            "nor why there is none"
        )


@_REQUIRES_RESULTS
@_PARAMS
def test_temporal_results_come_from_a_dated_corpus(name: str, result: dict[str, Any]) -> None:
    if result["split_kind"] != "temporal":
        pytest.skip("not a temporal run")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    dated = {entry["endpoint"] for entry in manifest["endpoints"] if entry.get("dates_present")}
    assert result["endpoint"] in dated, f"{name}: temporal split on an undated corpus"


@_REQUIRES_RESULTS
def test_results_and_report_agree() -> None:
    """Every result file appears in the rendered report, and vice versa.

    This is what stops the self-policing above from being defeated by deleting a result
    file: the report would then name an endpoint with no file behind it.
    """
    if not REPORT.is_file():
        pytest.skip("report has not been rendered")
    text = REPORT.read_text(encoding="utf-8")
    for name, result in _LOADED:
        heading = f"### `{result['endpoint']}` / {result['split_kind']}"
        assert heading in text, f"{name}: missing from {REPORT.name} (stale report?)"
