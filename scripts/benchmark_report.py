"""Aggregate the per-endpoint benchmark results into one report.

    uv run python -m scripts.benchmark_report

Reads the default MapLight, unrepaired result records written by :mod:`scripts.benchmark`
and writes ``docs/benchmark/RESULTS.md``. Isolated ECFP and repair experiments are excluded
so they cannot silently change the benchmark table. It computes nothing: every value it
prints was produced by ``trustbioeval.gate.evaluate`` and is copied through with its
confidence interval attached.

On the reference points
-----------------------
Several of these corpora are the collections behind published benchmarks, so published
scores are useful context. They are **not** presented as a head-to-head comparison, and
the report says so in the table itself, because:

* the row counts differ -- standardization drops molecules the published split kept, and
  skeleton-level deduplication collapses stereoisomer and tautomer pairs that the
  published split counted separately;
* the published numbers come from third-party snapshots and papers rather than a live
  leaderboard read, so they may be stale;
* a leaderboard entry is tuned against that leaderboard's split, while the numbers here
  come from a split chosen before any model was fitted.

A reader who wants a like-for-like score has to run the published split itself. Printing
a "we beat X" delta from numbers this incomparable would be the single easiest way to
make this whole report untrustworthy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RESULTS_DIR = Path("docs") / "benchmark" / "results"
MANIFEST = Path("docs") / "benchmark" / "curation_manifest.json"
OUT = Path("docs") / "benchmark" / "RESULTS.md"

PRIMARY: dict[str, str] = {"binary": "auroc", "regression": "mae"}


@dataclass(frozen=True)
class Reference:
    """A published score for the benchmark a corpus underlies."""

    benchmark: str
    metric: str
    value: str
    model: str
    source: str
    retrieved: str


# Reference points gathered 2026-11-26 from third-party aggregators and papers, not from
# a live leaderboard read.  Each carries its source so a reader can re-check it.
REFERENCES: dict[str, tuple[Reference, ...]] = {
    "bbb_penetration": (
        Reference(
            benchmark="TDC BBB_Martins",
            metric="AUROC",
            value="0.924",
            model="MiniMol (rank 1 in snapshot)",
            source="benchmarklist.com/benchmarks/tdc_bbb_martins/",
            retrieved="2026-05-28 snapshot",
        ),
        Reference(
            benchmark="TDC BBB_Martins",
            metric="AUROC",
            value="0.916",
            model="MapLight",
            source="benchmarklist.com/benchmarks/tdc_bbb_martins/",
            retrieved="2026-05-28 snapshot",
        ),
        Reference(
            benchmark="TDC BBB_Martins",
            metric="AUROC",
            value="0.821",
            model="Chemprop",
            source="benchmarklist.com/benchmarks/tdc_bbb_martins/",
            retrieved="2026-05-28 snapshot",
        ),
    ),
    "ames_mutagenicity": (
        Reference(
            benchmark="TDC AMES",
            metric="AUROC",
            value="0.8723",
            model="best configuration after optimization",
            source="biorxiv.org/content/10.64898/2026.02.26.708193v1",
            retrieved="2026 critical-assessment paper",
        ),
        Reference(
            benchmark="TDC AMES",
            metric="AUROC",
            value="0.837",
            model="ContextPred",
            source="benchmarklist.com/models/contextpred/",
            retrieved="2026-05-28 snapshot",
        ),
    ),
    "lipophilicity_logd74": (
        Reference(
            benchmark="TDC Lipophilicity_AstraZeneca",
            metric="MAE",
            value="0.467",
            model="Chemprop-RDKit",
            source="benchmarklist.com/models/chemprop-rdkit/",
            retrieved="2026-05-28 snapshot",
        ),
        Reference(
            benchmark="TDC Lipophilicity_AstraZeneca",
            metric="MAE",
            value="0.512",
            model="ADMETrix",
            source="benchmarklist.com/models/admetrix/",
            retrieved="2026-05-28 snapshot",
        ),
    ),
}


def _load() -> list[dict[str, Any]]:
    if not RESULTS_DIR.is_dir():
        raise SystemExit(f"no results directory at {RESULTS_DIR}; run scripts.benchmark first")
    results = [
        result
        for path in sorted(RESULTS_DIR.glob("*.json"))
        if (
            (result := json.loads(path.read_text(encoding="utf-8"))).get("feature_set", "maplight")
            == "maplight"
            and not result.get("repair_leakage", False)
        )
    ]
    if not results:
        raise SystemExit(f"no result files in {RESULTS_DIR}")
    return results


def _aggregate(result: dict[str, Any], metric: str) -> dict[str, Any] | None:
    for entry in result["across_seeds"]:
        if entry["metric"] == metric:
            return dict(entry)
    return None


def _first_metric(result: dict[str, Any], metric: str) -> dict[str, Any] | None:
    if not result["records"]:
        return None
    for entry in result["records"][0]["metrics"]:
        if entry["name"] == metric:
            return dict(entry)
    return None


def _ci_cell(result: dict[str, Any], metric: str) -> str:
    """Mean across seeds, with the bootstrap CI of the first seed's own value.

    Two different spreads are in play and they answer different questions: the bootstrap
    CI is the uncertainty of one seed's estimate on its test set, and the across-seed
    range is how much the answer moves when the model is refitted. Both are shown
    rather than blended, because collapsing them would misrepresent either one.
    """
    aggregate = _aggregate(result, metric)
    single = _first_metric(result, metric)
    if aggregate is None or single is None:
        return "--"
    return f"{aggregate['mean']:.4f} [{single['ci_low']:.4f}, {single['ci_high']:.4f}]"


def _seed_cell(result: dict[str, Any], metric: str) -> str:
    aggregate = _aggregate(result, metric)
    if aggregate is None:
        return "--"
    return f"{aggregate['low']:.4f}-{aggregate['high']:.4f}"


def _coverage_cell(result: dict[str, Any]) -> str:
    """The conformal guarantee, labelled with which quantity it actually is.

    The two tasks do not report the same thing and must not share an unlabelled column.
    A binary endpoint reports ``conformal_coverage`` -- the fraction of test rows whose
    true class was in the conformal set, where 0.90 is the target and higher is better.
    A regression endpoint reports ``coverage_error``, which the gate defines as
    ``|empirical coverage - 0.90|``, where lower is better and **the direction is not
    recoverable**: a value of 0.05 could be 85% or 95% coverage. Printing both as a bare
    number in one column would invite reading an interval that is too narrow as a good
    result, so each carries its own suffix.
    """
    if result["task"] == "binary":
        entry = _aggregate(result, "conformal_coverage")
        return "--" if entry is None else f"{entry['mean']:.3f} cov"
    entry = _aggregate(result, "coverage_error")
    return "--" if entry is None else f"{entry['mean']:.3f} dev"


def _worst_class_coverage(result: dict[str, Any]) -> str:
    """The lowest per-class conformal coverage, which is the one that matters.

    ADR-0003 chose Mondrian conformal because marginal coverage hides minority-class
    under-coverage. Reporting only the overall figure here would reintroduce exactly
    that blind spot in the summary table.
    """
    if result["task"] != "binary":
        return "--"
    prefix = "conformal_coverage["
    per_class = [entry for entry in result["across_seeds"] if entry["metric"].startswith(prefix)]
    if not per_class:
        return "--"
    worst = min(per_class, key=lambda entry: entry["mean"])
    label = worst["metric"].split("class=")[1].rstrip("]")
    return f"{worst['mean']:.3f} (class {label})"


def _repair_marker(result: dict[str, Any]) -> str:
    """Mark a repaired (or repair-refused) row so no number looks unrepaired."""
    entries = result.get("repair", {}).get("per_seed", ())
    repaired = sorted(
        {
            int(entry["removed_test_rows"])
            for entry in entries
            if entry.get("applied") and entry.get("status") == "repaired"
        }
    )
    if repaired:
        counts = "/".join(str(value) for value in repaired)
        return f" **REPAIRED: {counts} test row(s) removed**"

    capped = sorted(
        {
            int(entry["candidate_removed_test_rows"])
            for entry in entries
            if entry.get("status") == "cap_refused"
        }
    )
    if capped:
        counts = "/".join(str(value) for value in capped)
        return f" **REPAIR REFUSED: cap ({counts} candidate row(s))**"

    still_dirty = sorted(
        {
            int(entry["removed_test_rows"])
            for entry in entries
            if entry.get("status") == "still_dirty"
        }
    )
    if still_dirty:
        counts = "/".join(str(value) for value in still_dirty)
        return f" **REPAIR REFUSED: still dirty after {counts} row(s) removed**"
    return ""


def _render(results: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    add = lines.append

    add("# Benchmark campaign results")
    add("")
    add(
        "Every number here came from `trustbioeval.gate.evaluate` through "
        "`admet_campaign.runner`, on a split that passed the leakage audit. Each is "
        "tied to a `dataset_digest`, a split kind, three seeds and a resolved "
        "hyperparameter set; `docs/benchmark/results/` holds the full records and "
        "`docs/benchmark/curation_manifest.json` records how each corpus was built."
    )
    add("")
    add(
        "**Point estimate columns carry two spreads.** The bracketed interval is the "
        "bootstrap confidence interval of the first seed's estimate on its own test "
        "set. The seed-range column is how far the value moved across the three seeds. "
        "They measure different things and are never merged."
    )
    add("")
    if any(_repair_marker(result) for result in results):
        add(
            "**Repair markers** identify rows where leaking test rows were removed and the "
            "split was re-audited, or where that repair was refused. Removing test molecules "
            "that had near-twins in training makes the test set harder, not easier. The "
            "removed count and the pre-repair findings are in each result JSON; a "
            "repair-refused row carries no metric."
        )
        add("")

    scaffold = [r for r in results if r["split_kind"] == "scaffold"]
    temporal = [r for r in results if r["split_kind"] == "temporal"]

    for title, group, note in (
        (
            "Scaffold split",
            scaffold,
            "Whole Bemis-Murcko scaffold groups sit on one side of the boundary, with "
            "the rarest scaffolds in test, so the test set measures generalization to "
            "unseen chemistry rather than interpolation within a series.",
        ),
        (
            "Temporal split",
            temporal,
            "Train is the earlier literature and test the later, ordered by the "
            "publication year of the measurement. This is the split that answers "
            '"would this model have been right about what came next", and it is the '
            "one most ADMET papers do not report.",
        ),
    ):
        if not group:
            continue
        add(f"## {title}")
        add("")
        add(note)
        add("")
        add(
            "| Endpoint | Task | Rows | Test | Primary metric | Seed range | "
            "Conformal | Worst class | Capacity |"
        )
        add("|---|---|---|---|---|---|---|---|---|")
        for result in sorted(group, key=lambda r: r["endpoint"]):
            metric = PRIMARY[result["task"]]
            if not result["records"]:
                reasons = {entry["reason"].split(":")[0] for entry in result["refusals"]}
                add(
                    f"| `{result['endpoint']}`{_repair_marker(result)} | {result['task']} | "
                    f"{result['n_rows']} | {result['n_test_rows']} | "
                    f"**refused** | -- | -- | -- | "
                    f"{'; '.join(sorted(reasons)) or '--'} |"
                )
                continue
            capacity = result["lgbm_params"]
            add(
                f"| `{result['endpoint']}`{_repair_marker(result)} | {result['task']} | "
                f"{result['n_rows']} | {result['n_test_rows']} | {metric.upper()} "
                f"{_ci_cell(result, metric)} | {_seed_cell(result, metric)} | "
                f"{_coverage_cell(result)} | {_worst_class_coverage(result)} | "
                f"{capacity.get('n_estimators')}t/{capacity.get('num_leaves')}l |"
            )
        add("")

    add("## Every metric, every endpoint")
    add("")
    for result in sorted(results, key=lambda r: (r["endpoint"], r["split_kind"])):
        add(f"### `{result['endpoint']}` / {result['split_kind']}{_repair_marker(result)}")
        add("")
        unit = f" ({result['unit']})" if result["unit"] else ""
        add(
            f"{result['n_rows']} structures{unit}, digest "
            f"`{result['dataset_digest'][:16]}`, seeds {result['seeds']}, "
            f"{result['n_bootstrap']} bootstrap resamples, capacity "
            f"`{result['lgbm_params']}`."
        )
        add("")
        if result["refusals"]:
            add("**The gate refused this endpoint.** Reasons, verbatim:")
            add("")
            for refusal in result["refusals"]:
                add(f"- seed {refusal['seed']}: {refusal['reason']}")
            add("")
        if result["records"]:
            add("| Metric | Mean across seeds | Bootstrap CI (seed 1) | Seed range |")
            add("|---|---|---|---|")
            for entry in result["across_seeds"]:
                single = _first_metric(result, entry["metric"])
                ci = f"[{single['ci_low']:.4f}, {single['ci_high']:.4f}]" if single else "--"
                add(
                    f"| `{entry['metric']}` | {entry['mean']:.4f} | {ci} | "
                    f"{entry['low']:.4f}-{entry['high']:.4f} |"
                )
            add("")
            findings = result["records"][0]["leakage_findings"]
            audit = ", ".join(result["records"][0]["checks_run"]) or "none"
            add(f"Audit checks run: {audit}.")
            if findings:
                add("")
                for finding in findings:
                    add(f"- `{finding['severity']}` {finding['kind']}: {finding['message']}")
            add("")

    add("## Published reference points")
    add("")
    add(
        "These are **not** like-for-like comparisons and no delta against them is "
        "computed anywhere in this repository. Row counts differ after standardization "
        "and skeleton-level deduplication; the published figures are third-party "
        "snapshots rather than a live leaderboard read; and a leaderboard entry is "
        "tuned against its own split. They are here to put the magnitudes in context."
    )
    add("")
    add("| Our endpoint | Benchmark | Metric | Published | Model | Source |")
    add("|---|---|---|---|---|---|")
    for endpoint, references in sorted(REFERENCES.items()):
        for reference in references:
            add(
                f"| `{endpoint}` | {reference.benchmark} | {reference.metric} | "
                f"{reference.value} | {reference.model} | {reference.source} "
                f"({reference.retrieved}) |"
            )
    add("")
    add(
        "The 2026 critical assessment cited above independently reports leakage and "
        "overfitting concerns in TDC leaderboard entries, with one Lipophilicity result "
        "moving from rank 13 to rank 5 under a stricter protocol. That is the same "
        "failure mode this platform's leakage gate exists to make impossible, which is "
        "a reason to read any leaderboard delta -- including one computed from this "
        "table -- with care."
    )
    add("")
    return "\n".join(lines)


def main() -> int:
    results = _load()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(_render(results), encoding="utf-8")
    gated = sum(1 for r in results if r["records"])
    refused = sum(1 for r in results if not r["records"])
    print(f"wrote {OUT}: {gated} gated result(s), {refused} refused")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
