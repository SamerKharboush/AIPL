"""Markdown rendering of a campaign.  Every table carries its honest status.

The status block is emitted by the rendering function itself.  There is no argument that
can turn it off: a reader must never see a table of harness outputs that looks like a
benchmark result.  Published leaderboard numbers and their deltas are literal markers
until a human fills them from a cited source (SPEC.md §5.2 rule 7).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from admet_campaign.runner import aggregate_seeds
from admet_models.branch_a import BranchAPredictor
from admet_models.branch_c import BranchCPredictor
from admet_models.model_card import generate_model_card
from trustbioeval.types import Severity

if TYPE_CHECKING:
    from admet_campaign.runner import CampaignResult, EndpointRecord, RepairTrace
    from trustbioeval.types import EvaluationResult, MetricValue

_NOT_MEASURED = "NOT YET MEASURED BY US"
_NOT_CITED = "NOT YET CITED FROM A SOURCE"
_NO_DELTA = "NOT COMPUTABLE: no cited published number"

_BANNER: tuple[str, ...] = (
    "> **These are outputs from the campaign records supplied to this renderer.** "
    "A metric row appears only when its split passed the leakage gate; refused runs remain listed.",
    "> This output does not establish that the broader TDC, Polaris or ASAP/OpenADMET campaign "
    "is complete, and it makes no leaderboard comparison.",
    "> No published leaderboard number is cited, so the delta and its cause cannot be computed. "
    "SPEC.md §5 makes no measured-win claim.",
    "> This is a research-screening tool, not a replacement for experimental validation "
    "or clinical assessment.",
)
_CALIBRATION_METRICS = (
    "expected_calibration_error",
    "coverage_error",
    "conformal_coverage",
)


def _format_metric(metric: MetricValue) -> str:
    return (
        f"{metric.value:.6f} "
        f"[{metric.ci_low:.6f}, {metric.ci_high:.6f}] "
        f"(n_bootstrap={metric.n_bootstrap})"
    )


def _calibration_cell(result: EvaluationResult) -> str:
    cells = [
        f"{metric.name}={_format_metric(metric)}"
        for metric in result.metrics
        if metric.name in _CALIBRATION_METRICS
    ]
    return "; ".join(cells) if cells else "NOT REPORTED"


def _leakage_cell(result: EvaluationResult) -> str:
    report = result.leakage_report
    verdict = "clean at warning threshold" if report.is_clean(Severity.WARNING) else "REFUSED"
    checks = ", ".join(report.checks_run) if report.checks_run else "none"
    return f"{verdict}; checks run: {checks}"


def _repair_cell(repair: RepairTrace | None) -> str:
    if repair is None:
        return "not recorded"

    removed = repair.n_test_before - repair.n_test_after if repair.applied else 0
    candidates = len(repair.removed_test_indices)
    reasons = ", ".join(
        f"{reason}={count}" for reason, count in sorted(repair.removed_by_reason.items())
    )
    findings = ", ".join(
        f"{finding.kind}={finding.count} ({finding.severity.value})"
        for finding in repair.pre_repair_findings
    )
    return (
        f"{repair.status}; enabled={str(repair.enabled).lower()}; "
        f"attempted={str(repair.attempted).lower()}; "
        f"applied={str(repair.applied).lower()}; "
        f"removed={removed}/{repair.n_test_before}; candidates={candidates} "
        f"({repair.fraction_removed:.2%}); reasons={reasons or 'none'}; "
        f"pre-repair findings={findings or 'none'}"
    )


def _model_card(record: EndpointRecord) -> str:
    digest = record.result.digest
    return generate_model_card(
        record.result,
        endpoint_name=record.endpoint_name,
        task=record.task,
        model_version=record.model_version,
        lgbm_params=record.lgbm_params,
        training_data=(
            "Harness output on the supplied pinned corpus; this card is not a leaderboard "
            "comparison. "
            f"Dataset Digest `{digest.algorithm}:{digest.hexdigest}` ({digest.n_rows} rows); "
            f"fitted artefact `{record.branch_artifact_version}`."
        ),
        split_kind=record.split_kind,
        uncertainty_method=(
            "Ensemble of LightGBM members (the tree analogue of ADR-0003's ensemble; "
            "not MC dropout). Per-row uncertainty plus conformal sets/intervals from Branch B."
        ),
        calibration=(
            "Mondrian split conformal on a dedicated hold-out split; empirical coverage "
            "reported beside accuracy by the gate."
        ),
        applicability_domain=(
            "kNN Applicability Domain in the Branch-B feature space. Branch-A embedding "
            "space is unavailable, so no Branch-A AD claim is made."
        ),
        limitations=[
            "A gated metric on this corpus does not establish a leaderboard comparison or "
            "broader campaign completion.",
            "Research screening only; not experimental validation or clinical assessment.",
            "Published leaderboard numbers are not cited, so delta and cause are unavailable.",
        ],
        unavailable_branches=[
            ("BranchAPredictor", BranchAPredictor.unavailable_reason()),
            ("BranchCPredictor", BranchCPredictor.unavailable_reason()),
        ],
    )


def render_campaign(campaign: CampaignResult) -> str:
    """Render the campaign, including the non-removable status block and Model Cards."""
    lines: list[str] = ["# Benchmark campaign — harness output only", "", *_BANNER]

    lines += [
        "",
        "## Per-seed gated results",
        "",
        "| Endpoint | Split | Seed | Metric | Our audited value (95% bootstrap CI) | "
        "Published leaderboard | Delta + cause | Dataset Digest | Leakage Report | Repair | "
        "Calibration |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    if campaign.records:
        for record in campaign.records:
            digest_cell = f"`{record.digest.algorithm}:{record.digest.hexdigest}`"
            for metric in record.result.metrics:
                lines.append(
                    f"| {record.endpoint_name} | {record.split_kind} | {record.seed} | "
                    f"{metric.name} | {_format_metric(metric)} | {_NOT_CITED} | "
                    f"{_NO_DELTA} | {digest_cell} | {_leakage_cell(record.result)} | "
                    f"{_repair_cell(record.repair)} | {_calibration_cell(record.result)} |"
                )
    else:
        lines.append(
            f"| _none_ | _none_ | _none_ | _none_ | {_NOT_MEASURED} | {_NOT_CITED} | "
            f"{_NO_DELTA} | _none_ | _none_ | _none_ | _none_ |"
        )

    lines += [
        "",
        "## Aggregate across seeds",
        "",
        "Mean and spread only; no best seed is selected.",
        "",
        "| Endpoint | Split | Metric | Mean | Spread (range) | Std | n seeds |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    grouped: dict[tuple[str, str], list[EndpointRecord]] = {}
    for record in campaign.records:
        grouped.setdefault((record.endpoint_name, record.split_kind), []).append(record)
    if grouped:
        for (endpoint_name, split_kind), records in grouped.items():
            for aggregate in aggregate_seeds(records):
                lines.append(
                    f"| {endpoint_name} | {split_kind} | {aggregate.metric_name} | "
                    f"{aggregate.mean:.6f} | {aggregate.spread:.6f} "
                    f"[{aggregate.low:.6f}, {aggregate.high:.6f}] | "
                    f"{aggregate.std:.6f} | {len(aggregate.values)} |"
                )
    else:
        lines.append("| _none_ | _none_ | _none_ | _none_ | _none_ | _none_ | _none_ |")

    lines += ["", "## Gate refusals", ""]
    if campaign.refusals:
        for refusal in campaign.refusals:
            lines.append(
                f"- **{refusal.endpoint_name}** seed `{refusal.seed}` "
                f"({refusal.split_kind}, digest `{refusal.digest.algorithm}:"
                f"{refusal.digest.hexdigest}`) REFUSED: {refusal.reason}; "
                f"repair: {_repair_cell(refusal.repair)}"
            )
    else:
        lines.append("- None recorded.")

    lines += ["", "## Unavailable sources", ""]
    if campaign.unavailable:
        for source in campaign.unavailable:
            lines.append(f"- **{source.name}**: {source.reason}")
    else:
        lines.append("- None recorded.")

    lines += ["", "## Model Cards (generated from the run artefacts)", ""]
    if campaign.records:
        seen: set[str] = set()
        for record in campaign.records:
            if record.endpoint_name in seen:
                continue
            seen.add(record.endpoint_name)
            lines += [_model_card(record), ""]
    else:
        lines.append("_No Model Card: no endpoint passed the gate._")
    return "\n".join(lines).rstrip() + "\n"
