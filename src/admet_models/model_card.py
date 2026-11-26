"""Model Card generation from run artefacts, never by hand.

GLOSSARY.md: a Model Card records training data, Dataset Digest, Splits, metrics with
CIs, calibration, Applicability Domain and known limitations.  PLAN.md Phase 4 requires
it be generated from run artefacts; this module takes an ``EvaluationResult`` plus fit
provenance and emits Markdown.

The card states plainly when a branch was unavailable and when uncertainty came from the
tree ensemble rather than MC dropout — a card that overstates the method is the exact
failure this project exists to avoid.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    from trustbioeval.types import EvaluationResult

_RESEARCH_STATEMENT = (
    "This is a research-screening tool, not a replacement for experimental validation "
    "or clinical assessment."
)


def _format_metric(m: Any) -> str:
    deg = f", {m.n_degenerate} undefined resamples discarded" if m.n_degenerate else ""
    return (
        f"| {m.name} | {m.value:.4f} | [{m.ci_low:.4f}, {m.ci_high:.4f}] | {m.n_bootstrap}{deg} |"
    )


def generate_model_card(
    result: EvaluationResult,
    *,
    endpoint_name: str,
    task: str,
    model_version: str,
    lgbm_params: Mapping[str, Any],
    training_data: str,
    split_kind: str,
    uncertainty_method: str,
    calibration: str,
    applicability_domain: str,
    limitations: Sequence[str],
    unavailable_branches: Sequence[tuple[str, str]] = (),
) -> str:
    """Render a Markdown Model Card from an ``EvaluationResult`` and fit provenance.

    Parameters
    ----------
    result
        The ``EvaluationResult`` whose metrics (with CIs) and digest populate the card.
    endpoint_name, task
        What the model predicts and whether it is ``"binary"`` or ``"regression"``.
    model_version
        The fitted artefact identifier (from ``LightGBMPredictor.model_version``).
    lgbm_params
        The caller-supplied LightGBM parameters actually used by the fitted artefact.
        They are recorded so a reader can reproduce the number; the card does not
        claim they were measured or selected by nested CV unless the caller says so.
    training_data
        Human-readable description of the training corpus.
    split_kind
        ``random`` / ``scaffold`` / ``temporal``.
    uncertainty_method
        Plain statement of how uncertainty was produced.  For Branch B this **must** say
        the tree ensemble, not MC dropout.
    calibration
        Plain statement of the conformal calibration (level, split provenance).
    applicability_domain
        Plain statement of the AD method and threshold.
    limitations
        Known limitations, one per entry.
    unavailable_branches
        ``(name, reason)`` pairs for branches that were registered but not usable; each
        is stated in the card so the method is not overstated.
    """
    metrics = result.metrics
    metric_rows = "\n".join(_format_metric(m) for m in metrics)
    digest_line = (
        f"- **Dataset Digest:** `{result.digest.algorithm}:{result.digest.hexdigest}` "
        f"({result.digest.n_rows} rows)"
    )
    unavailable = (
        "\n".join(f"- **{name}** unavailable: {reason}" for name, reason in unavailable_branches)
        or "- None; every registered branch was available."
    )
    limitations_md = "\n".join(f"- {lim}" for lim in limitations) or "- None recorded."
    params_md = ", ".join(f"`{name}={value}`" for name, value in sorted(lgbm_params.items()))

    return f"""# Model Card — {endpoint_name}

{_RESEARCH_STATEMENT}

## Provenance

- **Model version:** `{model_version}`
- **Model parameters (caller-supplied):** {params_md}
- **Endpoint:** {endpoint_name} ({task})
- **Split kind:** {split_kind}
{digest_line}
- **Seed:** {result.seed}

## Training data

{training_data}

## Metrics (with bootstrap 95% CIs)

| Metric | Value | 95% CI | n_bootstrap |
| --- | --- | --- | --- |
{metric_rows}

## Uncertainty

{uncertainty_method}

## Calibration

{calibration}

## Applicability Domain

{applicability_domain}

## Branches

{unavailable}

## Known limitations

{limitations_md}
"""
