"""Screening Report renderers: JSON, self-contained HTML and WeasyPrint PDF.

All three emit the research-screening statement and the not-yet-benchmarked statement
from module constants.  Neither statement is a parameter, config field or template
variable, and no renderer can suppress them.

The PDF renderer converts the HTML this module already produces, so the print stylesheet
is the single source of layout truth.  WeasyPrint loads native Pango libraries at import
time; where they are missing, the renderer is honestly unavailable with a reason rather
than silently substituted.
"""

from __future__ import annotations

import html
import json
from abc import ABC, abstractmethod
from importlib import import_module
from typing import TYPE_CHECKING, Any

from admet_api.prioritize import ConformalEvidence
from admet_api.provenance import canonical_json
from admet_models.branch_a import BranchAPredictor
from admet_models.branch_c import BranchCPredictor

if TYPE_CHECKING:
    from admet_api.screening import ScreeningResult

RESEARCH_STATEMENT = (
    "This is a research-screening tool, not a replacement for experimental validation "
    "or clinical assessment."
)
NOT_BENCHMARKED_STATEMENT = (
    "The model behind this report is NOT BENCHMARKED: it was fitted on the corpus you "
    "supplied, with the hyperparameters you supplied, and nothing here measures how "
    "accurate it is. Every number in this report is a model output, not validated "
    "accuracy. The *method* has been benchmarked separately on real endpoints "
    "(docs/benchmark/RESULTS.md), where the leakage gate refused most of the runs; those "
    "figures describe those corpora and do not transfer to this one. No accuracy figure "
    "or leaderboard comparison is claimed here."
)
STATUS_BANNERS: tuple[str, ...] = (
    RESEARCH_STATEMENT,
    NOT_BENCHMARKED_STATEMENT,
    "This report concerns a request-specific fit on its supplied corpus; the limited "
    "campaign results in docs/benchmark/RESULTS.md do not transfer to this model.",
    "Published leaderboard numbers are not cited, so no delta is computed.",
)
_PDF_MISSING = (
    "PDF backend WeasyPrint is unavailable; use the self-contained HTML renderer with a "
    "browser's print-to-PDF instead"
)


def _weasyprint_failure() -> str | None:
    """Probe the import, which is where WeasyPrint's native libraries fail to load."""
    try:
        import_module("weasyprint")
    except ImportError as exc:
        return (
            f"PDF backend WeasyPrint is not installed ({exc}); use the self-contained "
            "HTML renderer with a browser's print-to-PDF instead"
        )
    except OSError as exc:
        return (
            "PDF backend WeasyPrint cannot load its GTK/Pango native libraries "
            f"({exc}); the Docker image has them. Use the self-contained HTML renderer "
            "with a browser's print-to-PDF instead"
        )
    return None


def _prediction_dict(endpoint: str, prediction: Any, target_coverage: float) -> dict[str, Any]:
    return {
        "endpoint": endpoint,
        "model_version": prediction.model_version,
        "value": prediction.value,
        "uncertainty": prediction.uncertainty,
        "conformal": ConformalEvidence.from_prediction(
            prediction, target_coverage=target_coverage
        ).to_dict(),
        "in_domain": prediction.in_domain,
    }


def report_dict(result: ScreeningResult) -> dict[str, Any]:
    """Render the complete report as a deterministic, JSON-serializable structure."""
    coverage_by_endpoint = {outcome.name: outcome.target_coverage for outcome in result.outcomes}
    compounds = []
    for compound in result.compounds:
        compounds.append(
            {
                "compound_id": compound.compound_id,
                "smiles": compound.smiles,
                "predictions": [
                    _prediction_dict(p.endpoint, p, coverage_by_endpoint[p.endpoint])
                    for p in compound.predictions
                ],
            }
        )
    unavailable = [
        {"name": "BranchAPredictor", "reason": BranchAPredictor.unavailable_reason()},
        {"name": "BranchCPredictor", "reason": BranchCPredictor.unavailable_reason()},
    ]
    if not PDFRenderer.is_available():
        unavailable.append({"name": "PDFRenderer", "reason": PDFRenderer.unavailable_reason()})
    return {
        "schema_version": "screening-report-1.0",
        "status": "harness_output_not_a_benchmark_result",
        "banners": list(STATUS_BANNERS),
        "provenance": result.provenance.to_dict(),
        "validation_summary": result.features.validation_summary(),
        "endpoints": [
            {
                "name": outcome.name,
                "task_type": outcome.task_type.value,
                "branch": outcome.branch,
                "training_digest": outcome.training_digest,
                "model_version": outcome.model_version,
                "gated_model_version": outcome.gated_model_version,
                "target_coverage": outcome.target_coverage,
                "risk_coverage": outcome.risk_coverage,
                "model_card_markdown": outcome.model_card,
            }
            for outcome in result.outcomes
        ],
        "compounds": compounds,
        "liability_flags": [flag.to_dict() for flag in result.liability_flags],
        "shortlist": result.shortlist.to_dict(),
        "unavailable_branches": unavailable,
        "refusals": [],
    }


def render_json(result: ScreeningResult) -> str:
    """Deterministic JSON bytes: sorted keys, no timestamps, full provenance."""
    return canonical_json(report_dict(result))


_STYLE = """
:root { color-scheme: light; }
body { font-family: system-ui, sans-serif; margin: 2rem; color: #151515; }
h1, h2 { line-height: 1.2; }
.banner { border: 2px solid #8a1c1c; background: #fff4f4; padding: 1rem; margin: 1rem 0; }
.provenance { white-space: pre-wrap; font-family: ui-monospace, monospace; font-size: 0.85rem; }
table { border-collapse: collapse; width: 100%; margin-bottom: 1.5rem; }
th, td { border: 1px solid #bbb; padding: 0.35rem 0.5rem; text-align: left; vertical-align: top; }
th { background: #eee; }
.ood { color: #8a1c1c; font-weight: 700; }
pre.card { white-space: pre-wrap; font-family: ui-monospace, monospace; font-size: 0.8rem; }
@media print {
  body { margin: 0; color: #000; }
  .banner { border: 1px solid #000; background: none; }
  th { background: none; }
  a { color: inherit; text-decoration: none; }
  table, pre { break-inside: avoid; }
}
"""


def _table(headers: tuple[str, ...], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(column)}</th>" for column in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_html(result: ScreeningResult) -> str:
    """Self-contained HTML with inline CSS, print stylesheet and no external fetches."""
    report = report_dict(result)
    banners = "".join(
        f'<p class="banner">{html.escape(statement)}</p>' for statement in STATUS_BANNERS
    )
    provenance_json = json.dumps(report["provenance"], sort_keys=True).replace("<", "\\u003c")
    validation = report["validation_summary"]
    rejected_rows = [
        [
            str(row["row_index"]),
            html.escape(str(row["smiles"])),
            html.escape(str(row["reason"])),
            html.escape(str(row["message"])),
        ]
        for row in validation["rejections"]
    ]
    rejected_table = (
        _table(("row", "SMILES", "reason", "message"), rejected_rows)
        if rejected_rows
        else "<p>No rejected rows.</p>"
    )
    endpoint_rows = [
        [
            html.escape(str(endpoint["name"])),
            html.escape(str(endpoint["task_type"])),
            html.escape(str(endpoint["training_digest"])),
            html.escape(str(endpoint["model_version"])),
            f"{float(endpoint['target_coverage']):.0%}",
        ]
        for endpoint in report["endpoints"]
    ]
    compound_rows = []
    for compound in report["compounds"]:
        cells = [
            html.escape(str(compound["compound_id"])),
            html.escape(str(compound["smiles"])),
        ]
        for prediction in compound["predictions"]:
            conformal = prediction["conformal"]
            bound = (
                ",".join(str(value) for value in conformal["conformal_set"])
                if conformal["conformal_set"] is not None
                else f"{conformal['conformal_interval'][0]}, {conformal['conformal_interval'][1]}"
            )
            ood = "" if prediction["in_domain"] else ' class="ood"'
            cells.append(
                f"<span{ood}>{html.escape(str(prediction['endpoint']))}: "
                f"{prediction['value']:.6g} ± {prediction['uncertainty']:.6g} "
                f"(conformal {bound}, target {conformal['target_coverage']:.0%}, "
                f"{'in domain' if prediction['in_domain'] else 'OUT OF DOMAIN'})</span>"
            )
        compound_rows.append(cells)
    flag_rows = [
        [
            html.escape(str(flag["compound_id"])),
            html.escape(str(flag["endpoint"])),
            f"{flag['predicted_value']:.6g}",
            html.escape(json.dumps(flag["conformal"], sort_keys=True)),
            "out of domain" if not flag["in_domain"] else "in domain",
            html.escape(str(flag["model_version"])),
            html.escape(", ".join(flag["reasons"])),
        ]
        for flag in report["liability_flags"]
    ]
    shortlist_rows = [
        [
            str(item["rank"]),
            html.escape(str(item["compound_id"])),
            html.escape(str(item["smiles"])),
            f"{item['score']:.6g}",
            '<span class="ood">OUT OF DOMAIN</span>' if item["out_of_domain"] else "in domain",
        ]
        for item in report["shortlist"]["items"]
    ]
    cards = "".join(
        f"<h2>Model Card: {html.escape(str(endpoint['name']))}</h2>"
        f'<pre class="card">{html.escape(str(endpoint["model_card_markdown"]))}</pre>'
        for endpoint in report["endpoints"]
    )
    weights = html.escape(json.dumps(report["shortlist"]["weights"], sort_keys=True))
    hidden_json = (
        '<script type="application/json" id="screening-report-json">'
        + json.dumps(report, sort_keys=True).replace("<", "\\u003c")
        + "</script>"
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Screening Report — harness output</title>"
        f"<style>{_STYLE}</style></head><body><h1>Screening Report — harness output</h1>"
        + banners
        + "<h2>Provenance</h2>"
        + f'<pre class="provenance">{html.escape(provenance_json)}</pre>'
        + "<h2>Validation summary</h2>"
        + "<p>"
        + html.escape(
            f"input rows: {validation['n_input_rows']}; accepted: {validation['n_accepted']}; "
            f"rejected: {validation['n_rejected']}; "
            f"duplicate full Structure Keys: {validation['duplicate_full_structure_keys']}"
        )
        + "</p>"
        + "<h3>Rejected rows (reported, never dropped)</h3>"
        + rejected_table
        + "<h2>Endpoints</h2>"
        + _table(
            ("endpoint", "task", "training digest", "model version", "target coverage"),
            endpoint_rows,
        )
        + "<h2>Per-compound predictions</h2>"
        + _table(("compound", "SMILES", *[e["name"] for e in report["endpoints"]]), compound_rows)
        + "<h2>Liability Flags</h2>"
        + (
            _table(
                (
                    "compound",
                    "endpoint",
                    "value",
                    "conformal evidence",
                    "AD",
                    "model version",
                    "why",
                ),
                flag_rows,
            )
            if flag_rows
            else "<p>None raised.</p>"
        )
        + "<h2>Prioritized Shortlist</h2>"
        + f"<p>Weights (sign encodes direction): {weights}</p>"
        + f"<p>{html.escape(report['shortlist']['penalty_rule'])}</p>"
        + _table(("rank", "compound", "SMILES", "score", "AD status"), shortlist_rows)
        + "<h2>Risk-coverage curves</h2>"
        + "".join(
            f"<p>{html.escape(str(endpoint['name']))}: "
            f"{len(endpoint['risk_coverage']['coverages'])} points; scope: "
            f"{html.escape(str(endpoint['risk_coverage']['scope']))}</p>"
            for endpoint in report["endpoints"]
        )
        + cards
        + hidden_json
        + "</body></html>"
    )


class ReportRenderer(ABC):
    """A named renderer with explicit availability, like the model branches."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Registry key."""

    @classmethod
    def is_available(cls) -> bool:
        return True

    @classmethod
    def unavailable_reason(cls) -> str:
        return f"{cls.__name__} is available"

    @abstractmethod
    def render(self, result: ScreeningResult) -> str:
        """Render the report to text."""

    def render_bytes(self, result: ScreeningResult) -> bytes:
        """Render the report to bytes; text renderers cannot satisfy this contract."""
        raise NotImplementedError(f"{type(self).__name__} renders text, not bytes")


class JSONRenderer(ReportRenderer):
    name = "json"

    def render(self, result: ScreeningResult) -> str:
        return render_json(result)


class HTMLRenderer(ReportRenderer):
    name = "html"

    def render(self, result: ScreeningResult) -> str:
        return render_html(result)


class PDFRenderer(ReportRenderer):
    """WeasyPrint rendering of the same HTML report.  Binary output, never renamed HTML."""

    name = "pdf"

    @classmethod
    def is_available(cls) -> bool:
        return _weasyprint_failure() is None

    @classmethod
    def unavailable_reason(cls) -> str:
        return _weasyprint_failure() or _PDF_MISSING

    def render(self, result: ScreeningResult) -> str:
        """PDF is not a text renderer; this path must never hand bytes to a text caller."""
        raise NotImplementedError("PDF is binary; use render_bytes instead")

    def render_bytes(self, result: ScreeningResult) -> bytes:
        failure = _weasyprint_failure()
        if failure is not None:
            raise NotImplementedError(failure)
        from weasyprint import HTML

        return bytes(HTML(string=render_html(result)).write_pdf())


_RENDERERS: dict[str, ReportRenderer] = {
    renderer.name: renderer for renderer in (JSONRenderer(), HTMLRenderer(), PDFRenderer())
}


def get_renderer(name: str) -> ReportRenderer:
    """Fetch a registered renderer; availability is checked by the caller."""
    return _RENDERERS[name]


def available_renderers() -> tuple[str, ...]:
    return tuple(name for name in sorted(_RENDERERS) if _RENDERERS[name].is_available())


def unavailable_renderers() -> tuple[tuple[str, str], ...]:
    return tuple(
        (name, renderer.unavailable_reason())
        for name, renderer in sorted(_RENDERERS.items())
        if not renderer.is_available()
    )
