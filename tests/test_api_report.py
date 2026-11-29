"""Screening Report tests: the statements cannot be removed, and the PDF is honest.

The two statements this file guards are the ones a reader relies on to know what they are
looking at.  The non-suppressibility test is deliberately structural rather than textual:
it inspects the renderers' signatures, so adding a `suppress_banner=True` parameter later
fails this file instead of quietly shipping.
"""

from __future__ import annotations

import inspect
import json
import re
from typing import TYPE_CHECKING

import pytest

from admet_api import screening_report
from admet_api.features import LibraryFeatureCache
from admet_api.screening import run_screening
from admet_api.screening_report import (
    NOT_BENCHMARKED_STATEMENT,
    RESEARCH_STATEMENT,
    STATUS_BANNERS,
    PDFRenderer,
    available_renderers,
    get_renderer,
    render_html,
    render_json,
    report_dict,
    unavailable_renderers,
)
from tests.fixtures.synthetic_screening import binary_request

if TYPE_CHECKING:
    from admet_api.screening import ScreeningResult

_REAL_ENDPOINT_NAMES = (
    "caco2",
    "hia",
    "bbb",
    "cyp2d6",
    "cyp3a4",
    "cyp2c9",
    "herg",
    "ames",
    "dili",
    "ld50",
    "ppbr",
    "vdss",
    "clearance",
    "bioavailability",
    "lipophilicity",
    "solubility",
    "half_life",
    "pgp",
)


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory) -> ScreeningResult:
    """One screening run shared by the module; rendering must not mutate it."""
    tmp_path = tmp_path_factory.mktemp("report")
    return run_screening(binary_request(tmp_path), LibraryFeatureCache())


class TestBothStatementsAreAlwaysPresent:
    def test_the_json_carries_them(self, result: ScreeningResult) -> None:
        blob = json.loads(render_json(result))
        assert RESEARCH_STATEMENT in blob["banners"]
        assert NOT_BENCHMARKED_STATEMENT in blob["banners"]

    def test_the_html_carries_them(self, result: ScreeningResult) -> None:
        page = render_html(result)
        assert RESEARCH_STATEMENT in page
        assert NOT_BENCHMARKED_STATEMENT in page

    def test_the_not_benchmarked_statement_says_so_unmistakably(self) -> None:
        assert "NOT BENCHMARKED" in NOT_BENCHMARKED_STATEMENT
        assert "not validated accuracy" in NOT_BENCHMARKED_STATEMENT
        # The campaign must not be read as a warranty for this request's model: the API
        # fits per request on a caller-supplied corpus, so a campaign figure describes a
        # different corpus and a different fit.
        assert "do not transfer to this one" in NOT_BENCHMARKED_STATEMENT

    def test_the_research_statement_matches_the_project_instruction(self) -> None:
        """README.md states this sentence; the report must not paraphrase it away."""
        assert RESEARCH_STATEMENT == (
            "This is a research-screening tool, not a replacement for experimental "
            "validation or clinical assessment."
        )

    def test_the_report_status_field_names_itself_a_harness_output(
        self, result: ScreeningResult
    ) -> None:
        assert report_dict(result)["status"] == "harness_output_not_a_benchmark_result"


class TestTheStatementsCannotBeSuppressed:
    def test_no_renderer_accepts_any_argument_beyond_the_result(self) -> None:
        """Structural: there is no parameter through which a caller could switch them off.

        A flag added later - ``suppress_banner``, ``include_disclaimer=False``, a config
        object - fails here rather than silently shipping a report without its statements.
        """
        for function in (render_json, render_html, report_dict):
            parameters = list(inspect.signature(function).parameters)
            assert parameters == ["result"], f"{function.__name__} grew a parameter"

    def test_the_renderer_render_method_takes_only_the_result(self) -> None:
        for name in available_renderers():
            parameters = list(inspect.signature(get_renderer(name).render).parameters)
            assert parameters == ["result"]

    def test_the_statements_are_module_constants_not_configuration(self) -> None:
        assert isinstance(STATUS_BANNERS, tuple)
        assert STATUS_BANNERS[0] == RESEARCH_STATEMENT
        assert STATUS_BANNERS[1] == NOT_BENCHMARKED_STATEMENT

    def test_the_banners_are_emitted_from_the_constant_not_from_the_result(
        self, result: ScreeningResult
    ) -> None:
        """Nothing in the request or the result can shorten the banner list."""
        assert report_dict(result)["banners"] == list(STATUS_BANNERS)


class TestNoRealEndpointNumberIsRendered:
    def test_no_real_endpoint_name_appears_in_a_rendered_report(
        self, result: ScreeningResult
    ) -> None:
        """Matched on word boundaries, and with the stylesheet excluded.

        A substring search is not usable here: the inline CSS contains the colour literal
        ``#bbb``, which contains ``bbb``.  The stylesheet carries no endpoint data, so it
        is removed before matching rather than special-cased name by name.
        """
        page = re.sub(r"<style>.*?</style>", "", render_html(result), flags=re.DOTALL)
        rendered = (render_json(result) + page).lower()
        for name in _REAL_ENDPOINT_NAMES:
            assert not re.search(rf"\b{re.escape(name)}\b", rendered), (
                f"real endpoint name {name!r} reached the report"
            )

    def test_every_rendered_endpoint_is_explicitly_synthetic(self, result: ScreeningResult) -> None:
        for endpoint in report_dict(result)["endpoints"]:
            assert endpoint["name"].startswith("synthetic_")

    def test_the_risk_coverage_curve_states_that_it_is_not_a_benchmark(
        self, result: ScreeningResult
    ) -> None:
        for endpoint in report_dict(result)["endpoints"]:
            assert "NOT a benchmark result" in endpoint["risk_coverage"]["scope"]


class TestEveryPredictionShipsItsConfidence:
    def test_no_rendered_prediction_lacks_a_conformal_output(self, result: ScreeningResult) -> None:
        """Non-negotiable 2, at the output boundary."""
        seen = 0
        for compound in report_dict(result)["compounds"]:
            for prediction in compound["predictions"]:
                conformal = prediction["conformal"]
                assert 0.0 < conformal["target_coverage"] < 1.0
                has_set = conformal["conformal_set"] is not None
                has_interval = conformal["conformal_interval"] is not None
                assert has_set != has_interval
                assert "uncertainty" in prediction
                assert "in_domain" in prediction
                seen += 1
        assert seen > 0, "the report rendered no predictions, so this proved nothing"


class TestTheReportIsDeterministicAndSelfContained:
    def test_rendering_twice_gives_identical_json(self, result: ScreeningResult) -> None:
        assert render_json(result) == render_json(result)

    def test_rendering_twice_gives_identical_html(self, result: ScreeningResult) -> None:
        assert render_html(result) == render_html(result)

    def test_the_html_fetches_nothing_from_the_network(self, result: ScreeningResult) -> None:
        page = render_html(result)
        for marker in ("http://", "https://", "@import", "src=", "<link"):
            assert marker not in page, f"HTML is not self-contained: found {marker!r}"

    def test_the_only_script_block_is_a_non_executable_data_island(
        self, result: ScreeningResult
    ) -> None:
        """The page embeds its own report JSON so provenance travels with the file.

        That is a data island, not code: the browser never executes
        ``type="application/json"``.  This test pins both halves of that - the type is
        the JSON type, and ``<`` inside the payload is escaped so a SMILES or a model
        card cannot close the tag early and inject real script.
        """
        page = render_html(result)
        blocks = re.findall(r"<script([^>]*)>", page)
        assert blocks, "the data island disappeared; provenance no longer travels"
        for attributes in blocks:
            assert 'type="application/json"' in attributes
        payload = re.search(
            r'<script type="application/json" id="screening-report-json">(.*?)</script>',
            page,
            flags=re.DOTALL,
        )
        assert payload is not None
        assert "<" not in payload.group(1)
        assert json.loads(payload.group(1).replace("\\u003c", "<"))["provenance"]

    def test_the_html_has_a_print_stylesheet(self, result: ScreeningResult) -> None:
        """The stated route to a PDF today, so its absence is a real regression."""
        assert "@media print" in render_html(result)

    def test_the_validation_summary_reaches_the_report(self, result: ScreeningResult) -> None:
        summary = report_dict(result)["validation_summary"]
        assert summary["n_input_rows"] >= summary["n_accepted"]
        assert "rejections" in summary


class TestThePdfRendererProbesItsBackend:
    @staticmethod
    def _fake_import(monkeypatch: pytest.MonkeyPatch, failure: Exception | None) -> None:
        def import_module(name: str) -> object:
            assert name == "weasyprint"
            if failure is not None:
                raise failure
            return object()

        monkeypatch.setattr(screening_report, "import_module", import_module)

    def test_a_native_library_failure_is_unavailable_with_a_specific_reason(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The package can import and still fail; the reason must say what is missing."""
        self._fake_import(monkeypatch, OSError("cannot load library 'libgobject-2.0-0'"))
        assert PDFRenderer.is_available() is False
        reason = PDFRenderer.unavailable_reason()
        assert "WeasyPrint" in reason
        assert "GTK/Pango native libraries" in reason
        assert "Docker image has them" in reason

    def test_a_missing_package_is_unavailable_with_a_reason(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._fake_import(monkeypatch, ImportError("No module named 'weasyprint'"))
        assert PDFRenderer.is_available() is False
        assert "weasyprint" in PDFRenderer.unavailable_reason().lower()

    def test_a_successful_import_makes_the_backend_available(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._fake_import(monkeypatch, None)
        assert PDFRenderer.is_available() is True

    def test_bytes_are_produced_by_a_separate_contract(self, result: ScreeningResult) -> None:
        """PDF must never travel through the text return type."""
        with pytest.raises(NotImplementedError, match="binary"):
            PDFRenderer().render(result)

    def test_text_renderers_refuse_the_byte_contract(self, result: ScreeningResult) -> None:
        for name in ("json", "html"):
            with pytest.raises(NotImplementedError, match="text"):
                get_renderer(name).render_bytes(result)

    def test_an_unavailable_backend_cannot_render_bytes(
        self, result: ScreeningResult, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._fake_import(monkeypatch, OSError("cannot load library 'libgobject-2.0-0'"))
        with pytest.raises(NotImplementedError, match="GTK/Pango"):
            PDFRenderer().render_bytes(result)

    def test_the_pdf_path_keeps_both_statements_in_the_html_it_renders(
        self, result: ScreeningResult, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The PDF path is the HTML document, not a second layout with shorter banners."""
        import sys
        from types import ModuleType

        captured: dict[str, str] = {}

        class FakeHTML:
            def __init__(self, string: str) -> None:
                captured["html"] = string

            def write_pdf(self) -> bytes:
                return b"%PDF-fake"

        fake = ModuleType("weasyprint")
        fake.HTML = FakeHTML  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "weasyprint", fake)
        monkeypatch.setattr(screening_report, "import_module", lambda name: fake)

        assert PDFRenderer().render_bytes(result).startswith(b"%PDF-")
        for statement in (RESEARCH_STATEMENT, NOT_BENCHMARKED_STATEMENT):
            assert statement in captured["html"]

    def test_the_registry_reflects_the_available_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(PDFRenderer, "is_available", classmethod(lambda cls: True))
        assert "pdf" in available_renderers()
        assert "pdf" not in {name for name, _ in unavailable_renderers()}

    def test_the_registry_reflects_the_unavailable_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(PDFRenderer, "is_available", classmethod(lambda cls: False))
        assert "pdf" not in available_renderers()
        assert "pdf" in {name for name, _ in unavailable_renderers()}

    def test_the_report_discloses_the_unavailable_branches_and_renderer(
        self, result: ScreeningResult
    ) -> None:
        names = {entry["name"] for entry in report_dict(result)["unavailable_branches"]}
        assert {"BranchAPredictor", "BranchCPredictor"} <= names
        assert ("PDFRenderer" in names) is (not PDFRenderer.is_available())

    def test_an_unknown_renderer_name_is_an_error(self) -> None:
        with pytest.raises((KeyError, ValueError)):
            get_renderer("postscript")


@pytest.mark.skipif(not PDFRenderer.is_available(), reason=PDFRenderer.unavailable_reason())
def test_a_real_pdf_carries_both_mandatory_statements(result: ScreeningResult) -> None:
    """Only runs where WeasyPrint's native libraries load; assert on PDF text, not HTML."""
    from io import BytesIO

    from pypdf import PdfReader

    pdf = PDFRenderer().render_bytes(result)
    assert isinstance(pdf, bytes), "the PDF renderer returned text"
    assert pdf.startswith(b"%PDF-"), "output is not a PDF"
    text = " ".join(
        " ".join(page.extract_text() or "" for page in PdfReader(BytesIO(pdf)).pages).split()
    )
    for statement in (RESEARCH_STATEMENT, NOT_BENCHMARKED_STATEMENT):
        assert " ".join(statement.split()) in text


def test_the_module_defines_no_numeric_accuracy_constant() -> None:
    """A float constant in this module would be the shape an invented metric arrives in."""
    for name, value in vars(screening_report).items():
        if name.startswith("__"):
            continue
        assert not isinstance(value, float), f"{name} is a bare float in a report module"
