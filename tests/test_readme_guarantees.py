"""The README's non-removable statements are tested, not trusted.

A future edit that drops the research-screening statement, or that quietly turns the
campaign's refusal rate into a success rate, would turn SPEC.md §5 into an accuracy claim
by omission.  This file makes that edit fail the default gate suite.

The unrun-benchmark statement was removed when the campaign was actually run.  What
replaces it is stricter, not weaker: the README must keep saying how many runs the gate
refused, and must still disclaim the competitive comparison that SPEC.md §5.2 rule 7
does not license.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"

RESEARCH_STATEMENT = (
    "**This is a research-screening tool, not a replacement for experimental validation or "
    "clinical assessment.**"
)
REFUSAL_DISCLOSURE = "14 were refused by the leakage gate"
CAPABILITY_COMPARISON = "capability comparison, not an accuracy result"
NO_BASELINE = "no baseline has been re-run inside this harness"


def test_readme_carries_the_research_statement_verbatim() -> None:
    assert RESEARCH_STATEMENT in README.read_text(encoding="utf-8")


def test_readme_discloses_what_the_gate_refused() -> None:
    """The refusal count is the honest headline and may not be dropped.

    Reporting 7 results without saying 14 were refused would describe the same campaign
    as an unqualified success.  The count is checked verbatim so that changing it
    requires looking at the committed result files.
    """
    text = README.read_text(encoding="utf-8")
    assert REFUSAL_DISCLOSURE in text
    assert CAPABILITY_COMPARISON in text
    assert NO_BASELINE in text


def test_the_refusal_count_matches_the_committed_results() -> None:
    """The README's claim is checked against the files, not trusted as prose."""
    import json

    results = sorted((ROOT / "docs" / "benchmark" / "results").glob("*.json"))
    if not results:
        return  # a fresh clone with no campaign; other tests cover that state
    refused = sum(
        1 for path in results if not json.loads(path.read_text(encoding="utf-8"))["records"]
    )
    assert f"{refused} were refused by the leakage gate" in README.read_text(encoding="utf-8"), (
        f"README does not state the real refusal count ({refused})"
    )


def test_no_escape_hatch_can_disable_a_guarantee() -> None:
    """Scan the deploy/CI surface for an audit, gate or disclaimer opt-out."""
    sources = (
        README.read_text(encoding="utf-8"),
        (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"),
        (ROOT / "docker-compose.yml").read_text(encoding="utf-8"),
        (ROOT / "Makefile").read_text(encoding="utf-8"),
    )
    forbidden = ("SKIP_AUDIT", "DISABLE_AUDIT", "SKIP_GATE", "DISABLE_GATE")
    for text in sources:
        for flag in forbidden:
            assert flag not in text
