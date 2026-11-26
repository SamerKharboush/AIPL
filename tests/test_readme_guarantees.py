"""The README's non-removable statements are tested, not trusted.

A future edit that drops the research-screening statement or the unrun-benchmark
statement would turn SPEC.md §5 into an accuracy claim by omission.  This file makes
that edit fail the default gate suite.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"

RESEARCH_STATEMENT = (
    "**This is a research-screening tool, not a replacement for experimental validation or "
    "clinical assessment.**"
)
NOT_BENCHMARKED = "The benchmark campaign has not been run."
CAPABILITY_COMPARISON = "capability comparison, not an accuracy result"


def test_readme_carries_the_research_statement_verbatim() -> None:
    assert RESEARCH_STATEMENT in README.read_text(encoding="utf-8")


def test_readme_says_the_benchmark_campaign_has_not_been_run() -> None:
    text = README.read_text(encoding="utf-8")
    assert NOT_BENCHMARKED in text
    assert CAPABILITY_COMPARISON in text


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
