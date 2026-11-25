# ADMET Intelligence Platform — Agent Guide

A reproducible molecular screening and decision-support application. A chemist uploads ~10,000
SMILES and receives a reproducible report containing predicted ADMET properties, calibrated
confidence, data-quality warnings and a prioritized shortlist.

**This is a research-screening tool, not a replacement for experimental validation or clinical
assessment.** Never generate copy, model cards or report text that implies otherwise.

Start with [`blueprint.md`](blueprint.md), then [`docs/SPEC.md`](docs/SPEC.md) (what we build and
why it is defensible) and [`docs/PLAN.md`](docs/PLAN.md) (the build order).

## Non-negotiables

These are the project's reason for existing. A change that weakens one of them is a regression,
not a tradeoff.

1. **No leaked evaluation.** Every split is audited for structural, scaffold and temporal leakage
   before any metric is reported. Dedup is stereoisomer- and tautomer-aware, never bare canonical
   SMILES. See ADR-0001.
2. **No point prediction without a calibrated confidence.** Every predicted endpoint ships an
   uncertainty estimate and a conformal interval or set with a stated target coverage.
3. **No metric without a confidence interval.** Bootstrap CIs on every reported number.
4. **Every dataset is checksummed and pinned.** A result is tied to a dataset digest, not a
   dataset name.
5. **Every run is reproducible.** Seeded, environment-locked, MLflow-tracked, re-runnable from a
   single command.

## Agent skills

### Issue tracker

Issues and specs live as markdown files under `.scratch/<feature-slug>/` in this repo. See
`docs/agents/issue-tracker.md`.

### Domain docs

Single-context: `GLOSSARY.md` at the repo root and ADRs in `docs/adr/`. See
`docs/agents/domain.md`.

## Delegation: allowed implementer models

The `*-delegate` skills must pick from this set only. Do not pick a model outside it, and do not
guess from `opencode models` — most entries there are metered.

| Lane | Model | Notes |
| --- | --- | --- |
| Default / scaffolding / mechanical sweeps | `9router/Mocca` (OpenCode) | 128k context, tools + vision, **no reasoning-effort dial** — express thoroughness in the brief, not via `--variant`. |

Anything outside this table: ask the human first.

## Gate commands

Until `pyproject.toml` exists these are aspirational; an implementer must verify a gate runs before
claiming it passed, and report honestly when it does not exist yet.

```bash
uv sync                 # install/lock
uv run ruff check .     # lint
uv run ruff format --check .
uv run mypy src         # types
uv run pytest -q        # tests
```

## Conventions

- Python 3.12+, `src/` layout, `uv` for dependency management.
- Packages: `chemops` (chemistry), `trustbioeval` (evaluation + calibration + audit),
  `admet_models` (prediction), `admet_api` (FastAPI), `admet_web` (React).
- Chemistry never happens outside `chemops`. Metrics never happen outside `trustbioeval`.
- Implementers do **not** commit. The orchestrator reviews the diff and commits.
