# ADMET Intelligence Platform

A reproducible molecular screening and decision-support application.

**This is a research-screening tool, not a replacement for experimental validation or clinical
assessment.**

## Current status: Phase 0 skeleton

Package skeleton with correct module boundaries, type-checked, test-passing. No models, no
datasets, no scientific algorithms yet.

## Install

```bash
uv sync --all-groups
```

## Gates

```bash
uv run ruff check .        # lint
uv run ruff format --check .  # format
uv run mypy src            # types
uv run pytest -q           # tests
```

## Documentation

- [SPEC.md](docs/SPEC.md) — what we build and why it is defensible
- [PLAN.md](docs/PLAN.md) — build order and exit tests
- [ADR-0001](docs/adr/0001-leakage-aware-structure-keys.md) — identity/leakage rules
- [ADR-0002](docs/adr/0002-model-stack-descriptor-pretrained-plus-tabular.md) — model stack
- [ADR-0003](docs/adr/0003-uncertainty-ensemble-mc-dropout-plus-conformal.md) — uncertainty method
- [GLOSSARY.md](GLOSSARY.md) — project vocabulary