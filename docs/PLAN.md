# Build Plan

Ordering principle: **the trust layer is built before the models.** Every competitor built models
first and bolted evaluation on. The audit in [`SPEC.md §1`](SPEC.md) is what that produces. Here the
harness exists first, so no model can ever be reported on an unaudited split.

Each phase has an exit test — a thing that passes or fails, not a thing that "is done".

---

## Phase 0 — Substrate *(delegated to OpenCode / `9router/Mocca`)*

Package skeleton, no science.

- `pyproject.toml` (uv, Python 3.12+, `src/` layout), locked.
- `src/chemops/`, `src/trustbioeval/`, `src/admet_models/` with real module boundaries.
- Ruff + mypy + pytest configured and passing on an empty-but-real test suite.
- GitHub Actions: lint, types, tests.

**Exit test:** `uv run ruff check . && uv run mypy src && uv run pytest -q` passes from a clean
clone.

---

## Phase 1 — `chemops`: structures you can trust

- `validate()` / `standardize()`: sanitize, strip salts and solvates, neutralize, canonicalize
  tautomers. Returns a `StandardizedStructure` plus a per-molecule rejection reason — never a
  silent drop.
- `structure_key()`: full InChIKey **and** 14-char skeleton (ADR-0001).
- Features: ECFP4/6 counts, RDKit 2D descriptors, Avalon, atom-pair — the MapLight-style union.
- `bemis_murcko_scaffold()`; `split(random | scaffold | temporal)`.

**Exit test:** a fixture of known-hard cases passes — a salt, a solvate, a zwitterion, a tautomer
pair, a stereoisomer pair, an invalid SMILES, a mixture. The tautomer pair and the stereoisomer pair
must collide on the skeleton key and separate on the full key. **The danazol case from ADR-0001 is
a named test.**

---

## Phase 2 — `trustbioeval`: the gate

The highest-value phase, and the one that makes Phases 3–5 quotable.

- **Leakage audit:** exact Structure Key crossing, ECFP4 Tanimoto near-duplicate scan, scaffold
  overlap, temporal violations. Emits a `LeakageReport` with severities.
- **The refusal:** `evaluate()` raises on a Split whose audit has findings above threshold. This is
  the architectural claim; it must be a test, not a convention.
- **Metrics:** AUROC, AUPRC, Brier, 10-bin ECE for binary; MAE, RMSE, Spearman, 90% interval score,
  absolute coverage error for regression. Bootstrap CIs on all.
- **Risk–coverage curves** and selective-prediction error at chosen coverage.
- **Dataset Digest** computation and propagation into every result object.
- **Nested CV runner:** ≥5 inner folds, ≥3 seeds (ADR-0003).

**Exit test:** synthetic datasets with *injected* leakage — a planted tautomer across the split, a
planted near-duplicate, a planted temporal violation — are each detected, and `evaluate()` refuses.
A clean dataset passes. Metrics match hand-computed values on a tiny fixture.

---

## Phase 3 — `admet_models`: the three branches

- `Predictor` interface; branches behind it and individually removable.
- Branch B first (LightGBM + MapLight features) — it is the fallback and the baseline.
- Branch A (Chemprop v2 + CheMeleon weights, frozen embeddings then light fine-tune).
- Branch C (TabPFN-style head on fused features).
- Constrained stacking meta-learner, selected by the Phase-2 nested CV runner.
- Ensemble MC dropout; Mondrian split conformal on a dedicated calibration split; kNN Applicability
  Domain in Branch-A embedding space.

**Exit test:** on ≥3 TDC endpoints, Branch B reproduces a published LightGBM-class baseline within
its bootstrap CI, **and** empirical conformal coverage is within tolerance of its nominal level,
**and** per-class coverage holds (the Mondrian requirement). Every result carries a Dataset Digest.

---

## Phase 4 — Benchmark campaign

The expensive, non-negotiable phase. Protocol: [`SPEC.md §5.2`](SPEC.md), all eight rules.

- All 22 TDC ADMET endpoints under our own audited protocol.
- Baselines **re-run in our harness** (MapLight / MapLight+GNN / ADMET-AI), not quoted.
- Polaris tasks; ASAP/OpenADMET temporal blind split.
- Publish, per endpoint: our audited number, the leaderboard number, **and the delta with its
  cause**.
- Model Cards generated from run artifacts, not written by hand.

**Exit test:** every number in the results table has a Dataset Digest, a bootstrap CI, a clean
Leakage Report, and a calibration figure beside it. Re-running the campaign from the lockfile
reproduces it within seed tolerance.

**This phase replaces §1.2's target with a measured answer.** Until it completes, the comparison in
`SPEC.md §5` is a capability comparison, not an accuracy result, and must be described that way
anywhere it is shown.

---

## Phase 5 — Platform

- `admet_api`: FastAPI, async job queue, library-scoped feature cache, provenance on every
  response.
- Throughput: 10,000 molecules × all endpoints, as a **CI benchmark with a threshold**.
- `admet_web`: React. Library table, per-compound confidence and Liability Flags, the **coverage
  dial** as a primary control, Prioritized Shortlist with editable endpoint weights.
- Screening Report: HTML + PDF + JSON, with the non-removable research-screening statement.
- Docker Compose; MLflow and DVC wired; one-command local bring-up.

**Exit test:** a 10,000-row CSV in, a complete Screening Report out, inside the throughput
threshold; the report regenerates from its own provenance block; a planted out-of-domain compound
is visibly flagged in the UI.

---

## Sequencing notes

- **Phases 1 and 2 can run in parallel** — `trustbioeval` tests against synthetic structures and
  does not need real `chemops` until Phase 3.
- **Phase 3 must not start before Phase 2's refusal test passes.** Otherwise the first model is
  evaluated on an unaudited split and the project's premise is already broken.
- **Phase 4 is the long pole.** Rule 7 (re-run every baseline ourselves) is most of its cost; it is
  also the only reason the comparison means anything.
- The `.scratch/<feature-slug>/` tracker (`docs/agents/issue-tracker.md`) holds the per-phase
  tickets.
