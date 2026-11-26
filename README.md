# ADMET Intelligence Platform

A reproducible molecular screening and decision-support application. A chemist uploads
~10,000 SMILES and receives a report with predicted properties, calibrated confidence,
data-quality warnings and a prioritized shortlist.

**This is a research-screening tool, not a replacement for experimental validation or clinical assessment.**

> **The benchmark campaign has not been run.** No real ADMET endpoint has been benchmarked
> under this protocol. Every number produced by the current API is a harness output from an
> explicitly pinned synthetic or local corpus, not validated accuracy. `docs/SPEC.md` §5 is
> a **capability comparison, not an accuracy result**.

There is no accuracy table here on purpose. There is no badge for an unmeasured result.

## Non-negotiables

1. **No leaked evaluation.** Every split is audited for structural, scaffold and temporal
   leakage before any metric is reported. Dedup is stereoisomer- and tautomer-aware, never
   bare canonical SMILES. The audit runs in CI and can fail the build.
2. **No point prediction without a calibrated confidence.** Every predicted endpoint ships
   an uncertainty estimate and a conformal interval or set with a stated target coverage.
3. **No metric without a confidence interval.** Bootstrap CIs on every reported number.
4. **Every dataset is checksummed and pinned.** A result is tied to a dataset digest, not a
   dataset name.
5. **Every run is reproducible.** Seeded, environment-locked, MLflow-tracked, re-runnable
   from a single command.

None of these is configurable away. There is no skip-audit, skip-gate or skip-disclaimer flag.

## One-command bring-up

```bash
make up
```

That runs `docker compose up --build -d`: API on <http://127.0.0.1:8000>, web dashboard on
<http://127.0.0.1:8080>, MLflow UI on <http://127.0.0.1:5001>. `./data` and `./mlruns`
are bind-mounted volumes, so corpora and tracking history survive a restart. `make down`
stops the stack. Both images have been built and run end to end: the API serves `/health`,
a screening job runs to a `report.json`, `report.html` and a real `report.pdf`, nginx
proxies the API routes, and MLflow writes through the mount. The PDF renderer needs the
GTK/Pango native libraries, which the API image installs; where they are absent the
renderer reports itself unavailable with a reason instead of emitting a renamed HTML file.

There is no root `package.json`. The frontend keeps its own `src/admet_web/package.json`,
and CI runs npm scripts from that directory rather than adding a second package manager root.

## Gates

```bash
uv sync --all-groups
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -q                    # benchmarks deselected; stays fast
uv run pytest -m slow               # Phase 5a throughput benchmark lane
(cd src/admet_web && npm run lint && npm run typecheck && npm test && npm run build)
```

`tracking` holds MLflow; it is not a runtime API dependency. `uv run pytest -q` carries
`-m 'not slow'` in `pyproject.toml`. The named CI job `leakage-audit` runs
`uv run pytest tests/test_gate.py tests/test_audit.py tests/test_ci_leakage_audit.py -q`
and includes a planted leaking split that must be refused.

## MLflow and DVC

MLflow uses a local file store: `./mlruns` by default, overridable only by
`ADMET_MLFLOW_DIR` (a directory path, never a server URI). Campaign and screening runs
log the seed, dataset digest, split kind, model version, resolved hyperparameters, every
metric with `.ci_low` / `.ci_high`, and leakage findings. A refused run is logged as
`run.outcome=refused` with `refusal.reason`; it is never dropped. No tracking call lives in
`chemops`, `trustbioeval` or `admet_models`.

DVC pins file versions; `trustbioeval.dataset_digest` pins parsed content order-independently.
They are complementary: a row permutation changes DVC's file hash but not the dataset
digest. The tracked directory is `data/raw` (see `data/raw.dvc`), with the local remote in
`.dvc/remote/cache`. To add a real corpus: place the CSV under `data/raw`, obtain its pin
with `LocalCsvSource(...).fetch().digest.hexdigest`, pass that value as `expected_digest`,
run `python -m dvc add data/raw`, and commit the `.dvc` pointer — never the corpus itself.
No real endpoint corpus is vendored here.

## Phase 5 exit test

```bash
uv run python -m scripts.exit_test
```

The script starts its own API on `127.0.0.1`, POSTs a 10,000-row synthetic CSV, times the
complete Screening Report through the real job queue, then rebuilds a submission from the
report's own provenance block and compares the regenerated report byte for byte. A digest
or byte mismatch is a hard failure. The planted out-of-domain UI leg is already covered by
Phase 5b's `src/admet_web/src/__tests__/outOfDomain.test.tsx`; the script does not duplicate it.

## Documentation

- [SPEC.md](docs/SPEC.md) — what we build and why it is defensible
- [ADR-0001](docs/adr/0001-leakage-aware-structure-keys.md) — identity/leakage rules
- [ADR-0002](docs/adr/0002-model-stack-descriptor-pretrained-plus-tabular.md) — model stack
- [ADR-0003](docs/adr/0003-uncertainty-ensemble-mc-dropout-plus-conformal.md) — uncertainty
- [GLOSSARY.md](GLOSSARY.md) — project vocabulary

## License

[MIT](LICENSE). This is a research-screening tool, not a replacement for experimental
validation or clinical assessment, and the licence disclaims warranties accordingly.
