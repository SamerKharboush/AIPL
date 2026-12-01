# AIPL - Auditable ADMET Screening

**A reproducible, local-first platform for molecular screening and benchmark evaluation.**
Screen compound libraries, inspect uncertainty and data-quality warnings, and trace every
benchmark result back to its dataset digest, split, seed and model configuration.

**This is a research-screening tool, not a replacement for experimental validation or clinical assessment.**

> **Benchmark status:** 21 runs across 14 curated corpora (70,532 structures) were completed.
> **Seven produced reportable results; 14 were refused by the leakage gate.** The refusals
> and their findings are published alongside the results in
> [`docs/benchmark/RESULTS.md`](docs/benchmark/RESULTS.md).
>
> At present, no baseline has been re-run inside this harness; the comparison in
> [`docs/SPEC.md`](docs/SPEC.md) is a capability comparison, not an accuracy result, and no
> competitive accuracy claim is made.

## What the platform does

AIPL has two related workflows:

| Workflow | What it provides |
| --- | --- |
| **Compound-library screening** | SMILES validation with row-level rejection reasons, predicted endpoint values, uncertainty, conformal intervals or sets at a stated target coverage, Applicability Domain flags, and a prioritized shortlist. |
| **Benchmark evaluation** | Curated and checksummed datasets, seeded splits, structural/scaffold/temporal leakage audits, metrics with bootstrap confidence intervals, and an explicit refusal when a split fails the gate. |

A stated conformal coverage target is conditional on the method's exchangeability assumptions;
it is not a guarantee under dataset shift or a substitute for experimental validation. Screening
outputs are research signals for prioritization, not established measures of clinical or
laboratory performance.

### Why the gate matters

A scaffold split alone does not guarantee that near-duplicate molecules are separated. In this
campaign, `bbb_penetration` had two cross-boundary near-duplicate pairs among 381 test molecules;
`logd_chembl` had 175 among 4,121. The gate refused those runs instead of reporting their metrics.

The published split-sensitivity analysis makes the effect visible: on `bbb_penetration`, a
random split produced AUROC 0.9299 versus 0.7527 for the scaffold split, while the random split
had 14 near-duplicate pairs and 194 of 381 test molecules shared a scaffold with training data.
That random-split result is diagnostic evidence, not a reportable benchmark result. See
[`docs/benchmark/split_sensitivity.json`](docs/benchmark/split_sensitivity.json).

### Evidence from the campaign

| Measure | Result |
| --- | ---: |
| Planned runs | 21 |
| Completed runs | 21 |
| Reportable runs | 7 |
| Refused by the leakage gate | 14 |
| Curated corpora / structures | 14 / 70,532 |

For reportable runs, result records include a dataset digest, split, model configuration,
three-seed results and bootstrap confidence intervals (1,000 resamples in this campaign).
The results table distinguishes the first seed's bootstrap interval from the range across
seeds; they describe different sources of variation.

## Product and audit evidence

### Screening

Rejected input rows remain visible with their row numbers and reasons. The coverage view shows
the selected coverage, retained and set-aside counts, and the run's risk-coverage curve.

![Library validation panel showing rejected rows and reasons](img/web-library-validation.png)

![Coverage view showing the selected coverage and risk-coverage curve](img/web-coverage-dial.png)

Predictions include their uncertainty, conformal interval and Applicability Domain status.
Coverage and uncertainty are not substitutes for experimental measurements.

![Compound predictions with uncertainty, conformal intervals and domain flags](img/web-compound-intervals.png)

The prioritized shortlist is returned by the API with its scoring function shown in the
interface.

![Prioritized compound shortlist](img/web-prioritized-shortlist.png)

### Evaluation and provenance

Refused runs are first-class MLflow runs tagged `run.outcome=refused`; gated runs retain
their audit findings. Metrics are logged with `.ci_low` and `.ci_high`, alongside the run's
dataset digest and parameters.

![MLflow run tagged as refused](img/mlflow-refused-run.png)

![MLflow metrics and their confidence-interval bounds](img/mlflow-metrics-with-ci.png)

Additional captures show a gated run, metric charts and pinned parameters. See
[`docs/screenshots.md`](docs/screenshots.md) for how to reproduce the images.

## Get started

**Prerequisites:** Docker with Docker Compose, Git, and `make`.

```bash
git clone https://github.com/SamerKharboush/AIPL.git
cd AIPL
make up
```

The local stack exposes:

| Service | URL | Purpose |
| --- | --- | --- |
| Web dashboard | <http://127.0.0.1:8080> | Upload a compound library and inspect its Screening Report |
| API | <http://127.0.0.1:8000> | Submit and retrieve screening jobs |
| MLflow | <http://127.0.0.1:5001> | Inspect tracked runs, metrics and provenance |

`make up` builds and starts the Docker Compose services in the background. Data and MLflow
history use local bind-mounted directories. Stop the stack with:

```bash
make down
```

The dashboard's curated-endpoint selector is populated from the checked-in curation
manifest. It fills the pinned corpus path and digest, exposes an optional date column, and
offers that endpoint's recorded nested-CV LightGBM capacity as an explicit preset. The
corresponding corpus must be present under `data/raw` (for example, through DVC); custom
local corpora remain supported. Completed reports can be exported as JSON, HTML, or PDF.

### Optional 10,000-row exit test

After installing the project dependencies, run the synthetic end-to-end throughput and
reproducibility check:

```bash
uv sync --all-groups
uv run python -m scripts.exit_test
```

The test submits a 10,000-row synthetic library through the job queue, then rebuilds the
submission from report provenance and compares the regenerated report byte-for-byte. This
checks the workflow and reproducibility contract; it is not an accuracy benchmark.

## Reproduce the benchmark campaign

Raw endpoint corpora are not included in the repository. Provide the source files locally;
the curation command writes pinned endpoint datasets and a manifest. The benchmark pipeline
is separate from starting the dashboard and takes substantially longer.
The ECFP and repaired-run commands produce isolated experiment records; they do not
overwrite or get mixed into the default MapLight results. Repair is an explicitly different
evaluation population and must not be presented as the unmodified benchmark.

<details>
<summary>Campaign commands and outputs</summary>

```bash
# Install the project and its tracking/data tools.
uv sync --all-groups

# Curate local source files into pinned endpoint datasets.
uv run python -m scripts.curate --raw-root /path/to/raw_data

# Run the seeded scaffold and temporal campaign.
uv run python -u -m scripts.benchmark_all --n-bootstrap 1000 --max-selection-rows 4000

# Run the ECFP-only ablation; it writes separate result files and does not replace MapLight.
uv run python -u -m scripts.benchmark_all --feature-set ecfp

# Optionally compare the explicitly repaired runs; these also remain separate.
uv run python -u -m scripts.benchmark_all --repair-leakage

# Run the split-sensitivity analysis after the campaign.
uv run python -m scripts.split_sensitivity --endpoint bbb_penetration

# Render the results from committed run records.
uv run python -m scripts.benchmark_report

# Pin local corpus files and validate result/report consistency.
uv run python -m dvc add data/raw
uv run pytest tests/test_benchmark_results.py tests/test_curation.py -q
```

The campaign runner writes one result file per endpoint and split; refusals are retained with
their reasons. The report renderer computes no metrics: it reads the result records and
preserves their confidence intervals and audit outcomes. The DVC pointer is committed, not
the raw corpora. Configure an accessible DVC remote if corpus objects need to be shared
between machines.

</details>

## Development checks

```bash
uv sync --all-groups
uv run ruff check .
uv run ruff format --check .
uv run mypy src scripts
uv run pytest -q
(cd src/admet_web && npm run lint && npm run typecheck && npm test && npm run build)
```

The default test command deselects slow benchmarks. Run those separately with
`uv run pytest -m slow`. The CI leakage-audit job also exercises a planted leaking split.

## Scope and limitations

- **Research screening only.** Predictions and shortlist rankings do not replace laboratory
  experiments, clinical assessment or expert review.
- **No in-harness external baseline yet.** The benchmark campaign reports its own audited
  results and refusals; it does not establish superiority over other tools.
- **No hosted instance.** The web app, API and MLflow UI run locally through Docker Compose.
- **Raw corpora are not vendored.** Reproducing the campaign requires obtaining the source
  datasets and configuring access to them.

The project's guarantees are intentionally not configurable away: there is no skip-audit,
skip-gate or skip-disclaimer flag. See [`docs/SPEC.md`](docs/SPEC.md) for the rationale,
[`docs/benchmark/RESULTS.md`](docs/benchmark/RESULTS.md) for the campaign records, and
[`GLOSSARY.md`](GLOSSARY.md) for project terminology.

## License

[MIT](LICENSE).
