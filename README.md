# ADMET Intelligence Platform

A reproducible molecular screening and decision-support application. A chemist uploads
~10,000 SMILES and receives a report with predicted properties, calibrated confidence,
data-quality warnings and a prioritized shortlist.

**This is a research-screening tool, not a replacement for experimental validation or clinical assessment.**

> **The benchmark campaign has been run, and the audit refused most of it.** 21 runs were
> planned across 14 curated corpora (70,532 structures), and all 21 completed. **7 produced
> reportable numbers. 14 were refused by the leakage gate.** The refusals are published
> alongside the results in [`docs/benchmark/RESULTS.md`](docs/benchmark/RESULTS.md), each
> with the finding that caused it. `docs/SPEC.md` §5 remains a **capability comparison, not an accuracy result**:
> no baseline has been re-run inside this harness, so no competitive claim is made here.

That ratio is the headline, not a footnote. A platform that reports a number for every
endpoint it is asked about is not measuring the same thing this one is.

## Why you can trust these numbers more than the usual ones

Every claim below is checked by a test or derived from a committed result file, not asserted.

**It refuses.** 14 of 21 runs emitted no metric at all, because near-duplicate pairs
straddled the train/test boundary — `bbb_penetration` over 2 analog pairs in 381 test
molecules, `logd_chembl` over 175 in 4121. Those pairs have *different* Bemis-Murcko
scaffolds, so a scaffold split never separated them, and a tool that only does scaffold
splitting would have reported a confident number. A refusal is an output here: it is written
to the result file with its reason, logged to MLflow as `run.outcome=refused`, rendered into
`RESULTS.md`, and `tests/test_benchmark_results.py` fails if a recorded result carries a
finding above `info`.

**The numbers are lower than the published ones, on purpose.** Scaffold-split AUROC on Ames
is 0.7591 [0.7458, 0.7947]; leaderboard entries on the same underlying collection sit higher.
`scripts/split_sensitivity.py` isolates why. Holding the corpus, the features, the model, the
capacity, the fractions and the seed fixed and changing *only* how the test set is chosen,
`bbb_penetration` moves from **AUROC 0.7527 to 0.9299**, and conformal coverage on the
minority class from **0.571 to 0.873** — a swing larger than the gap between most published
ADMET models. The audit's verdict on the better-looking arm is the point: the random split
leaks 14 near-duplicate pairs and puts **194 of its 381 test molecules (50.9%) on a scaffold
that also appears in training**. Both arms are recorded in
`docs/benchmark/split_sensitivity.json` with the audit's findings attached, and neither is
written into `docs/benchmark/results/` or served by the API — a number from a refused split
is evidence about the protocol, not a result.

**Nothing is reported without its uncertainty.** Every metric carries a bootstrap CI over
1000 resamples, three seeds, a 64-character dataset digest, the split kind and the capacity
nested CV chose. Conformal coverage is reported per class, not just overall, because an
aggregate of 0.894 can hide a minority class at 0.876.

**It finds its own bugs.** The first rendering of this report showed `error_at_coverage` with
a confidence interval that did not contain its own estimate. That exposed two real defects —
the campaign passed the ensemble's *uncertainty* where a confidence was expected, inverting
the risk-coverage curve, and the bootstrap resampled errors without their confidences, so the
interval described a different quantity. Both are fixed, both are pinned by tests, and all
seven gated endpoints were recomputed: on `aqueous_solubility_ons` the metric moved from
0.8852 to 0.8185, which is now *below* that endpoint's MAE of 0.8590 — the direction
selective prediction requires and the direction the broken version denied. The arithmetic
that caught it is in `tests/test_risk_coverage.py`.

### What it looks like

#### A refusal is a first-class result

The run below produced no metric. It is still a full MLflow run, with `run.outcome=refused`
and the `refusal.reason` that caused it — here two cross-boundary pairs above count-Tanimoto
0.85 on `bbb_penetration_b3db`. Nothing is silently dropped, so the refusal rate is auditable
rather than invisible.

![An MLflow run recorded as refused, carrying the leakage finding that caused it](img/mlflow-refused-run.png)

A run that passes the audit is tagged `run.outcome=gated` and carries the audit's findings
alongside its metrics — including `info` findings such as a temporal check that could not run.

![An MLflow run recorded as gated, with its audit findings attached](img/mlflow-gated-run.png)

#### Every number arrives with its interval

Bootstrap confidence intervals are not an optional extra: each metric is logged as a triple
of `<metric>`, `<metric>.ci_low` and `<metric>.ci_high`, so a point estimate cannot be read
without its uncertainty.

![MLflow metrics logged with ci_low and ci_high beside every value](img/mlflow-metrics-with-ci.png)

![AUROC charted beside its lower and upper confidence bounds](img/mlflow-metric-charts.png)

#### Every run is pinned to its inputs

The dataset digest, the near-duplicate threshold, the resolved LightGBM capacity and the
determinism flags are all recorded on the run. A result is tied to a digest, not to a dataset
name, and the same inputs re-run to the same numbers.

![MLflow parameters showing the dataset digest, threshold and resolved hyperparameters](img/mlflow-pinned-parameters.png)

#### The screening dashboard

A compound library goes in and a Screening Report comes back. What it rejects is shown before
anything it predicts: here 5 of 1205 rows failed to parse, each with its row number, the
reason and the offending string.

![The library validation panel listing every rejected row with its reason](img/web-library-validation.png)

Coverage is the primary control. Rather than scoring every compound, the dial retains the
most-confident fraction and reports the error at that coverage — 1080 retained, 120 set
aside, error 0.6018 at 90% target coverage.

![The coverage dial with its risk-coverage curve](img/web-coverage-dial.png)

No point prediction appears without an interval. Each cell carries its uncertainty, its
conformal interval at the stated target coverage, and an applicability-domain flag when the
compound sits outside the training distribution.

![Per-compound predictions with conformal intervals and out-of-domain flags](img/web-compound-intervals.png)

The shortlist is ranked by the API, not by the browser, and the scoring function is printed
above the table. Coverage filtering hides rows; it never silently re-ranks them.

![The prioritized shortlist with its scoring function stated above the table](img/web-prioritized-shortlist.png)

### What is still missing

- **No in-harness baseline.** `docs/SPEC.md` §5.2 rule 7 requires any compared baseline to be
  re-run in this harness. None has been, so the published reference points in `RESULTS.md`
  are printed as context with their sources and **no delta is computed**. This is the single
  largest gap, and until it closes nothing here is a competitive claim.
- **14 runs have no reportable number.** Refusing is correct, but it is not the same as
  measuring. An opt-in leakage-repair path now exists (`--repair-leakage`: it removes test
  molecules that have a near-twin in training, re-audits, and refuses outright if more than
  10% of the test set would go). It is off by default and **no published result uses it**.
  On `bbb_penetration` it has been shown to work — 2 of 381 test molecules removed (0.52%,
  the same two for every seed), the re-audit clean, AUROC 0.7491 against 0.7527 on the
  unrepaired split, which is the direction a strictly harder test set has to move. That arm
  is deliberately **not** committed: mixing a repaired number into a table of strict-protocol
  numbers would make the column mean two different things.
- **The result files are not uniform.** The seven runs regenerated after the repair pass
  landed carry a `repair` block recording `enabled: false`; the fourteen written before it
  existed carry no such block. Absence means the same thing as `enabled: false`, but it has
  to be read rather than seen.
- **The screenshots above are from a local run**, not a hosted deployment. There is no public
  instance to point at.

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
uv run mypy src scripts
uv run pytest -q                    # benchmarks deselected; stays fast
uv run pytest -m slow               # Phase 5a throughput benchmark lane
(cd src/admet_web && npm run lint && npm run typecheck && npm test && npm run build)
```

`tracking` holds MLflow; it is not a runtime API dependency. `uv run pytest -q` carries
`-m 'not slow'` in `pyproject.toml`. The named CI job `leakage-audit` runs
`uv run pytest tests/test_gate.py tests/test_audit.py tests/test_ci_leakage_audit.py -q`
and includes a planted leaking split that must be refused.

## Full validation run

Six steps take a clean checkout to a benchmarked platform. Each one is re-runnable and
each one writes its own evidence, so a run that stops partway can be resumed rather than
restarted.

The raw corpora are **not** vendored (see MLflow and DVC below). Step 1 needs a directory
holding them; point `--raw-root` at it.

```bash
# 0. environment and gates -- do not benchmark a checkout that does not pass these
uv sync --all-groups
uv run ruff check . && uv run ruff format --check . && uv run mypy src scripts && uv run pytest -q

# 1. curate the raw corpora into pinned endpoint CSVs + a manifest
uv run python -m scripts.curate --raw-root /path/to/raw_data
#    -> data/raw/<endpoint>.csv, docs/benchmark/curation_manifest.json
#    Standardizes, drops censored measurements, collapses replicates at the InChIKey
#    skeleton, and records a sha256 content digest per endpoint. Nothing downstream
#    accepts a corpus whose digest does not match the manifest.

# 2. run the campaign: every endpoint on a scaffold split, dated endpoints also temporal
uv run python -u -m scripts.benchmark_all --n-bootstrap 1000 --max-selection-rows 4000
#    -> docs/benchmark/results/<endpoint>.<split>.json  (one file per run)
#    One subprocess per run, smallest corpus first, so an interruption costs one run and
#    a re-run skips whatever already has a result file. Hyperparameters come from nested
#    CV with the test rows removed from the array; three seeds; bootstrap CIs on every
#    metric; the leakage gate can refuse a run, and a refusal is written out as a result
#    with its reason rather than dropped. Hours, not minutes.
#    Single endpoint: uv run python -m scripts.benchmark --endpoint bbb_penetration --split scaffold

# 3. the split-sensitivity arm -- the measurement that is this project's actual claim
uv run python -m scripts.split_sensitivity --endpoint bbb_penetration
#    -> docs/benchmark/split_sensitivity.json
#    Holds corpus, features, model, hyperparameters and seed fixed and changes only the
#    split, then reports each arm's primary metric, its conformal coverage overall and
#    per class, and the audit's verdict on it. Needs step 2's hyperparameter cache for
#    that endpoint, so run it after the campaign, not before.

# 4. render the report
uv run python -m scripts.benchmark_report
#    -> docs/benchmark/RESULTS.md
#    Computes nothing: every number is copied from a result file with its CI attached.
#    Published reference points are printed as context with their sources and retrieval
#    dates, and no delta against them is computed -- the row counts and the splits are
#    not comparable, and docs/SPEC.md 5.2 rule 7 (baselines re-run in this harness) is
#    not satisfied, so no competitive claim is available from this table.

# 5. pin the corpora and let the results police themselves
uv run python -m dvc add data/raw
uv run pytest tests/test_benchmark_results.py tests/test_curation.py -q
#    Checks every committed result for its 64-char dataset digest, >=3 distinct seeds,
#    split kind, model version and selected capacity, a finite CI on every metric, a
#    stated reason on every refusal, and agreement between the result files and
#    RESULTS.md. Then commit the .dvc pointer -- never the corpora.
```

Step 5 is what licenses the campaign claims at the top of this file, and the claims cannot
drift from it: `tests/test_readme_guarantees.py` recomputes the refusal count from the
committed result files and fails if the README states a different one. The API's
`NOT_BENCHMARKED_STATEMENT` banner in `src/admet_api/screening_report.py` is pinned the same
way by `tests/test_api_report.py`, so that string and its test move together. A disclaimer
weakened ahead of the evidence fails the suite, which is the point.

### Then run the platform

```bash
make up                                  # API :8000, web :8080, MLflow :5001
uv run python -m scripts.exit_test       # 10,000-row end-to-end report + byte-for-byte replay
make down
```

`scripts.exit_test` starts its own API, POSTs a 10,000-row CSV, times the complete
Screening Report through the real job queue, then rebuilds the submission from the
report's own provenance block and compares the regenerated report byte for byte. The
MLflow UI on <http://127.0.0.1:5001> shows every campaign run from step 2 with its seed,
digest, split kind, resolved hyperparameters, metrics with `.ci_low` / `.ci_high` and
leakage findings, including the refused ones.

## MLflow and DVC

MLflow uses a local file store: `./mlruns` by default, overridable only by
`ADMET_MLFLOW_DIR` (a directory path, never a server URI). Campaign and screening runs
log the seed, dataset digest, split kind, model version, resolved hyperparameters, every
metric with `.ci_low` / `.ci_high`, and leakage findings. A refused run is logged as
`run.outcome=refused` with `refusal.reason`; it is never dropped. No tracking call lives in
`chemops`, `trustbioeval` or `admet_models`.

Opt-in leakage repair is recorded separately in `repair_trace.json`, including whether
repair was applied, candidate and removed test rows, reasons, and pre-repair findings.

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
- [benchmark/RESULTS.md](docs/benchmark/RESULTS.md) — every campaign number with its CI, and
  every refusal with its finding
- [screenshots.md](docs/screenshots.md) — how each image in this README is reproduced
- [GLOSSARY.md](GLOSSARY.md) — project vocabulary

## License

[MIT](LICENSE). This is a research-screening tool, not a replacement for experimental
validation or clinical assessment, and the licence disclaims warranties accordingly.
