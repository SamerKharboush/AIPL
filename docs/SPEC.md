# ADMET Intelligence Platform — Specification

**Status:** draft for review · **Date:** 2026-11-25 · **Owner:** Samer

This document states what the platform is, the technology it uses, how it differs from the
alternatives, and — critically — **how that difference is proven rather than asserted**.

Companion documents: [`../GLOSSARY.md`](../GLOSSARY.md) (vocabulary) and
[`adr/`](adr/) (architecture decisions).

---

## 1. The honest positioning

The tempting claim is "our model is more accurate than ADMETlab, ADMET-AI, pkCSM and SwissADME."
**That claim is not currently provable by anyone, including them**, and this is the single most
important finding of the research behind this spec.

What the 2026 literature actually establishes:

- A critical assessment of the top-three TDC ADMET leaderboard models across all 22 endpoints found
  **only 3 of 10 architectures reproducible**; two had direct train/test leakage from a hard-coded
  re-split before hyperparameter tuning; one foundation model's pretraining corpus contained test
  molecules because it was deduplicated on canonical SMILES and missed stereoisomers and tautomers.
  A deliberately overfit control reached the top three on **10 of 22** endpoints versus **2 of 22**
  honest. The leaderboard rewards test-set reuse.
  ([bioRxiv, Feb 2026](https://www.biorxiv.org/content/10.64898/2026.02.26.708193v1.full))
- A calibrated-UQ study across the same 22 datasets found that with a **single seed and a single
  held-out fold**, the full-grid best configuration is recovered only **20–39%** of the time, and a
  single validation split agrees with 5-fold inner selection **under 20%** of the time.
  Most published ADMET comparisons are built on exactly that single-split design.
  ([arXiv 2611.09373](https://arxiv.org/html/2611.09373))
- No head-to-head, independent, leakage-audited benchmark of ADMETlab 3.0 vs ADMET-AI vs pkCSM
  exists. Their accuracy claims are developer-reported, on different data, with different splits.

So the differentiator is not a number. **It is that this platform makes ADMET predictions
*decidable*** — it tells a chemist how much to trust each number, on which compounds, with a
guarantee and an audit trail — and it reports its own accuracy under a protocol strict enough that
the number means something.

> **Positioning:** every competitor optimizes the reported metric. This platform optimizes the
> *decision*. Accuracy is a requirement; trustworthiness is the product.

That is a claim we can win on, defend in review, and prove. "Most accurate" is not.

### 1.1 What we will be able to claim, with evidence

| Claim | How it is proven | Can a competitor match it today? |
| --- | --- | --- |
| Calibrated: stated confidence matches observed frequency | ECE + Brier + 90% interval score per endpoint, bootstrap CIs | ADMETlab 3.0 reports evidential uncertainty; nobody reports ECE per endpoint |
| Guaranteed coverage: a 90% interval contains the truth ~90% of the time | Mondrian split conformal, empirical coverage reported per endpoint and per class | No mainstream ADMET web tool ships conformal sets |
| Leak-free: our metrics are not inflated by train/test contamination | Leakage Report per Split, stereo/tautomer-aware Structure Keys, Dataset Digests | The audit shows the leaders are not leak-free |
| Honest selection: our best config was not picked on the test set | Nested CV, 5 inner folds, multiple seeds, test fold touched once | The UQ study shows single-split selection is the norm |
| Know-when-you-don't-know: out-of-domain compounds are flagged | Explicit kNN Applicability Domain in embedding space | SwissADME/pkCSM have no AD; applicability is implicit |
| Selective screening: "at 60% coverage, error is X" | Risk–coverage curve shipped in every Screening Report | Unique — no competitor exposes a coverage dial |
| Reproducible: a report regenerates bit-for-bit | Seeded runs, locked env, MLflow + DVC, Dataset Digest in every report | Web servers cannot offer this at all |
| Scale: 10,000 molecules in one submission | Benchmarked throughput | pkCSM caps ~100, SwissADME ~200; ADMET-AI is the fast one |

### 1.2 Accuracy target (separate, and modest on purpose)

**Target: match or beat MapLight+GNN on a majority of the 22 TDC ADMET endpoints under our own
audited protocol, and report both our audited number and the leaderboard number side by side.**

MapLight+GNN is the right target because it is one of only three architectures that survived the
reproducibility audit, and it kept or improved its rank on 18 of 22 endpoints after correction.
Beating an unreproducible leaderboard entry would prove nothing.

We expect our audited numbers to be **lower than published leaderboard numbers on some endpoints**.
The gap is the leakage. We publish the gap. That is a feature of the project, not an embarrassment,
and the Model Card says so explicitly.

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

---

## 2. Scope

### In scope

1. **Compound Library upload** — CSV of SMILES, up to 10,000 rows per submission.
2. **Standardization** — validate, sanitize, strip salts/solvates, neutralize, canonicalize
   tautomers, compute Structure Keys, fingerprints and descriptors.
3. **Prediction** — multi-endpoint ADMET (solubility, permeability/Caco-2, CYP inhibition, hERG,
   BBB, bioavailability, PPBR, VDss, clearance, Ames, DILI, and the remaining TDC endpoints).
4. **Confidence** — per-compound uncertainty, Conformal Set/Interval, Applicability Domain status.
5. **Data audit** — duplicates, scaffold overlap, temporal leakage, label inconsistency, salt and
   stereochemistry anomalies in the user's own library.
6. **Prioritization** — multi-endpoint desirability score with explicit, editable weights;
   confidence-penalized ranking; Liability Flags with provenance.
7. **Screening Report** — HTML + PDF + JSON, fully reproducible, with Dataset Digests and model
   versions.
8. **Platform** — FastAPI REST API, React dashboard, MLflow experiment tracking, DVC data
   versioning, Docker deployment, GitHub Actions CI.

### Explicitly out of scope

- Generative design / molecule optimization.
- Docking, MD, or any 3D structure-based prediction.
- Clinical, regulatory or safety determinations. The tool is research screening; every report
  carries that statement and it is not removable by configuration.
- Proprietary / licence-encumbered training data.

### Non-goals that look like goals

- **Topping the TDC leaderboard.** Explicitly not a goal; §1 explains why.
- **Supporting every published endpoint.** Fewer endpoints with honest calibration beats 119
  endpoints with developer-reported accuracy.

---

## 3. Architecture

```
                    ┌───────────────────────────────────────┐
  Compound Library  │          admet_api (FastAPI)          │  Screening Report
  (CSV of SMILES) ──▶   async jobs · provenance · auth      ├──▶ HTML / PDF / JSON
                    └───────────────┬───────────────────────┘
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        ▼                           ▼                           ▼
┌───────────────┐          ┌─────────────────┐        ┌──────────────────┐
│   chemops     │          │  admet_models   │        │   trustbioeval   │
├───────────────┤          ├─────────────────┤        ├──────────────────┤
│ validate      │          │ A CheMeleon     │        │ metrics + CIs    │
│ standardize   │─features▶│   (Chemprop v2) │─preds─▶│ calibration/ECE  │
│ tautomers     │          │ B LightGBM      │        │ conformal        │
│ StructureKey  │          │   (MapLight fx) │        │ risk–coverage    │
│ ECFP/desc     │          │ C TabPFN head   │        │ Applicability    │
│ scaffolds     │          │ ─────────────── │        │   Domain         │
│ splits        │          │ stacking meta   │        │ LEAKAGE AUDIT    │
└───────┬───────┘          │ ensemble MCdrop │        └────────┬─────────┘
        │                  └─────────────────┘                 │
        └──────────────────────────┬──────────────────────────  ┘
                                   ▼
                  ┌────────────────────────────────┐
                  │  Reproducibility substrate     │
                  │  uv lock · DVC · MLflow ·      │
                  │  Dataset Digest · Docker · CI  │
                  └────────────────────────────────┘
                                   │
                                   ▼
                        admet_web (React dashboard)
                   library view · coverage dial · shortlist
```

Two rules keep this honest:

- **`trustbioeval` can refuse.** It is a gate, not a reporting layer: metrics are not emitted for a
  Split whose Leakage Audit has findings. A gate downstream of the models would be decorative.
- **No chemistry outside `chemops`, no metrics outside `trustbioeval`.** Both are independently
  usable and independently publishable.

---

## 4. Technology choices

| Layer | Choice | Why this and not the obvious alternative |
| --- | --- | --- |
| Chemistry toolkit | **RDKit** (+ `datamol` conveniences) | The only credible open option; everything else wraps it |
| Standardization | RDKit `MolStandardize` + explicit tautomer canonicalization | Default pipelines skip tautomers — the documented leakage vector (ADR-0001) |
| Identity | **InChIKey (full) + InChIKey skeleton (14-char)** | Canonical SMILES missed stereoisomers in a published model's dedup |
| Graph model | **Chemprop v2** backbone, **CheMeleon** descriptor-pretrained weights | v2: ~2× faster, ~3× less memory, Python API, multi-GPU; v1 retired. CheMeleon beats plain Chemprop 75% vs 32% on Polaris |
| Tabular model | **LightGBM** on MapLight-style feature union | Took the most per-dataset wins across 22 TDC endpoints; survived the audit |
| In-context model | **TabPFN-style** tabular foundation model on fused features | 2026 result: beat *fine-tuned* CheMeleon; built for the small-N regime ADMET lives in |
| Combination | Constrained stacking, selected by nested CV | No architecture wins all 22 endpoints; let the data choose per endpoint |
| Uncertainty | **Ensemble MC dropout** (best average rank over 22 datasets) | Deterministic MLP and Laplace were significantly worse on Brier |
| Guarantee | **Mondrian split conformal** | Marginal conformal hides minority-class under-coverage on imbalanced endpoints |
| Domain check | **kNN Applicability Domain** in embedding space | Conformal's exchangeability assumption breaks under chemical-space shift |
| Model selection | Nested CV, 5 inner folds, multi-seed | Single split agrees with 5-fold selection < 20% of the time |
| Benchmarks | **TDC ADMET (22)** + **Polaris** + **ASAP/OpenADMET temporal blind** | Temporal, blinded, lead-optimization data is the only realistic test |
| Data versioning | **DVC** + Dataset Digest in every result | TDC datasets have no version control — named as the main irreproducibility source |
| Experiments | **MLflow** | Run-level provenance; pairs with DVC |
| Packaging | **uv** + `src/` layout + locked env | The audit's failures were unbuildable environments and unpinned deps |
| Dataframes | **Polars** + Parquet | 10k-molecule libraries with wide feature matrices |
| Serving | **FastAPI** async + job queue; features cached per library | Compute Standardized Structures once, batch all endpoints over them |
| Export | **ONNX / torch.compile** per endpoint | Throughput target without shipping the full 3-branch stack |
| Frontend | **React** + the coverage dial as a first-class control | The coverage dial is the product differentiator; it is not a settings checkbox |
| CI | GitHub Actions: lint, types, tests, **and a leakage-audit job that fails the build** | A guarantee that is not enforced in CI is a README promise |

### 4.1 The one unusual engineering requirement

**The leakage audit runs in CI and can fail the build.** Not a notebook, not a pre-publication
check — a test. Every ADR-0001 rule has a corresponding test that fails if a Split regresses. This
is the cheapest thing in the stack and the reason the numbers will be worth quoting.

---

## 5. Competitive comparison

| Capability | **This platform** | ADMETlab 3.0 | ADMET-AI | pkCSM | SwissADME |
| --- | --- | --- | --- | --- | --- |
| Endpoints | 14 curated; **7 reportable, 14 refused** | 119 | 41 | ~30 | ~15 (rules + physchem) |
| Library size per run | 10,000 | bulk, web-limited | large-scale (its design goal) | ~100 | ~200 |
| Model family | CheMeleon + LightGBM + TabPFN, stacked | multi-task DMPNN + descriptors | Chemprop v2 | SVM / graph signatures | rules + ML |
| Point uncertainty | ensemble MC dropout | evidential deep learning | — | — | — |
| Coverage guarantee (conformal) | **Yes, Mondrian, reported** | No | No | No | No |
| Calibration reported (ECE/Brier) | **Yes, per endpoint, with CIs** | No | No | No | No |
| Risk–coverage / selective screening | **Yes, user-facing dial** | No | No | No | No |
| Applicability Domain, explicit | **Yes, per compound** | implicit | No | No | No |
| Leakage audit of own splits | **Yes, CI-enforced** | Not published | Not published | Not published | n/a |
| Dataset versioning / digest | **Yes** | No | No | No | No |
| Reproducible local run | **Yes, Docker + lock + seeds** | web server | **Yes, pip package** | web server | web server |
| Audit trail per report | **Yes** | No | No | No | No |
| Self-hostable | **Yes** | No | **Yes** | No | No |
| Peer-reviewed accuracy | not yet | Yes (NAR 2024) | Yes | Yes | Yes |

Read the last row honestly: **the incumbents have publications and we do not.** Our edge is the
eight rows above it, every one of which is a capability gap rather than a metric claim — which is
why it is defensible, and why a competitor cannot close it by retraining.

**Campaign status (2026-11-29).** The protocol in §5.2 has now been run against 14 curated
corpora (70,532 structures); see [benchmark/RESULTS.md](benchmark/RESULTS.md). 21 runs were
planned, all 21 completed, and **14 of the 21 were refused by the leakage gate** — in every
case for near-duplicate pairs crossing the train/test boundary whose Bemis-Murcko scaffolds
differ, which a scaffold split cannot separate. The endpoint count above counts corpora, not
claims: only 7 runs carry a quotable number. Rule 7 below is still unmet, so nothing in this
table may be read as a measured win over any column to its right.

### 5.1 How to beat each one

- **vs ADMET-AI** — the closest competitor and the right thing to fork conceptually. It is Chemprop
  v2 single-branch with no uncertainty. Beat it on representation (CheMeleon, 75% vs 32% win rate
  over plain Chemprop on Polaris) and own the entire trust layer it does not have.
- **vs ADMETlab 3.0** — it wins on breadth (119 endpoints) and has the NAR paper. Do not race on
  breadth. It reports evidential uncertainty but no calibration error and no coverage guarantee:
  compete on *whether the uncertainty is correct*, measured.
- **vs pkCSM / SwissADME** — different era. Beat them on scale (10,000 vs ~100–200), on being
  self-hostable and scriptable, and on having any uncertainty at all.
- **vs the TDC leaderboard** — do not compete. Publish the audited delta instead, and let the audit
  be the contribution.

### 5.2 The benchmark protocol that makes any claim here legitimate

A result is only quotable if all eight hold:

1. Dataset pinned by digest; the digest appears next to the metric.
2. Leakage Report clean (stereo + tautomer keys, near-duplicate scan, scaffold overlap).
3. Split is `scaffold` **and** `temporal` where dates exist; both reported.
4. Selection by nested CV, ≥5 inner folds, ≥3 seeds. Test fold touched once.
5. Bootstrap CIs on every number; no CI, no claim.
6. Calibration reported alongside accuracy — always both.
7. Baselines re-run by us in the same harness, not quoted from their papers.
8. The harness, config and seeds published with the result.

Rule 7 is the one that costs real time and the one that makes the comparison honest. Budget for it.

**Rule 7 is not satisfied.** No baseline in the §5 table has been re-run in this harness. Until
one is, `docs/benchmark/RESULTS.md` prints published reference points as context with their
sources and computes no delta, and no competitive accuracy claim is available from this
repository. The cheapest honest first step is an in-harness feature ablation (ECFP-only against
the MapLight union) on the same splits, which compares two models this harness actually ran.

---

## 6. Risks

| Risk | Mitigation |
| --- | --- |
| Our audited numbers look worse than competitors' published numbers | Lead with the audit; publish the delta and its cause. This is the narrative, not a defect |
| CheMeleon / TabPFN checkpoint licence or availability changes | Branch B (LightGBM) is a permanent, always-available fallback; the `Predictor` interface makes branches swappable |
| Conformal coverage fails under prospective chemical-space shift | Mondrian + explicit AD flag + risk–coverage curve surface it; never hidden |
| Scope creep toward 119 endpoints | §2 non-goal, enforced in review |
| A chemist over-trusts the shortlist | Research-screening disclaimer non-removable; Liability Flags carry provenance and confidence; out-of-domain compounds visually distinct |
| 10k throughput missed | Feature cache per library, batched multi-endpoint inference, ONNX export; throughput is a CI benchmark, not a hope |

---

## 7. Sources

- Critical Assessment of ML models for ADMET Prediction in TDC leaderboards — bioRxiv, Feb 2026 —
  <https://www.biorxiv.org/content/10.64898/2026.02.26.708193v1.full>
- Calibrated Uncertainty Quantification on TDC ADMET: What Can Be Resolved Across 22 Datasets? —
  arXiv 2611.09373 — <https://arxiv.org/html/2611.09373>
- Deep Learning Foundation Models from Classical Molecular Descriptors (CheMeleon) —
  arXiv 2506.15792 — <https://arxiv.org/abs/2506.15792>
- Tabular foundation models for in-context prediction of molecular properties —
  arXiv 2604.16123 — <https://arxiv.org/html/2604.16123>
- Chemprop v2: An Efficient, Modular ML Package for Chemical Property Prediction — Sept 2025 —
  <https://www.cambridge.org/engage/coe/article-details/68bb5b5b23be8e43d65c5cc5>
- ADMET-AI — <https://www.biorxiv.org/content/10.1101/2023.12.28.573531.full.pdf>
- ADMETlab 3.0 — Nucleic Acids Research 2024 —
  <https://academic.oup.com/nar/article/52/W1/W422/7642316>
- Conformal prediction-based ML in cheminformatics: current applications and new challenges —
  <https://www.sciencedirect.com/science/article/pii/S2667318525000030>
- Explicit Applicability Domain Calculations Can Help Determine When Uncertainty Estimates Are Less
  Reliable — ACS Omega — <https://pubs.acs.org/acsodf/article/11/3/4722/5075173/>
- ASAPDiscovery–Polaris–OpenADMET blind challenge —
  <https://github.com/polaris-hub/polaris-recipes/discussions/32>

**Caveat on sources:** several of the 2026 results above are preprints, not peer-reviewed, and the
leaderboard snapshots in them differ. Re-verify the live TDC and Polaris leaderboards before any
external claim. Treat §1.2's target as current-best-evidence, not settled fact.
