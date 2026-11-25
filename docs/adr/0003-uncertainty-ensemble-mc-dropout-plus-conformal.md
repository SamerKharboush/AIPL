# ADR-0003: Uncertainty = ensemble MC dropout, wrapped in Mondrian conformal, gated by an explicit Applicability Domain

- **Status:** Accepted
- **Date:** 2026-11-25

## Context

The platform's product promise is *decision-grade confidence*, so the uncertainty method is a
first-class architectural choice, not a wrapper.

The most directly relevant evidence is a 2026 study that benchmarked **eleven calibrated pipelines
across all 22 TDC ADMET datasets** (arXiv 2611.09373): LightGBM plus deterministic MLP, MC dropout,
SWAG, last-layer Laplace, post-hoc VBLL, and the ensemble versions of each. Findings we rely on:

- **Ensemble MC dropout had the best average rank on all three primary measures** — 2.73 on the
  endpoint's TDC metric, 3.54 on Brier (13 binary tasks), 2.67 on 90% interval score (9 regression
  tasks) — and ranked between 1st and 4th on *every* regression dataset.
- **Ensembling is what matters more than the specific Bayesian approximation.** Holm-adjusted tests
  could not separate the other four ensemble pipelines from the leader on the TDC metric.
- **LightGBM took the most per-dataset wins** on the TDC metric and Brier and could not be ruled out
  as best — so a tree baseline must stay in the UQ comparison, not just the accuracy comparison.
- **Evaluation design is the dominant error source.** With a single seed and a single held-out fold,
  the full-grid leader was recovered only **37.2%** (TDC), **20.4%** (Brier) and **39.2%**
  (interval) of the time. A single validation split picked the same configuration as all five inner
  folds only **19.2%** (LightGBM) / **17.8%** (MLP) of the time.
- Crucially, that study **did not include conformal prediction or evidential methods** — so its
  leader is the best-evidenced *point* UQ method, not a coverage guarantee.

Separately, conformal prediction supplies distribution-free coverage *conditional on
exchangeability* — an assumption molecular data routinely breaks, because new compounds come from a
shifted region of chemical space. A 2025 study pairing a kNN Applicability Domain with conformal
regression found the AD could distinguish predictions whose uncertainty estimates were more
reliable (inside) from less reliable (outside). Reviews note ADME specifically lags bioactivity and
toxicity in conformal adoption — which is the opportunity here.

## Decision

Three layers, all mandatory, all reported:

1. **Base uncertainty: ensemble MC dropout** on Branch A/C, plus the LightGBM branch's own
   variance. 5 members × MC dropout samples. This is the measured best average rank across the 22
   endpoints.
2. **Coverage guarantee: Mondrian (class/bin-conditional) split conformal** on top, calibrated on a
   held-out conformal set that is *never* used for training or model selection. Binary endpoints get
   a Conformal Set; regression endpoints get a Conformal Interval at a user-chosen level.
   Mondrian — not plain split conformal — because ADMET classes are heavily imbalanced and marginal
   coverage hides minority-class under-coverage.
3. **Exchangeability gate: an explicit kNN Applicability Domain** in the Branch-A embedding space,
   reported per compound. Out-of-domain compounds carry an explicit Liability Flag stating the
   conformal guarantee is weakened, rather than a silently wrong interval.

Reporting contract per endpoint: ECE (10-bin) + Brier for binary; 90% interval score + absolute
coverage error for regression; **plus** the empirical conformal coverage, the risk–coverage curve,
and bootstrap CIs on all of them.

Model selection contract, taken directly from the study's negative results: **nested CV with 5
inner folds and multiple seeds**. A single split is explicitly disallowed for selection — it agrees
with the full-grid choice less than one time in five.

## Consequences

- Training cost rises ~5× from ensembling, and we hold out an extra conformal calibration split, so
  usable training data shrinks. Both are paid knowingly; they are the product.
- Reported coverage will sometimes miss its target under shift. We surface that rather than hide it
  — the AD flag and the risk–coverage curve are how a chemist sees it.
- We can make a falsifiable claim competitors cannot: *at 60% coverage, error on this library is
  X ± CI*.

## Alternatives rejected

- **Evidential deep learning alone** (ADMETlab 3.0's approach). Not represented in the 22-dataset
  comparison, and it offers no coverage guarantee.
- **A single deterministic model with a softmax score.** Deterministic MLP was significantly worse
  than the leader on Brier; a softmax score is not a calibrated probability.
- **Plain split conformal.** Hides minority-class under-coverage on imbalanced ADMET endpoints.
- **Skipping the Applicability Domain** because conformal "already guarantees coverage". It does not
  under covariate shift, which is the normal case in prospective screening.
