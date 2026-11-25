# Glossary

The project's vocabulary. Use these terms exactly; do not drift to the listed synonyms.

## Chemistry

**Compound Library** — the set of molecules a chemist submits in one upload. Not "dataset" (that
means a training/evaluation corpus) and not "batch" (that means an inference batch).

**SMILES** — the input line notation for a structure, as supplied by the user. Unvalidated until
standardized.

**Standardized Structure** — a molecule after validation, sanitization, salt/solvate stripping,
charge neutralization and tautomer canonicalization. Everything downstream consumes Standardized
Structures, never raw SMILES.

**Structure Key** — the identity used for deduplication and leakage detection. Two levels:
*stereo-sensitive* (full InChIKey) and *stereo-insensitive* (InChIKey skeleton, first 14 chars).
Bare canonical SMILES is **not** a Structure Key — relying on it is the documented failure that
leaked test molecules into a published model's pretraining set (see ADR-0001).

**Scaffold** — the Bemis–Murcko framework of a Standardized Structure, used for scaffold splitting
and scaffold-overlap auditing.

**Endpoint** — one predicted ADMET property (e.g. `herg`, `caco2`, `cyp2d6_inhibition`). An
endpoint has a task type (binary / regression), a unit, and a primary metric.

## Evaluation and trust

**Split** — an assignment of Standardized Structures to train / validation / test. Always one of
`random`, `scaffold`, or `temporal`. A Split is invalid until it passes a Leakage Audit.

**Leakage Audit** — the check that no Structure Key, near-duplicate or scaffold crosses a Split
boundary, and that no test measurement predates its training measurements under a temporal Split.
Produces a Leakage Report.

**Applicability Domain (AD)** — the region of chemical space where a model's predictions are
trusted, computed from distance to training data. A prediction outside the AD is reported as
*out-of-domain*, never silently.

**Calibration** — the agreement between stated confidence and observed frequency, measured by
Expected Calibration Error (ECE) and Brier score for binary endpoints and by interval score and
coverage error for regression endpoints.

**Conformal Set / Conformal Interval** — the prediction set (binary) or interval (regression)
carrying a distribution-free coverage guarantee at a stated level, conditional on exchangeability.

**Risk–Coverage Curve** — error as a function of the fraction of compounds the model chooses to
predict on. The basis of the *selective screening* feature: a chemist picks a coverage, the
platform reports the error they are accepting.

**Dataset Digest** — the content hash pinning an evaluation corpus to a result. A reported metric
without a Dataset Digest is not a result.

## Product

**Prioritized Shortlist** — the ranked output: compounds ordered by a multi-endpoint desirability
score that penalizes predicted liabilities and low confidence.

**Liability Flag** — a human-readable warning on a compound (e.g. hERG risk, CYP inhibition,
out-of-domain), each traceable to the endpoint, model version and confidence that raised it.

**Screening Report** — the reproducible deliverable for one Compound Library: predictions,
confidence, Liability Flags, data-quality warnings, Prioritized Shortlist, and the full
provenance needed to regenerate it.

**Model Card** — the per-model document recording training data, Dataset Digest, Splits, metrics
with CIs, calibration, Applicability Domain and known limitations.
