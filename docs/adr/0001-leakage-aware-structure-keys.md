# ADR-0001: Deduplication and leakage detection use stereo-aware Structure Keys, not canonical SMILES

- **Status:** Accepted
- **Date:** 2026-11-25

## Context

Published ADMET model rankings are not trustworthy, and the documented causes are all data-handling
bugs rather than modelling errors. A February 2026 critical assessment of the top-three models on
each of the 22 Therapeutics Data Commons (TDC) ADMET endpoints found:

- Only 3 of 10 audited architectures passed reproducibility checks (CaliciBoost, MapLight,
  MapLight+GNN). Others had broken code links, unbuildable environments, or unpinned dependencies
  that failed at import.
- **MiniMol's pretraining corpus leaked test molecules** because it was filtered on *canonical
  SMILES*. Stereoisomers and tautomers of test compounds slipped through the filter — the authors'
  worked example is danazol, where the test set holds a specific stereoisomer and the pretraining
  set holds a stereochemistry-free form.
- Two models re-split the full dataset with a hard-coded seed before hyperparameter tuning, so
  validation sets overlapped the public test sets. After the fix, one dropped from 1st to 3rd on
  `ppbr_az` and the other from 2nd to 8th on `caco2_wang`.
- A deliberate-overfitting control placed in the top three on **10 of 22** endpoints versus
  **2 of 22** for the honest equivalent — the leaderboard rewards test-set reuse.

Source: *Critical Assessment of ML models for ADMET Prediction in TDC leaderboards*, bioRxiv,
Feb 2026 — <https://www.biorxiv.org/content/10.64898/2026.02.26.708193v1.full>

## Decision

1. **Identity is a Structure Key, never a SMILES string.** Dedup and leakage checks run at two
   levels: full InChIKey (stereo-sensitive) and the 14-character InChIKey skeleton block
   (stereo- and, in practice, tautomer-insensitive). A match at *either* level is a duplicate for
   leakage purposes.
2. **Tautomers are canonicalized before keying**, so tautomer pairs collapse rather than passing as
   distinct molecules.
3. **Near-duplicate detection runs in addition to exact keying** — ECFP4 Tanimoto above a
   configured threshold across a Split boundary is reported, not silently allowed.
4. **A Split is invalid until its Leakage Report is clean.** The evaluation harness refuses to emit
   metrics for a Split whose audit has not run or has findings above the configured severity.
5. **Hyperparameter selection may only see the training and validation folds.** Selection runs
   inside nested cross-validation; the test fold is touched exactly once, at the end.
6. **Every evaluation corpus is pinned by Dataset Digest**, recorded alongside every metric.

## Consequences

- Our published numbers will often be *lower* than leaderboard numbers for the same endpoint. That
  is the point: the gap is the leakage the leaderboard did not remove. We report both our audited
  number and the leaderboard number, with the audit that explains the difference.
- Keying costs an InChI generation per molecule (~milliseconds), negligible against inference.
- Some public datasets will shrink noticeably after tautomer-aware dedup. The shrinkage is recorded
  in the Model Card.

## Alternatives rejected

- **Canonical-SMILES dedup** — the exact failure mode above.
- **Trusting upstream dataset splits** — TDC datasets lack version control, which the assessment
  names as the main source of irreproducibility.
