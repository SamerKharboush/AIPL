# ADR-0002: Prediction stack = descriptor-pretrained D-MPNN embeddings + tabular in-context head, stacked

- **Status:** Accepted
- **Date:** 2026-11-25

## Context

The 2025–2026 evidence on molecular property prediction points away from "train a bigger graph
transformer" and toward two cheap, compounding wins:

1. **Descriptor-pretrained graph models beat the standard D-MPNN decisively.** CheMeleon is a
   ~10M-parameter foundation model that pretrains Chemprop's directed message-passing architecture
   on *classical molecular descriptors* rather than noisy assay data or biased QM simulations. Over
   58 Polaris + MoleculeACE datasets it wins **75%** of Polaris tasks against Random Forest 68%,
   fastprop 36% and **Chemprop 32%**; on MoleculeACE it wins **97%** of assays against Random
   Forest's 50%. (arXiv 2506.15792)
2. **Tabular in-context models on top of expressive representations beat fine-tuned molecular
   foundation models.** A 2026 study reports TabPFN-style in-context prediction combined with
   expressive representations consistently outperforming prior state of the art *including
   fine-tuned CheMeleon*, with Chemprop near the bottom of the win-rate table (~7%).
   (arXiv 2604.16123)
3. **Classical gradient boosting on good features remains extremely hard to beat**, and is the only
   family that survived the TDC reproducibility audit intact (MapLight / MapLight+GNN /
   CaliciBoost — ADR-0001). An independent calibration study across all 22 TDC ADMET datasets
   found LightGBM taking the most per-dataset wins on both the TDC metric and Brier score.
   (arXiv 2611.09373)

Nothing in the literature supports a single architecture winning across all 22 endpoints. ADMET
datasets are small (hundreds to low thousands of labelled molecules), heterogeneous in task type,
and the per-endpoint best model differs.

## Decision

A **three-branch stack**, trained per endpoint, combined by a constrained stacking meta-learner
selected inside nested cross-validation:

| Branch | Representation | Learner | Why |
| --- | --- | --- | --- |
| A | CheMeleon frozen embeddings (and optional light fine-tune) | MLP head | Best-evidenced graph representation; 10M params fits one GPU |
| B | MapLight-style feature union — ECFP4/6 counts, RDKit 2D descriptors, Avalon, atom-pair | LightGBM | The audit-surviving, per-dataset-win-taking baseline |
| C | Branch-A embeddings + top-k Branch-B descriptors | TabPFN-style in-context tabular model | The 2026 result that beat fine-tuned CheMeleon; excels exactly in the small-N regime ADMET lives in |

Rules:

- **Chemprop v2** is the D-MPNN implementation (Sept 2025 paper: algorithmic parity with v1 at ~2×
  speed, ~3× lower memory, multi-GPU, and a real Python API). v1 is retired upstream.
- **Multi-task where endpoints share chemistry, single-task where they do not** — decided per
  endpoint group by nested CV, not by assumption.
- **The meta-learner may select a single branch.** If LightGBM alone wins an endpoint honestly, we
  ship LightGBM alone and say so in the Model Card. No architecture is shipped for prestige.
- **Every branch is swappable behind one interface** (`admet_models.Predictor`). Representation
  research moves fast; the platform's value is the harness around it, not the backbone.

## Consequences

- Three branches cost ~3× training time per endpoint. Acceptable: these are small datasets, and the
  harness cost dominates nothing at inference because the stack is distilled/exported per endpoint.
- Inference throughput target (10,000 molecules) is met by caching Standardized Structures and
  features once per Compound Library and batching all endpoints over them.
- We inherit CheMeleon's and TabPFN's licences and checkpoint availability as a dependency risk;
  Branch B is the always-available fallback and must never be removed.

## Alternatives rejected

- **A single large SMILES transformer.** GLACIER's own finding is that compact models can
  outperform substantially larger foundation models — parameter count is not the lever.
- **Chemprop v2 alone**, as ADMET-AI does. It is the branch every 2026 paper beats.
- **Reproducing a leaderboard-topping submission.** ADR-0001 explains why those numbers are not a
  target.
