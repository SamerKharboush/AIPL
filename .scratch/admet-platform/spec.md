# ADMET Intelligence Platform — open items

The build spec is `docs/SPEC.md`; the build order is `docs/PLAN.md`. This directory holds the
work that is **not** a phase: decisions waiting on a human, spec rows no phase claims, and
defects found in review that were deliberately left alone.

**Every phase in `docs/PLAN.md` is now built and committed** — Phase 0 through Phase 5
(`c4731a9`), with Phase 5 split as 5a `admet_api`, 5b `admet_web`, 5c the reproducibility
substrate. What remains is this list.

The single most important entry is **01**. Everything else is engineering; 01 is the
difference between a platform that *can* report trustworthy numbers and one that *has*.

| # | Ticket | Blocks |
| --- | --- | --- |
| 01 | Run the benchmark campaign on real data | every accuracy claim in SPEC.md §5 |
| 02 | Branch A dependency approval (torch, chemprop, CheMeleon) | Phase 3b |
| 03 | Branch C dependency approval (TabPFN) | Phase 3b |
| 04 | PDF backend for the Screening Report | SPEC.md §2 item 7 |
| 05 | `_IdentityMetaLearner` cannot blend, only select | ADR-0002 fidelity |
| 06 | Branch B default hyperparameters are test-scale | the §1.2 accuracy target |
| 07 | ASAP/OpenADMET temporal blind source has no implementation | SPEC.md §4 Benchmarks |
| 08 | ONNX / torch.compile export per endpoint | SPEC.md §4 Export, throughput |

## Closed

| # | Ticket | Closed by |
| --- | --- | --- |
| 09 | Docker images have never been built | both images built and run-verified on Kiri (WSL2) Docker; two run-time defects fixed |
| 10 | DVC is not in the lockfile and has no CI step | `dvc==3.67.1` pinned in the `data` group and in `uv.lock`; CI job `data-versioning` |

Tickets **06** and **07** are structurally done but deliberately stay open as
`ready-for-human`: 06 now *refuses* a run that does not state its LightGBM capacity, which
is as far as code can go — the real values come from nested CV under ticket 01 — and 07 has
registered, honestly-unavailable stubs but needs a human to settle package access and the
ASAP redistribution terms.
