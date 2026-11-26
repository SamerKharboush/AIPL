# ADMET Intelligence Platform — open items

The build spec is `docs/SPEC.md`; the build order is `docs/PLAN.md`. This directory holds the
work that is **not** a phase: decisions waiting on a human, spec rows no phase claims, and
defects found in review that were deliberately left alone.

Phases 0-4 are committed (`bb21a48`). Phase 5 is in progress, split as 5a `admet_api`,
5b `admet_web`, 5c deployment + CI.

| # | Ticket | Blocks |
| --- | --- | --- |
| 01 | Run the benchmark campaign on real data | every accuracy claim in SPEC.md §5 |
| 02 | Branch A dependency approval (torch, chemprop, CheMeleon) | Phase 3b |
| 03 | Branch C dependency approval (TabPFN) | Phase 3b |
| 04 | PDF backend for the Screening Report | Phase 5a completion |
| 05 | `_IdentityMetaLearner` cannot blend, only select | ADR-0002 fidelity |
| 06 | Branch B default hyperparameters are test-scale | the §1.2 accuracy target |
| 07 | ASAP/OpenADMET temporal blind source has no implementation | SPEC.md §4 Benchmarks |
| 08 | ONNX / torch.compile export per endpoint | SPEC.md §4 Export, throughput |
