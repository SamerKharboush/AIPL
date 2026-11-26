# The ASAP/OpenADMET temporal blind set has no source implementation

Status: ready-for-human
Type: research

SPEC.md §4 lists the benchmark set as **TDC ADMET (22) + Polaris + ASAP/OpenADMET temporal
blind**, and justifies the third on the grounds that temporal, blinded, lead-optimization data
is the only realistic test. SPEC.md §1.1 leans on it for the "honest selection" claim.

`src/admet_campaign/sources.py` implements `LocalCsvSource` (real) and `TDCSource`
(interface-only, names `pytdc` and the network as what is missing). There is **no Polaris
source and no ASAP/OpenADMET source at all** — not even a stub naming what is missing, which
is worse than a stub, because a reader of the source list cannot tell that two thirds of the
stated benchmark suite is absent.

Two things are needed, and the first is research a human has to do:

1. **What the access terms actually are.** A blind challenge set is blind — the labels may not
   be obtainable at all outside the challenge window, and if they are, the terms may forbid
   redistribution, which interacts with SPEC.md §2's no-licence-encumbered-data rule.
2. Once known: either a real source, or a stub on the `TDCSource` pattern that names the
   obstacle precisely. Add a stub either way, so the gap is visible in the code.

The temporal split machinery itself already exists (`chemops.split_temporal`, and
`check_temporal_violations` in the audit), so this is a data-access ticket, not a method one.
