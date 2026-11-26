# Branch C dependency approval: TabPFN

Status: ready-for-human
Type: task

`src/admet_models/branch_c.py` is an interface-only stub on the same pattern as Branch A.

SPEC.md §4 selects a TabPFN-style tabular foundation model on the grounds that a 2026 result
had it beating *fine-tuned* CheMeleon, and that it is built for the small-N regime ADMET
actually lives in. That makes it the most interesting of the three branches and the one whose
absence costs the most.

Needs a human decision on: the package (`tabpfn`, and whether the client-API variant is
acceptable at all — it sends features to a remote service, which would break non-negotiable 5
and leak user libraries), its torch dependency (see ticket 02), and the licence.

Note the local-vs-API distinction carefully. A TabPFN that calls out to a hosted inference
endpoint cannot be used here: a Screening Report must regenerate from its own provenance
block, and a remote model version we do not pin makes that impossible.
