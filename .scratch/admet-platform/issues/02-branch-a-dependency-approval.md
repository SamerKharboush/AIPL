# Branch A dependency approval: torch, chemprop v2, CheMeleon weights

Status: ready-for-human
Type: task

`src/admet_models/branch_a.py` is an honest interface-only stub: `is_available()` returns
False, `unavailable_reason()` names the missing dependency, and every method raises
`NotImplementedError`. There is deliberately **no stand-in learner** — a fake Branch A would
let the stacking layer report a three-branch ensemble that does not exist.

Making it real needs a human decision on:

- **`torch`** — a large install (CUDA variant larger still), and the choice of CPU vs CUDA
  wheel changes the lockfile and the Docker image.
- **`chemprop>=2`** — SPEC.md §4 picks v2 specifically (~2x faster, ~3x less memory, Python
  API, multi-GPU; v1 retired).
- **CheMeleon pretrained weights** — these are a *data* artifact, not a package. Their licence
  needs reading before they go anywhere near a repo that promises no licence-encumbered
  training data (SPEC.md §2, out of scope). They also need a DVC entry and a digest, per
  non-negotiable 4.

Until this is approved, `StackedPredictor` can only ever select Branch B, which is also the
root of ticket 05.
