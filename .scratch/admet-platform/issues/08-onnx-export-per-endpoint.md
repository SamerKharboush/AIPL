# ONNX / torch.compile export per endpoint

Status: ready-for-human
Type: task

SPEC.md §4 has an **Export** row: "ONNX / torch.compile per endpoint", justified as hitting
the throughput target "without shipping the full 3-branch stack". No phase in `docs/PLAN.md`
claims it, so it would otherwise be lost between Phase 5's throughput benchmark and the spec.

Current position: Phase 5a measures throughput against the live Python predictors. If that
measurement already clears the threshold, this ticket is an optimization with no deadline and
should stay closed until there is a number saying otherwise — the Phase 5a report has the
measured figure.

It becomes real work when either:

- the measured throughput misses the 10,000-molecules target, or
- Branch A lands (ticket 02), since a torch model in the serving path is the case the Export
  row was written for.

Caveats to carry into the implementation, whenever it happens:

- An exported artifact is a **new model version** and needs its own entry in the provenance
  block. A report that regenerates must regenerate against the artifact that actually served
  it.
- Export must not silently change predictions. Round-trip equivalence against the Python
  model, within a stated tolerance, is the acceptance test.
- The conformal calibration is fitted in Python and is not part of the graph. Exporting the
  point model without carrying its calibration would break non-negotiable 2.
