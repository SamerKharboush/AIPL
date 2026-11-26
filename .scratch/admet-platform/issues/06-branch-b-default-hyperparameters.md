# Branch B's default hyperparameters are test-scale, not baseline-scale

Status: ready-for-agent
Type: task

`src/admet_models/branch_b.py` `_base_params()` defaults to roughly `n_estimators: 25`,
`num_leaves: 7`. Those are sized so the test suite finishes in seconds on this machine.

ADR-0002 and SPEC.md §4 describe Branch B as a LightGBM-on-MapLight-features model that "took
the most per-dataset wins across 22 TDC endpoints". SPEC.md §1.2 sets the accuracy target as
matching or beating MapLight+GNN on a majority of the 22 endpoints. A 25-tree, 7-leaf model
will not come near that, so the campaign would measure a strawman of our own baseline and the
gap would be reported as if it were the method's.

The fix is not simply larger numbers. It needs:

- Real defaults for a real run, chosen by the nested-CV search (`trustbioeval.nested_cv`), not
  by hand.
- A separate, explicitly test-scale configuration the suite passes in, so test speed is not
  purchased by weakening the shipped default.
- The chosen hyperparameters recorded in the Model Card, since they are part of what a reader
  needs to reproduce the number.

Blocks ticket 01: running the campaign against the current defaults would waste the compute.
