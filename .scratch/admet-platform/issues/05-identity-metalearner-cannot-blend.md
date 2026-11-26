# `_IdentityMetaLearner` can only select a branch, never blend them

Status: ready-for-human
Type: grilling

Found in the Phase 3 review and deliberately left alone rather than fixed.

ADR-0002 chooses **constrained stacking, selected by nested CV**, on the reasoning that no
architecture wins all 22 TDC endpoints, so the data should choose per endpoint.
`src/admet_models/stacking.py` currently satisfies the weaker version of that: its
`_IdentityMetaLearner` picks the single best-performing branch and uses it. It cannot produce
a weighted blend of two branches.

Why it was not fixed:

- It is **moot today**. Branches A and C are unavailable stubs (tickets 02, 03), so there is
  exactly one branch to choose from and a blend would be a weighted average of one thing.
- Writing the constrained-weight meta-learner now would mean writing it against a single
  input and testing it with fakes, which is how a blending layer that has never blended
  anything real ends up in the tree looking finished.

What it blocks: the moment Branch A or C lands, selection-instead-of-blending becomes a real
narrowing of ADR-0002 and should be implemented properly — non-negative weights summing to 1,
fitted on the inner CV folds, never on the test fold.

A reviewer should check: `_IdentityMetaLearner.fit` deliberately stores nothing. Storing the
labels there would be a leak, and an earlier version did store them (dead code, removed). Any
fix must keep that property.
