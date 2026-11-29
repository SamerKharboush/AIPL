"""Leakage audit: checks for structural, near-duplicate, scaffold, and temporal leakage.

Per ADR-0001.  No chemistry happens here: this module receives key
objects satisfying :class:`_HasStructureKey`, count-fingerprint arrays, scaffold strings
and dates, and never parses a molecule (SPEC.md §3 boundary rule).

Every check whose inputs were not supplied emits an ``INFO`` finding of kind
``"<check>_not_run"``, so a report can always distinguish "checked and clean" from
"never checked".
"""

from __future__ import annotations

import datetime as _dt
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from trustbioeval.types import LeakageFinding, LeakageReport, Severity

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

_STRUCTURE_KEY = "structure_key"
_NEAR_DUPLICATE = "near_duplicate"
_SCAFFOLD = "scaffold"
_TEMPORAL = "temporal"

_MAX_EXAMPLES = 5
_MAX_PAIRS_CELLS = 2_000_000
"""Cells per matmul chunk; keeps the temporary a few MB.

For a 10k x 10k boundary with 2048-bit fingerprints the chunk is 200 rows, so the
shared-bit matrix is 200 x 10,000 float32 = 8 MB.  The exact-scoring batch is capped
at 2,000 pairs (2,000 x 2048 float64 = 33 MB per array).  Peak memory per chunk is
~50 MB, independent of the total boundary size.
"""

_EXACT_BATCH = 2_000
"""Pairs per exact-scoring batch; bounds the fancy-indexed temporary."""


class _HasStructureKey(Protocol):
    """Structural type for objects with a Structure Key.

    trustbioeval must not import chemops (SPEC.md §3 boundary rule).
    It receives key objects that satisfy this protocol.
    """

    full: str
    skeleton: str


def audit_split(
    train_keys: Sequence[_HasStructureKey],
    test_keys: Sequence[_HasStructureKey],
    *,
    train_fingerprints: NDArray[Any] | None = None,
    test_fingerprints: NDArray[Any] | None = None,
    near_duplicate_threshold: float = 0.85,
    scaffold_smiles_train: Sequence[str] | None = None,
    scaffold_smiles_test: Sequence[str] | None = None,
    train_dates: Sequence[str | _dt.date | _dt.datetime] | None = None,
    test_dates: Sequence[str | _dt.date | _dt.datetime] | None = None,
) -> LeakageReport:
    """Run the full leakage audit on a Split.

    Checks: structure key crossing, near-duplicates (count Tanimoto), scaffold overlap,
    and temporal violations.  A check whose inputs are absent is not silently skipped: an
    ``INFO`` finding ``"<check>_not_run"`` is emitted and the check is left out of
    :attr:`LeakageReport.checks_run`.

    Parameters
    ----------
    train_keys, test_keys
        Structure Keys on each side of the boundary.  Always required.
    train_fingerprints, test_fingerprints
        ECFP **count** fingerprints (``chemops.ecfp_counts`` output), shape ``(n, n_bits)``.
        Both or neither; one without the other is a ``ValueError``.
    near_duplicate_threshold
        Count-form Tanimoto above which a cross-boundary pair is a near-duplicate.
    scaffold_smiles_train, scaffold_smiles_test
        Bemis-Murcko scaffold SMILES per row; ``""`` is the acyclic scaffold.
    train_dates, test_dates
        ISO-8601 strings, ``datetime.date`` or ``datetime.datetime`` per row.

    Returns
    -------
    LeakageReport
        All findings plus ``checks_run``, the checks that actually executed.
    """
    findings: list[LeakageFinding] = []
    checks_run: list[str] = []

    if (train_fingerprints is None) != (test_fingerprints is None):
        raise ValueError(
            "train_fingerprints and test_fingerprints must be supplied together "
            "(got exactly one of them)"
        )

    findings.extend(check_structure_key_crossing(train_keys, test_keys))
    checks_run.append(_STRUCTURE_KEY)

    if train_fingerprints is None or test_fingerprints is None:
        findings.append(_not_run(_NEAR_DUPLICATE, "fingerprints were not supplied"))
    else:
        findings.extend(
            check_near_duplicates(
                train_fingerprints, test_fingerprints, threshold=near_duplicate_threshold
            )
        )
        checks_run.append(_NEAR_DUPLICATE)

    if scaffold_smiles_train is None or scaffold_smiles_test is None:
        findings.append(_not_run(_SCAFFOLD, "scaffold SMILES were not supplied"))
    else:
        findings.extend(check_scaffold_overlap(scaffold_smiles_train, scaffold_smiles_test))
        checks_run.append(_SCAFFOLD)

    if train_dates is None or test_dates is None:
        findings.append(_not_run(_TEMPORAL, "dates were not supplied"))
    else:
        findings.extend(check_temporal_violations(train_dates, test_dates))
        checks_run.append(_TEMPORAL)

    return LeakageReport(findings=findings, checks_run=tuple(checks_run))


def _not_run(check: str, why: str) -> LeakageFinding:
    return LeakageFinding(
        kind=f"{check}_not_run",
        severity=Severity.INFO,
        message=f"{check} check did not run: {why}",
        count=0,
    )


def check_structure_key_crossing(
    train_keys: Sequence[_HasStructureKey],
    test_keys: Sequence[_HasStructureKey],
) -> list[LeakageFinding]:
    """Check for Structure Key crossings between train and test.

    Two keys are leakage-equal if EITHER full or skeleton matches (ADR-0001 §Decision 1).
    Both levels are ``CRITICAL``: a stereoisomer or tautomer crossing the boundary is the
    danazol failure, not a warning.  The level that fired is recorded in ``kind``
    (``structure_key_crossing_full`` vs ``structure_key_crossing_skeleton``) and in the
    message.

    Implemented with hash maps on ``full`` and on ``skeleton``, so a 10,000 x 10,000
    library costs O(n + m) rather than O(n*m).
    """
    train_full = {k.full for k in train_keys}
    train_skel = {k.skeleton for k in train_keys}

    full_hits: list[str] = []
    skel_only_hits: list[str] = []
    seen_full: set[str] = set()
    seen_skel: set[str] = set()

    for k in test_keys:
        if k.full in train_full and k.full not in seen_full:
            seen_full.add(k.full)
            full_hits.append(k.full)
        elif k.skeleton in train_skel and k.skeleton not in seen_skel:
            seen_skel.add(k.skeleton)
            skel_only_hits.append(k.skeleton)

    findings: list[LeakageFinding] = []
    if full_hits:
        findings.append(
            LeakageFinding(
                kind="structure_key_crossing_full",
                severity=Severity.CRITICAL,
                message=(
                    f"{len(full_hits)} full Structure Key(s) appear on both sides of the split "
                    "(identical molecule in train and test)"
                ),
                count=len(full_hits),
                examples=full_hits[:_MAX_EXAMPLES],
            )
        )
    if skel_only_hits:
        findings.append(
            LeakageFinding(
                kind="structure_key_crossing_skeleton",
                severity=Severity.CRITICAL,
                message=(
                    f"{len(skel_only_hits)} skeleton Structure Key(s) cross the split with "
                    "different full keys (stereoisomer or tautomer of a train molecule; the "
                    "ADR-0001 danazol case)"
                ),
                count=len(skel_only_hits),
                examples=skel_only_hits[:_MAX_EXAMPLES],
            )
        )
    return findings


def check_near_duplicates(
    train_fingerprints: NDArray[Any],
    test_fingerprints: NDArray[Any],
    *,
    threshold: float = 0.85,
) -> list[LeakageFinding]:
    """Check for near-duplicates across the split boundary using Tanimoto similarity.

    ECFP4 Tanimoto **strictly above** the threshold is reported (ADR-0001 §3).  A pair
    whose similarity equals the threshold exactly is *not* reported; the contract is
    ``sim > threshold``, not ``sim >= threshold``.

    These are **count** fingerprints (``chemops.ecfp_counts``), so the **count form** of
    Tanimoto is used, not the binary form::

        T(a, b) = sum_i min(a_i, b_i) / sum_i max(a_i, b_i)

    The binary form would discard the multiplicity information the count fingerprint
    carries and overstate similarity between molecules that share substructures at
    different frequencies.

    The scoring itself lives in :func:`near_duplicate_pairs`, shared with the opt-in
    repair pass so the repair can never use a different metric or comparison operator.
    This function only turns the pairs into the audit finding.
    """
    pairs = near_duplicate_pairs(train_fingerprints, test_fingerprints, threshold=threshold)
    if not pairs:
        return []

    hits_i = [i for i, _, _ in pairs]
    hits_j = [j for _, j, _ in pairs]
    hits_s = [s for _, _, s in pairs]
    ranked = sorted(range(len(hits_s)), key=lambda k: -hits_s[k])
    examples = [
        f"train[{hits_i[k]}] vs test[{hits_j[k]}]: {hits_s[k]:.4f}" for k in ranked[:_MAX_EXAMPLES]
    ]
    return [
        LeakageFinding(
            kind="near_duplicate",
            severity=Severity.WARNING,
            message=(
                f"{len(ranked)} cross-boundary pair(s) exceed count-Tanimoto {threshold} "
                f"(max {hits_s[ranked[0]]:.4f})"
            ),
            count=len(ranked),
            examples=examples,
        )
    ]


def near_duplicate_pairs(
    train_fingerprints: NDArray[Any],
    test_fingerprints: NDArray[Any],
    *,
    threshold: float = 0.85,
) -> list[tuple[int, int, float]]:
    """Return ``(train_index, test_index, count_tanimoto)`` pairs above `threshold`.

    This is the single count-Tanimoto implementation behind both
    :func:`check_near_duplicates` and the repair pass in ``trustbioeval.repair``.  Pair
    order is the original encounter order (chunked training rows, then ``np.nonzero``
    row-major order), so the audit's top-5 examples and message stay byte-identical.

    **Algorithm.**  A single chunked boolean matmul computes the shared-bit count for
    every pair.  The chunk size is ``_MAX_PAIRS_CELLS // n_test`` rows, so the temporary
    is a few MB regardless of boundary size.  No Python-level pair loop runs.

    *Binary fast path.*  When every count is 0 or 1 the count Tanimoto equals the binary
    Tanimoto, which the matmul gives exactly: ``shared / (nnz_a + nnz_b - shared)``.
    No rescoring is needed.

    *Count path.*  When any count exceeds 1 the binary Tanimoto is only an upper bound
    on the count Tanimoto (a shared bit with ``min=2, max=3`` contributes 2/3 to the
    count form but 1/1 to the binary form).  No bit-count prefilter is admissible for
    the count form, so every pair with at least one shared bit is exact-scored in
    vectorised batches of ``_EXACT_BATCH`` pairs.

    **Memory ceiling.**  Per chunk: ``chunk * n_test * 4`` bytes for the shared-bit
    matrix (8 MB for 10k x 10k x 2048) plus ``_EXACT_BATCH * n_bits * 8`` bytes per
    exact-scoring array (33 MB).  Peak ~50 MB, independent of ``n_train * n_test``.
    """
    train = np.asarray(train_fingerprints, dtype=np.float64)
    test = np.asarray(test_fingerprints, dtype=np.float64)
    if train.ndim != 2 or test.ndim != 2:
        raise ValueError("fingerprints must be 2-D (n_rows, n_bits)")
    if train.shape[1] != test.shape[1]:
        raise ValueError(
            f"fingerprint width mismatch: train has {train.shape[1]} bits, test has {test.shape[1]}"
        )
    if not 0.0 <= threshold < 1.0:
        raise ValueError(f"threshold must be in [0, 1), got {threshold}")

    train_bits = train > 0
    test_bits = test > 0
    row_nnz = train_bits.sum(axis=1)
    test_nnz = test_bits.sum(axis=1)
    active = np.flatnonzero(row_nnz > 0)
    if active.size == 0 or test.shape[0] == 0:
        return []

    n_train = train.shape[0]
    n_test = test.shape[0]
    is_binary = bool(np.all(train <= 1) and np.all(test <= 1))

    test_bits_f = test_bits.astype(np.float32)
    chunk = max(1, _MAX_PAIRS_CELLS // max(1, n_test))

    pairs: list[tuple[int, int, float]] = []

    for start_row in range(0, n_train, chunk):
        end_row = min(start_row + chunk, n_train)
        block = train_bits[start_row:end_row].astype(np.float32)
        shared = block @ test_bits_f.T

        if is_binary:
            # Binary Tanimoto is exact from the matmul: shared / (nnz_a + nnz_b - shared).
            nnz_a = row_nnz[start_row:end_row, None]
            nnz_b = test_nnz[None, :]
            denom = nnz_a + nnz_b - shared
            sims = np.where(denom > 0, shared / denom, 0.0)
            bi, bj = np.nonzero(sims > threshold)
            for i_local, j in zip(bi, bj, strict=True):
                pairs.append((int(i_local) + start_row, int(j), float(sims[i_local, j])))
        else:
            # Count fingerprints: exact-score every pair with at least one shared bit.
            bi, bj = np.nonzero(shared > 0)
            for batch_start in range(0, len(bi), _EXACT_BATCH):
                batch_end = min(batch_start + _EXACT_BATCH, len(bi))
                i_idx = bi[batch_start:batch_end] + start_row
                j_idx = bj[batch_start:batch_end]
                a = train[i_idx]
                b = test[j_idx]
                inter = np.minimum(a, b).sum(axis=1)
                union = np.maximum(a, b).sum(axis=1)
                sims = np.where(union > 0, inter / union, 0.0)
                for idx in np.flatnonzero(sims > threshold):
                    pairs.append((int(i_idx[idx]), int(j_idx[idx]), float(sims[idx])))

    return pairs


def check_scaffold_overlap(
    scaffold_smiles_train: Sequence[str],
    scaffold_smiles_test: Sequence[str],
) -> list[LeakageFinding]:
    """Check for scaffold overlap between train and test.

    ``WARNING``, not ``CRITICAL``: some scaffold overlap is expected in a random split and
    only becomes a problem against the declared split kind, which this function cannot see.

    The empty string ``""`` is the **acyclic scaffold** (RDKit's Bemis-Murcko result for a
    molecule with no ring system) and is shared by every acyclic molecule.  It is reported
    as its own finding, ``scaffold_overlap_acyclic``, so it cannot dominate the ring-scaffold
    count.  The report states how many test rows sit on a shared scaffold and what fraction
    of the test set that is.
    """
    train_set = set(scaffold_smiles_train)
    shared = sorted(train_set & set(scaffold_smiles_test))
    n_test = len(scaffold_smiles_test)
    if not shared:
        return []

    acyclic_shared = "" in shared
    ring_shared = [s for s in shared if s != ""]
    findings: list[LeakageFinding] = []

    if ring_shared:
        ring_set = set(ring_shared)
        n_rows = sum(1 for s in scaffold_smiles_test if s in ring_set)
        frac = n_rows / n_test if n_test else 0.0
        findings.append(
            LeakageFinding(
                kind="scaffold_overlap",
                severity=Severity.WARNING,
                message=(
                    f"{len(ring_shared)} ring scaffold(s) shared across the split; "
                    f"{n_rows}/{n_test} test molecule(s) ({frac:.1%}) sit on a shared scaffold"
                ),
                count=n_rows,
                examples=[f"scaffold {s!r}" for s in ring_shared[:_MAX_EXAMPLES]],
            )
        )

    if acyclic_shared:
        n_rows = sum(1 for s in scaffold_smiles_test if s == "")
        frac = n_rows / n_test if n_test else 0.0
        findings.append(
            LeakageFinding(
                kind="scaffold_overlap_acyclic",
                severity=Severity.WARNING,
                message=(
                    'the acyclic scaffold ("") is shared across the split: '
                    f"{n_rows}/{n_test} test molecule(s) ({frac:.1%}) are acyclic"
                ),
                count=n_rows,
            )
        )
    return findings


def check_temporal_violations(
    train_dates: Sequence[str | _dt.date | _dt.datetime],
    test_dates: Sequence[str | _dt.date | _dt.datetime],
) -> list[LeakageFinding]:
    """Check for temporal leakage: test measurements that predate training measurements.

    A ``CRITICAL`` finding is raised when any test date precedes any train date, i.e. the
    earliest train date is later than the earliest test date.  The worst violation (the
    largest overlap, measured in days) and the number of affected test rows are reported.

    Accepts ISO-8601 ``str``, ``datetime.date`` or ``datetime.datetime`` and normalises
    internally; an unparseable value raises ``ValueError`` naming the offending value
    rather than being skipped.
    """
    train = [_to_date(d) for d in train_dates]
    test = [_to_date(d) for d in test_dates]
    if not train or not test:
        return []

    latest_train = max(train)
    affected = [d for d in test if d < latest_train]
    if not affected:
        return []

    # Largest overlap = how far the earliest offending test date sits before the latest
    # train date; that is the widest window in which test information precedes training.
    worst = (latest_train - min(affected)).days
    return [
        LeakageFinding(
            kind="temporal_violation",
            severity=Severity.CRITICAL,
            message=(
                f"{len(affected)}/{len(test)} test measurement(s) predate the latest train "
                f"measurement ({latest_train.isoformat()}); worst overlap {worst} day(s)"
            ),
            count=len(affected),
            examples=[d.isoformat() for d in sorted(affected)[:_MAX_EXAMPLES]],
        )
    ]


def _to_date(value: str | _dt.date | _dt.datetime) -> _dt.date:
    """Normalise a date-ish value to ``datetime.date``.

    Raises ``ValueError`` naming the value when it cannot be parsed — never silently skips.
    """
    if isinstance(value, _dt.datetime):
        return value.date()
    if isinstance(value, _dt.date):
        return value
    if isinstance(value, str):
        try:
            return _dt.date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"unparseable date {value!r}: expected ISO-8601 YYYY-MM-DD") from exc
    raise ValueError(
        f"unparseable date {value!r}: expected ISO-8601 str, datetime.date or datetime.datetime"
    )
