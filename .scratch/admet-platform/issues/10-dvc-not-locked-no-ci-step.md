# DVC is not in the lockfile and has no CI step

Status: done
Type: task

Phase 5c initialized DVC for real — `.dvc/config` with a local directory remote, a tracked
`data/raw`, a synthetic tracked file, and `dvc push`/`dvc status` both verified — but DVC
itself is an **external CLI that is not pinned in `uv.lock`**. Offline resolution failed on
`dulwich` metadata during that phase, so it was left out rather than half-added.

Two consequences:

1. **No CI job touches DVC.** `.github/workflows/ci.yml` has six jobs and none of them runs
   `dvc status` or `dvc pull`. So a tracked dataset could drift out of sync with its `.dvc`
   pointer and the build would stay green. That is a weaker guarantee than non-negotiable 4
   deserves, though `dataset_digest` still independently pins content inside every result.
2. **`dvc` is not reproducible from the lockfile**, which sits awkwardly with non-negotiable
   5. A contributor has to install it separately, at whatever version they happen to get.

The fix needs a human decision on how DVC enters the environment: a `dvc` dependency group
in `pyproject.toml` (resolvable online, so the `dulwich` failure may have been purely an
offline artifact and worth retrying), a pinned standalone install in CI, or leaving it
external and documenting it.

Worth recording while fixing this: DVC's hash and `trustbioeval.dataset_digest` are
complementary, not redundant, and this was measured rather than assumed. Permuting the rows
of the tracked CSV changes its file MD5 (`ecc76b05...` to `847b890e...`) while the dataset
digest is unchanged (`7278cd05...`). DVC pins the file; our digest pins the content,
order-independently. Any CI step added here should check both, because neither subsumes the
other.

## Resolution

Both halves are closed.

1. **`dvc==3.67.1` is pinned in a `data` dependency group and is in `uv.lock`.** The
   `dulwich` failure was purely an offline artifact, exactly as this ticket guessed: with
   network available `uv lock` resolved it without complaint.
2. **CI job `data-versioning` runs it**, as `uv sync --group data` then two `dvc status`
   steps.

The two steps are not redundant and the reason is a trap worth recording: **`dvc status`
exits 0 even when it has found drift.** A job that ran only `dvc status` would print the
drift into the log and still pass, which is the same failure mode as a leakage check that
cannot trip. `dvc status --quiet` prints nothing and exits 1 when there are changes, so the
job runs the loud one for the log line and the quiet one for the exit code.

Measured, not assumed, against the pinned 3.67.1: appending one row to the tracked CSV
gives `dvc status` exit 0 and `dvc status --quiet` exit 1; after `dvc checkout --force`
both return 0 and the file MD5 is back to `ecc76b05...`.

The companion content-level property is pinned by `tests/test_dvc_hash_complementarity.py`,
so the complementarity claim in this ticket is now a test rather than a note.
