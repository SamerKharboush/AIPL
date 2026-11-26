# DVC is not in the lockfile and has no CI step

Status: ready-for-agent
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
