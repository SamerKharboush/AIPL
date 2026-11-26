# The Docker images have never been built

Status: done
Type: task

`Dockerfile.api`, `Dockerfile.web`, `docker/nginx.conf` and `docker-compose.yml` were
written in Phase 5c and are **unverified**: `docker` is not installed on the development
machine, so no image has ever been built and `make up` has never run. `Dockerfile.api`
carries a comment saying so, and the Phase 5c commit message repeats it.

What is unverified, specifically:

- Whether the RDKit and LightGBM manylinux wheels pinned in `uv.lock` install cleanly in
  `ghcr.io/astral-sh/uv:python3.12-bookworm-slim` with no extra system package. The
  Dockerfile asserts they do; that assertion is untested.
- Whether `uv sync --frozen --no-dev --group tracking` resolves in the image.
- Whether the non-root `appuser` can write `/app/mlruns` and `/app/data` through the
  bind mounts.
- Whether the web image's nginx config proxies `/api` to the `api` service correctly.
- Whether `make exit-test` works against the containerized API rather than the local one.

Note that the compose file deliberately binds all three published ports to `127.0.0.1`.
The API's auth is an explicit stub, and a compound library is the user's own proprietary
chemistry, so network exposure must be an explicit, authenticated decision rather than a
default. Anyone changing those bindings should add real authentication first.

Exit condition: `make up` brings all three services up on a machine with Docker, `make
exit-test` passes against the containerized API, and the real build output replaces the
UNVERIFIED comment.

## Resolution

Both images are now built and run-verified. The container runtime is **Kiri** (a WSL2
container manager): it ships its own Docker CLI at
`%LOCALAPPDATA%/Kiri/bin/docker.exe` with `buildx` and `compose` plugins, and is not on
the Windows PATH, which is why earlier checks for `docker` kept failing. CLI 29.9.2,
server 27.5.1, context `kiri` over `npipe:////./pipe/kiri`, overlayfs. The `kiri` WSL
distro itself is a bare Alpine 3.24.3 with no container binaries inside it.

Being unverified was hiding two real defects, both of which built cleanly and failed only
at run time.

**1. `Dockerfile.api` produced an image that could not import its own package.** In the
runtime stage `WORKDIR /app` came *after* the two relative `COPY ... ./` lines, so `./`
resolved to `/`: the source tree landed in `/src` and `pyproject.toml`/`uv.lock` in `/`,
while `PYTHONPATH` and the editable install's `.pth` both pointed at `/app/src`. Result:
`ModuleNotFoundError: No module named 'admet_api'` on every start. Fixed by moving
`WORKDIR` above the copies.

**2. The runtime stage was missing the OpenMP runtime.** The header claimed "no compile
step or extra system package is needed"; that is true of compilation but not of linking.
LightGBM's manylinux wheel needs `libgomp.so.1`, which `bookworm-slim` does not ship, so
the fixed image then failed with `OSError: libgomp.so.1: cannot open shared object file`.
Fixed by installing `libgomp1` in the runtime stage, and the misleading comment corrected.

A `.dockerignore` was also added, and it is a correctness fix rather than a speed one:
without it the context was the whole repo (`.venv` alone is 911 MB) and `COPY src ./src`
would have baked the host's `src/admet_web/node_modules` into the API image, so the image
would depend on what the host happened to have installed.

### What was verified, not assumed

- `docker compose up -d` brings all three services up with every port bound to `127.0.0.1`.
- `/health` and `/version` answer 200 directly on 8000, and `/health` answers 200 through
  nginx on 8080, so the proxy regex in `docker/nginx.conf` is right.
- The web container serves the dashboard; the MLflow UI serves on 5001.
- A full screening job over HTTP: `/libraries` -> `/jobs` -> poll -> `report.json` +
  `report.html`. 12 compounds, shortlist 3, conformal set present at target coverage 0.9
  (non-negotiable 2), 26,577-byte HTML carrying the research banner.
- The leakage gate fires inside the container: the same job submitted with
  `split_kind: random` on this scaffold-rich pool was **refused** with
  `ScreeningLeakageRefusalError` (near-duplicate at Tanimoto 0.8696, 32/32 test molecules
  on a shared scaffold) rather than reporting metrics. Non-negotiable 1 holds in the image.
- The job id was byte-identical across two separate submissions of the same payload, so
  content-derived ids survive containerisation.
- MLflow wrote runs through the `./mlruns` mount.
- Image sizes: api 411 MB, web 21 MB.

### Follow-up finding, not fixed here

MLflow logs `Failed to import Git ... so Git SHA is not available` inside the API
container, because git is not installed in the image. Tracked runs therefore record no
source commit. It is a real gap against non-negotiable 5, though partly covered already:
`/version` reports `uv_lock_sha256`, and every result carries a dataset digest and model
version. Fixing it properly means threading the commit in as a build arg and logging it as
a param from `admet_campaign.tracking`, which is a change to the tracking module rather
than to these Dockerfiles, so it is left for a decision instead of absorbed here.
