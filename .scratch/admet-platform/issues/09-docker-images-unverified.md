# The Docker images have never been built

Status: ready-for-human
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
