"""The serving path refuses to start without MLflow, rather than failing every job.

``mlflow`` sits in the ``tracking`` dependency group, not in ``[project] dependencies``,
so the four library packages stay importable without a tracking stack (SPEC.md §3).  The
serving path is the opposite case: docs/SPEC.md non-negotiable 5 requires every run to be
MLflow-tracked, and ``Dockerfile.api`` installs the group for that reason.

Without the guard these tests cover, a plain ``uv sync`` plus ``uvicorn`` starts cleanly
and then fails each submitted job with a ``ModuleNotFoundError`` surfaced as
``internal_error`` - the wrong vocabulary, per job, after the library was standardized.
"""

from __future__ import annotations

import builtins
from collections.abc import Sequence
from typing import Any

import pytest

from admet_api.app import create_app
from admet_api.tracking import TrackingUnavailableError, require_tracking


@pytest.fixture
def mlflow_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `import mlflow` fail the way an uninstalled package does."""
    real_import = builtins.__import__

    def fake_import(
        name: str,
        globals_: dict[str, Any] | None = None,
        locals_: dict[str, Any] | None = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> Any:
        if name == "mlflow" or name.startswith("mlflow."):
            raise ImportError("No module named 'mlflow'")
        return real_import(name, globals_, locals_, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)


class TestTrackingIsRequiredOnTheServingPath:
    def test_the_guard_passes_when_mlflow_is_installed(self) -> None:
        require_tracking()

    def test_the_guard_refuses_when_mlflow_is_missing(self, mlflow_missing: None) -> None:
        with pytest.raises(TrackingUnavailableError) as caught:
            require_tracking()
        message = str(caught.value)
        assert "non-negotiable 5" in message
        assert "uv sync --group tracking" in message, "the fix is not named"

    def test_the_app_refuses_to_start_rather_than_failing_jobs_later(
        self, mlflow_missing: None
    ) -> None:
        with pytest.raises(TrackingUnavailableError):
            create_app()

    def test_the_app_starts_normally_when_tracking_is_available(self) -> None:
        assert create_app() is not None

    def test_the_refusal_is_not_a_generic_runtime_error_callers_cannot_distinguish(
        self,
    ) -> None:
        """A caller must be able to catch this specific cause, not guess from a string."""
        assert issubclass(TrackingUnavailableError, RuntimeError)
        assert TrackingUnavailableError is not RuntimeError
