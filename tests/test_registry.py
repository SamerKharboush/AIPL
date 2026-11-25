"""Test registry: register, get, available."""

import pytest

from admet_models.registry import available, get, register


class _FakePredictor:
    """Minimal stand-in for a Predictor."""

    pass


class TestRegistry:
    def test_register_and_get(self) -> None:
        register("fake", lambda: _FakePredictor())
        factory = get("fake")
        instance = factory()
        assert isinstance(instance, _FakePredictor)

    def test_get_unregistered_raises(self) -> None:
        with pytest.raises(KeyError):
            get("nonexistent_model_xyz")

    def test_available_lists_registered(self) -> None:
        register("another_fake", lambda: _FakePredictor())
        names = available()
        assert "fake" in names
        assert "another_fake" in names

    def test_available_is_sorted(self) -> None:
        names = available()
        assert names == sorted(names)
