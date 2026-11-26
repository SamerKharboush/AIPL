"""Model Card: names the actual uncertainty method, states unavailable branches."""

from __future__ import annotations

import numpy as np

from admet_models.model_card import generate_model_card
from tests.fixtures.lgbm_params import TEST_SCALE_LGBM_PARAMS
from trustbioeval.gate import evaluate
from trustbioeval.types import DatasetDigest, LeakageReport, MetricValue


def _result() -> object:
    return evaluate(
        predictions=np.array([0.1, 0.4, 0.35, 0.8, 0.6, 0.9]),
        labels=np.array([0, 0, 1, 0, 1, 1]),
        split=object(),
        leakage_report=LeakageReport(findings=[]),
        digest=DatasetDigest(algorithm="sha256", hexdigest="abc123", n_rows=6),
        split_kind="scaffold",
        seed=7,
        model_version="branchB-lightgbm-deadbeef",
        task="binary",
        n_bootstrap=100,
    )


def _card(**overrides: object) -> str:
    kwargs: dict[str, object] = {
        "result": _result(),
        "endpoint_name": "herg",
        "task": "binary",
        "model_version": "branchB-lightgbm-deadbeef",
        "lgbm_params": TEST_SCALE_LGBM_PARAMS,
        "training_data": "1000 standardised structures, scaffold split.",
        "split_kind": "scaffold",
        "uncertainty_method": (
            "Ensemble of 5 LightGBM members on bootstrap resamples; spread of member "
            "predictions. This is the tree analogue of ADR-0003's ensemble, not MC dropout."
        ),
        "calibration": "Mondrian split conformal at 90% on a dedicated calibration split.",
        "applicability_domain": "kNN AD in feature space, 95th-percentile threshold.",
        "limitations": ["Research screening only; not clinical assessment."],
        "unavailable_branches": [
            ("BranchAPredictor", "Phase 3b: requires chemprop>=2 and torch, plus CheMeleon weights")
        ],
    }
    kwargs.update(overrides)
    return generate_model_card(**kwargs)  # type: ignore[arg-type]


class TestModelCard:
    def test_names_the_tree_ensemble_not_mc_dropout(self) -> None:
        card = _card()
        assert "tree analogue" in card
        assert "MC dropout" in card  # it is named precisely to disclaim it
        assert "not MC dropout" in card

    def test_states_unavailable_branches(self) -> None:
        card = _card()
        assert "BranchAPredictor" in card
        assert "unavailable" in card.lower()

    def test_states_no_unavailable_when_none(self) -> None:
        card = _card(unavailable_branches=[])
        assert "None; every registered branch was available." in card

    def test_includes_digest_and_metrics_with_cis(self) -> None:
        card = _card()
        assert "abc123" in card
        assert "auroc" in card
        assert "95% CI" in card

    def test_records_the_callers_lightgbm_parameters(self) -> None:
        card = _card()
        assert "Model parameters (caller-supplied)" in card
        for name, value in TEST_SCALE_LGBM_PARAMS.items():
            assert f"`{name}={value}`" in card

    def test_includes_research_statement(self) -> None:
        card = _card()
        assert "not a replacement for experimental validation" in card

    def test_metric_rows_carry_n_bootstrap(self) -> None:
        card = _card()
        # every metric row ends with the n_bootstrap column
        assert "100 |" in card or "100|" in card.replace(" ", "")


def test_metric_value_with_degenerate_count_formats() -> None:
    mv = MetricValue(
        name="auroc", value=0.7, ci_low=0.6, ci_high=0.8, n_bootstrap=400, n_degenerate=45
    )
    assert mv.n_degenerate == 45
    # default keeps existing construction working
    mv2 = MetricValue(name="brier", value=0.1, ci_low=0.0, ci_high=0.2, n_bootstrap=100)
    assert mv2.n_degenerate == 0
