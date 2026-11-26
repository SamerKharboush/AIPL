"""Report tests: status banner is structural, not a caller option."""

from __future__ import annotations

import inspect
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import pytest

from admet_campaign.report import render_campaign
from admet_campaign.runner import CampaignConfig, RefusalRecord, run_campaign
from admet_campaign.sources import LocalCsvSource
from admet_models.types import TaskType
from chemops.features import ecfp_counts
from chemops.types import SplitKind
from tests.fixtures.lgbm_params import TEST_SCALE_LGBM_PARAMS
from tests.fixtures.synthetic_campaign import synthetic_corpus, write_corpus_csv

if TYPE_CHECKING:
    from admet_campaign.runner import CampaignResult


@pytest.fixture(scope="module")
def synthetic_campaign(tmp_path_factory: pytest.TempPathFactory) -> CampaignResult:
    path = tmp_path_factory.mktemp("report") / "corpus.csv"
    corpus = synthetic_corpus(seed=12, n_rows=160, task_type=TaskType.BINARY)
    write_corpus_csv(path, corpus)
    config = CampaignConfig(
        split_kind=SplitKind.SCAFFOLD,
        seeds=(51, 52, 53),
        model_version="synthetic-harness-v0",
        lgbm_params=TEST_SCALE_LGBM_PARAMS,
        feature_builder=partial(ecfp_counts, n_bits=64),
        n_bootstrap=40,
        n_members=3,
        calibration_fraction=0.35,
        fingerprint_bits=512,
    )
    source = LocalCsvSource(
        path,
        endpoint_name=corpus.endpoint_name,
        task_type=corpus.task_type,
        date_column="date",
    )
    return run_campaign([source], config=config)


class TestBanner:
    def test_banner_cannot_be_suppressed(self, synthetic_campaign: CampaignResult) -> None:
        parameters = inspect.signature(render_campaign).parameters
        assert not any(
            any(token in name for token in ("banner", "disclaimer", "status", "include", "show"))
            or parameter.kind is inspect.Parameter.VAR_KEYWORD
            for name, parameter in parameters.items()
        ), f"render_campaign exposes a suppression knob: {sorted(parameters)}"

        markdown = render_campaign(synthetic_campaign)
        for fragment in (
            "benchmark campaign has not been run",
            "synthetic data",
            "NOT YET MEASURED BY US",
            "NOT YET CITED FROM A SOURCE",
            "capability comparison, not an accuracy result",
            "research-screening tool",
        ):
            assert fragment in markdown, f"missing non-removable statement: {fragment}"


class TestTable:
    def test_every_row_shows_ci_digest_calibration_and_markers(
        self, synthetic_campaign: CampaignResult
    ) -> None:
        markdown = render_campaign(synthetic_campaign)
        assert "| Endpoint | Split | Seed | Metric |" in markdown
        assert "NOT COMPUTABLE: no cited published number" in markdown
        assert "Mean and spread only; no best seed is selected." in markdown

        first = synthetic_campaign.records[0]
        first_metric = first.result.metrics[0]
        assert first.digest.hexdigest in markdown
        assert f"[{first_metric.ci_low:.6f}, {first_metric.ci_high:.6f}]" in markdown
        assert "expected_calibration_error=" in markdown
        assert "conformal_coverage=" in markdown

    def test_refusals_are_rendered_not_dropped(self, synthetic_campaign: CampaignResult) -> None:
        first = synthetic_campaign.records[0]
        campaign = replace(
            synthetic_campaign,
            refusals=(
                RefusalRecord(
                    endpoint_name="synthetic_leaky",
                    task="binary",
                    split_kind=first.split_kind,
                    seed=first.seed,
                    model_version=first.model_version,
                    digest=first.digest,
                    reason="Split has leakage findings at or above warning: planted crossing",
                ),
            ),
        )
        markdown = render_campaign(campaign)
        assert "synthetic_leaky" in markdown
        assert "REFUSED: Split has leakage findings" in markdown


class TestModelCard:
    def test_card_emitted_from_existing_generator(self, synthetic_campaign: CampaignResult) -> None:
        markdown = render_campaign(synthetic_campaign)
        assert "# Model Card — synthetic_binary" in markdown
        assert "not MC dropout" in markdown
        assert "synthetic-harness-v0" in markdown
        assert "Campaign not run" in markdown
