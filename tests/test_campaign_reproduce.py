"""Reproducibility exit test: run it twice, then try to fool it with changed data."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import pytest

from admet_campaign.reproduce import verify_reproducible
from admet_campaign.runner import CampaignConfig, run_campaign, run_endpoint
from admet_campaign.sources import CorpusRow, LocalCsvSource
from admet_models.types import TaskType
from chemops.features import ecfp_counts
from chemops.types import SplitKind
from tests.fixtures.lgbm_params import TEST_SCALE_LGBM_PARAMS
from tests.fixtures.synthetic_campaign import synthetic_corpus, write_corpus_csv
from trustbioeval.digest import dataset_digest

if TYPE_CHECKING:
    from pathlib import Path

    from admet_campaign.runner import CampaignResult


def _config() -> CampaignConfig:
    return CampaignConfig(
        split_kind=SplitKind.TEMPORAL,
        seeds=(61, 62, 63),
        model_version="synthetic-harness-v0",
        lgbm_params=TEST_SCALE_LGBM_PARAMS,
        feature_builder=partial(ecfp_counts, n_bits=64),
        n_bootstrap=40,
        n_members=3,
        calibration_fraction=0.35,
        fingerprint_bits=512,
    )


@pytest.fixture(scope="module")
def rerunnable(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[CampaignResult, LocalCsvSource, CampaignConfig]:
    path: Path = tmp_path_factory.mktemp("reproduce") / "corpus.csv"
    corpus = synthetic_corpus(seed=14, n_rows=160, task_type=TaskType.BINARY)
    write_corpus_csv(path, corpus)
    source = LocalCsvSource(
        path,
        endpoint_name=corpus.endpoint_name,
        task_type=corpus.task_type,
        date_column="date",
    )
    config = _config()
    return run_campaign([source], config=config), source, config


class TestVerifyReproducible:
    def test_exact_reproduction_of_synthetic_campaign(
        self, rerunnable: tuple[CampaignResult, LocalCsvSource, CampaignConfig]
    ) -> None:
        first, source, config = rerunnable
        second = run_campaign([source], config=config)
        assert len(first.records) == len(second.records) == len(config.seeds)
        for record_a, record_b in zip(first.records, second.records, strict=True):
            diff = verify_reproducible(record_a, record_b, 0.0)
            assert diff.digest_match and diff.seed_match, diff.hard_failures
            assert not diff.hard_failures, diff.hard_failures
            assert not diff.missing_metrics
            assert not diff.disagreements, [
                (d.name, d.max_abs_difference) for d in diff.disagreements
            ]
            assert len(diff.agreements) == len(record_a.result.metrics)
            assert diff.reproduced

    def test_perturbed_corpus_fails_on_digest_not_tolerance(self) -> None:
        corpus = synthetic_corpus(seed=15, n_rows=160, task_type=TaskType.BINARY)
        config = _config()
        seed = config.seeds[0]
        original = run_endpoint(corpus, config=config, seed=seed)

        rows = list(corpus.rows)
        rows[0] = CorpusRow(
            smiles=rows[0].smiles,
            label=1.0 - rows[0].label,
            date=rows[0].date,
        )
        perturbed = replace(corpus, rows=tuple(rows), digest=dataset_digest(rows))
        changed = run_endpoint(perturbed, config=config, seed=seed)
        assert changed.digest != original.digest

        diff = verify_reproducible(original, changed, 1.0)
        assert diff.digest_match is False
        assert any("dataset digest mismatch" in reason for reason in diff.hard_failures)
        assert diff.reproduced is False

    def test_changed_metric_value_is_a_disagreement(self) -> None:
        corpus = synthetic_corpus(seed=16, n_rows=160, task_type=TaskType.BINARY)
        config = _config()
        record = run_endpoint(corpus, config=config, seed=config.seeds[0])
        changed_metric = replace(
            record.result.metrics[0], value=record.result.metrics[0].value + 1.0
        )
        changed = replace(
            record,
            result=replace(record.result, metrics=[changed_metric, *record.result.metrics[1:]]),
        )

        diff = verify_reproducible(record, changed, 0.0)
        assert any(d.name == changed_metric.name for d in diff.disagreements)
        assert diff.reproduced is False
