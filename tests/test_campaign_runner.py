"""Runner tests: provenance on every record, real refusals, mean/spread aggregation."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from admet_campaign.runner import (
    CampaignConfig,
    EndpointRecord,
    aggregate_seeds,
    run_campaign,
    run_endpoint,
)
from admet_campaign.sources import LocalCsvSource
from admet_models.types import TaskType
from chemops.features import ecfp_counts
from chemops.types import SplitKind
from tests.fixtures.lgbm_params import TEST_SCALE_LGBM_PARAMS
from tests.fixtures.synthetic_campaign import (
    corpus_with_crossing,
    synthetic_corpus,
    write_corpus_csv,
)
from trustbioeval.digest import dataset_digest
from trustbioeval.metrics import MIN_SURVIVING_RESAMPLES
from trustbioeval.types import EvaluationResult, LeakageReport, MetricValue


def _config(
    *,
    split_kind: SplitKind = SplitKind.SCAFFOLD,
    seeds: tuple[int, ...] = (11, 12, 13),
) -> CampaignConfig:
    return CampaignConfig(
        split_kind=split_kind,
        seeds=seeds,
        model_version="synthetic-harness-v0",
        lgbm_params=TEST_SCALE_LGBM_PARAMS,
        feature_builder=partial(ecfp_counts, n_bits=64),
        n_bootstrap=40,
        n_members=3,
        calibration_fraction=0.35,
        fingerprint_bits=512,
    )


def _metric_tuple(record: EndpointRecord) -> tuple[tuple[str, float, float, float], ...]:
    return tuple((m.name, m.value, m.ci_low, m.ci_high) for m in record.result.metrics)


class TestRunEndpoint:
    @pytest.mark.parametrize("split_kind", [SplitKind.SCAFFOLD, SplitKind.TEMPORAL])
    def test_record_carries_digest_ci_leakage_seed_and_version(self, split_kind: SplitKind) -> None:
        corpus = synthetic_corpus(seed=2, n_rows=160, task_type=TaskType.BINARY)
        config = _config(split_kind=split_kind)
        seed = config.seeds[0]
        record = run_endpoint(corpus, config=config, seed=seed)

        assert record.digest == corpus.digest
        assert record.result.digest == corpus.digest
        assert record.seed == seed == record.result.seed
        assert record.model_version == config.model_version == record.result.model_version
        assert record.split_kind == split_kind.value == record.result.split_kind
        assert record.result.leakage_report.checks_run
        names = {metric.name for metric in record.result.metrics}
        assert {"auroc", "expected_calibration_error", "conformal_coverage"} <= names
        continuous = {"auroc", "auprc", "mae", "rmse", "spearman"}
        for metric in record.result.metrics:
            assert metric.n_bootstrap == config.n_bootstrap
            assert metric.ci_low <= metric.ci_high
            if metric.name in continuous:
                assert not (metric.ci_low == metric.value == metric.ci_high), (
                    f"{metric.name} has a zero-width CI pinned on its point value"
                )

    def test_same_inputs_and_seed_reproduce_identical_records(self) -> None:
        corpus = synthetic_corpus(seed=6, n_rows=160, task_type=TaskType.BINARY)
        config = _config()
        a = run_endpoint(corpus, config=config, seed=config.seeds[0])
        b = run_endpoint(corpus, config=config, seed=config.seeds[0])
        assert a == b
        assert _metric_tuple(a) == _metric_tuple(b)
        assert a.branch_artifact_version == b.branch_artifact_version

    def test_regression_path_uses_intervals_and_coverage_error(self) -> None:
        corpus = synthetic_corpus(seed=7, n_rows=160, task_type=TaskType.REGRESSION)
        record = run_endpoint(corpus, config=_config(), seed=19)
        names = {metric.name for metric in record.result.metrics}
        # Regression gets conformal interval metrics, not the classifier's Mondrian set
        # coverage; Spearman is required and must not collapse on constant predictions.
        assert {"mae", "rmse", "spearman", "interval_score", "coverage_error"} <= names
        assert "conformal_coverage" not in names


class TestSeedAggregation:
    def test_aggregate_is_mean_and_spread_not_best_seed(self) -> None:
        """Seed aggregation must report the mean and the spread, never the winning seed."""
        rng = np.random.default_rng(seed=21)
        values = tuple(float(v) for v in rng.uniform(low=0.0, high=1.0, size=4))
        assert max(values) != float(np.mean(values)), "fixture needs a distinguishable best seed"
        digest = dataset_digest(["synthetic", "rows"])
        records = tuple(
            EndpointRecord(
                endpoint_name="synthetic_binary",
                task="binary",
                split_kind="scaffold",
                seed=100 + i,
                model_version="synthetic-harness-v0",
                lgbm_params=TEST_SCALE_LGBM_PARAMS,
                digest=digest,
                branch_artifact_version="synthetic-artifact",
                result=EvaluationResult(
                    metrics=[
                        MetricValue(
                            name="synthetic_metric",
                            value=value,
                            ci_low=value - 1.0,
                            ci_high=value + 1.0,
                            n_bootstrap=10,
                        )
                    ],
                    digest=digest,
                    leakage_report=LeakageReport(),
                    split_kind="scaffold",
                    seed=100 + i,
                    model_version="synthetic-harness-v0",
                ),
            )
            for i, value in enumerate(values)
        )

        aggregate = aggregate_seeds(records)[0]
        assert aggregate.metric_name == "synthetic_metric"
        assert aggregate.mean == pytest.approx(float(np.mean(values)))
        assert aggregate.spread == pytest.approx(max(values) - min(values))
        assert aggregate.values == values
        assert aggregate.mean != max(values), "aggregation returned the best seed's value"


class TestCampaignRefusal:
    def test_refusal_is_reported_and_campaign_continues(self, tmp_path: Path) -> None:
        """A gate refusal must appear in the output; other endpoints still run."""
        clean = synthetic_corpus(seed=8, n_rows=160, task_type=TaskType.BINARY)
        dirty = replace(corpus_with_crossing(clean, n_copies=64), endpoint_name="synthetic_leaky")
        clean_path = write_corpus_csv(tmp_path / "clean.csv", clean)
        dirty_path = write_corpus_csv(tmp_path / "dirty.csv", dirty)
        sources = [
            LocalCsvSource(
                dirty_path,
                endpoint_name=dirty.endpoint_name,
                task_type=dirty.task_type,
                date_column="date",
            ),
            LocalCsvSource(
                clean_path,
                endpoint_name=clean.endpoint_name,
                task_type=clean.task_type,
                date_column="date",
            ),
        ]
        # A temporal split lets the planted donor sit on both sides of the boundary;
        # a scaffold split would put every donor copy in one whole-scaffold group.
        config = _config(split_kind=SplitKind.TEMPORAL, seeds=(31, 32, 33))

        campaign = run_campaign(sources, config=config)

        assert campaign.refusals, "the leaked structure was silently dropped"
        assert all(r.endpoint_name == "synthetic_leaky" for r in campaign.refusals)
        assert all("leakage" in r.reason.lower() for r in campaign.refusals)
        assert all(r.digest == dirty.digest for r in campaign.refusals)
        assert len(campaign.records) == len(config.seeds)
        assert all(r.endpoint_name == "synthetic_binary" for r in campaign.records)

    def test_unavailable_source_is_reported(self) -> None:
        from admet_campaign.sources import TDCSource

        campaign = run_campaign(
            [TDCSource("synthetic_tdc", task_type=TaskType.BINARY)], config=_config()
        )
        assert campaign.records == ()
        assert campaign.refusals == ()
        assert len(campaign.unavailable) == 1
        assert "pytdc" in campaign.unavailable[0].reason


class TestCampaignDeterminism:
    def test_two_identical_campaigns_produce_identical_records(self, tmp_path: Path) -> None:
        corpus = synthetic_corpus(seed=9, n_rows=160, task_type=TaskType.BINARY)
        path = write_corpus_csv(tmp_path / "same.csv", corpus)
        source = LocalCsvSource(
            path,
            endpoint_name=corpus.endpoint_name,
            task_type=corpus.task_type,
            date_column="date",
        )
        config = _config(seeds=(41, 42, 43))

        first = run_campaign([source], config=config)
        second = run_campaign([source], config=config)

        assert first.records == second.records
        assert first.refusals == second.refusals
        assert len(first.records) == len(config.seeds)


class TestConfigRejectsAnUnusableBootstrapCount:
    """The config's floor must match the floor the metrics module enforces.

    ``CampaignConfig`` validated ``n_bootstrap >= 1`` while
    ``trustbioeval.metrics`` refuses anything under ``MIN_SURVIVING_RESAMPLES``.  A
    config accepting 5 therefore failed only after standardizing, splitting, auditing
    and fitting -- an expensive way to learn the value could never have worked.
    """

    def test_below_the_metrics_floor_is_refused_at_construction(self) -> None:
        with pytest.raises(ValueError, match="n_bootstrap must be >="):
            CampaignConfig(
                split_kind=SplitKind.SCAFFOLD,
                seeds=(1, 2, 3),
                model_version="t",
                lgbm_params=TEST_SCALE_LGBM_PARAMS,
                n_bootstrap=MIN_SURVIVING_RESAMPLES - 1,
            )

    def test_the_floor_is_the_metrics_module_constant_not_a_local_copy(self) -> None:
        cfg = CampaignConfig(
            split_kind=SplitKind.SCAFFOLD,
            seeds=(1, 2, 3),
            model_version="t",
            lgbm_params=TEST_SCALE_LGBM_PARAMS,
            n_bootstrap=MIN_SURVIVING_RESAMPLES,
        )
        assert cfg.n_bootstrap == MIN_SURVIVING_RESAMPLES
