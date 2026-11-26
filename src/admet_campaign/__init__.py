"""Benchmark campaign harness.  The campaign itself is a separate, human-triggered step."""

from admet_campaign.report import render_campaign
from admet_campaign.reproduce import MetricDiff, ReproducibilityDiff, verify_reproducible
from admet_campaign.runner import (
    CampaignConfig,
    CampaignResult,
    EndpointRecord,
    RefusalRecord,
    SeedAggregate,
    UnavailableSource,
    aggregate_seeds,
    run_campaign,
    run_endpoint,
)
from admet_campaign.sources import (
    ASAPOpenADMETSource,
    CorpusRecord,
    CorpusRow,
    DatasetSource,
    DigestMismatchError,
    LocalCsvSource,
    PolarisSource,
    TDCSource,
)

__all__ = [
    "ASAPOpenADMETSource",
    "CampaignConfig",
    "CampaignResult",
    "CorpusRecord",
    "CorpusRow",
    "DatasetSource",
    "DigestMismatchError",
    "EndpointRecord",
    "LocalCsvSource",
    "MetricDiff",
    "PolarisSource",
    "RefusalRecord",
    "ReproducibilityDiff",
    "SeedAggregate",
    "TDCSource",
    "UnavailableSource",
    "aggregate_seeds",
    "render_campaign",
    "run_campaign",
    "run_endpoint",
    "verify_reproducible",
]
