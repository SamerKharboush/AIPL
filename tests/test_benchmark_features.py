from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts import benchmark, benchmark_report


def test_feature_sets_use_separate_cache_files(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(benchmark, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(
        benchmark,
        "maplight_feature_union",
        lambda structures: np.ones((len(structures), 5), dtype=np.float32),
    )
    monkeypatch.setattr(
        benchmark,
        "ecfp_counts",
        lambda structures, *, n_bits: np.zeros((len(structures), n_bits), dtype=np.int32),
    )
    structures = ("row-1", "row-2")

    maplight = benchmark._features("synthetic", "a" * 64, structures)
    ecfp = benchmark._features("synthetic", "a" * 64, structures, feature_set="ecfp")
    repeated = benchmark._features("synthetic", "a" * 64, structures, feature_set="ecfp")

    assert maplight.shape == (2, 5)
    assert ecfp.shape == repeated.shape == (2, 512)
    assert np.array_equal(ecfp, repeated)
    assert {path.name for path in tmp_path.glob("*.npy")} == {
        f"synthetic.{('a' * 12)}.npy",
        f"synthetic.ecfp.{('a' * 12)}.npy",
    }


def test_ablation_and_repaired_results_have_distinct_paths() -> None:
    assert benchmark.result_path("synthetic", "scaffold").name == "synthetic.scaffold.json"
    assert (
        benchmark.result_path("synthetic", "scaffold", feature_set="ecfp").name
        == "synthetic.scaffold.ecfp.json"
    )
    assert (
        benchmark.result_path("synthetic", "scaffold", repair_leakage=True).name
        == "synthetic.scaffold.repair.json"
    )
    assert (
        benchmark.result_path("synthetic", "scaffold", feature_set="ecfp", repair_leakage=True).name
        == "synthetic.scaffold.ecfp.repair.json"
    )


def test_default_report_loader_excludes_ablation_and_repair_records(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(benchmark_report, "RESULTS_DIR", tmp_path)
    for name, result in (
        ("main.json", {"endpoint": "main"}),
        ("ablation.json", {"endpoint": "ablation", "feature_set": "ecfp"}),
        ("repair.json", {"endpoint": "repair", "repair_leakage": True}),
    ):
        (tmp_path / name).write_text(json.dumps(result), encoding="utf-8")

    assert [item["endpoint"] for item in benchmark_report._load()] == ["main"]
