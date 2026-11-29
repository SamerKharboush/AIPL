# Reproducing the README screenshots

Every image in `img/` comes from a local run of this repository. None is a mock-up. When the
dashboard or the MLflow schema changes, regenerate the affected image rather than letting the
README show a version of the product that no longer exists.

Bring the stack up first:

```bash
make up        # API :8000, web :8080, MLflow :5001
```

## Before you capture anything from MLflow

MLflow records `mlflow.user` and an absolute `mlflow.source.name` path on every run. Both are
shown in the run table and on the run page, and both leak a local username and home directory
into a public repository. **Hide the `User` and `Source` columns in the column selector before
capturing**, and check the run page for the `Source` block.

## The web images

Build a demo library with a few deliberately malformed rows, so the validation panel shows real
rejections instead of an empty table:

```bash
uv run python - <<'PY'
import csv
rows = [r["smiles"] for i, r in enumerate(csv.DictReader(open("data/raw/bbb_penetration_b3db.csv", newline="", encoding="utf-8"))) if i < 1200]
rows += ["C1CC", "not_a_molecule", "C(C)(C)(C)(C)C", "[Xx]CCO", "c1ccccc1C("]
with open("demo-library.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["smiles"]); w.writerows([s] for s in rows)
PY
```

Load it at <http://127.0.0.1:8080>, keep the defaults, and submit. All four web images come
from that one report.

| Image | What it must show |
|---|---|
| `img/web-library-validation.png` | The **Library validation** panel with the rejected-row table expanded: row number, reason and the offending string. |
| `img/web-coverage-dial.png` | The **Coverage dial** with its risk-coverage curve, the retained/set-aside counts and the error at the selected coverage. |
| `img/web-compound-intervals.png` | The **Compound library** table: a point value, its `±` uncertainty, its conformal interval and an out-of-domain flag. |
| `img/web-prioritized-shortlist.png` | The **Prioritized shortlist** with the scoring function printed above the table. |

## The MLflow images

| Image | How to get it |
|---|---|
| `img/mlflow-refused-run.png` | Search `tags.run.outcome = 'refused'`, open a run, frame `run.outcome` and `refusal.reason` together. |
| `img/mlflow-gated-run.png` | Open any run whose name has no `:refused` suffix; frame the `run.outcome: gated` tag and the leakage findings. |
| `img/mlflow-metrics-with-ci.png` | The run's **Overview** metrics list, scrolled so a metric sits beside its `.ci_low` and `.ci_high`. |
| `img/mlflow-metric-charts.png` | **Model metrics**, filtered to `auroc`, showing the value beside both bounds. |
| `img/mlflow-pinned-parameters.png` | The run's parameters: `dataset_digest`, `near_duplicate_threshold`, `lgbm_params`, `model_version`. |

Capture at a window at least 1400px wide so the text stays legible at GitHub's rendered width,
and save as PNG under the exact filenames above — the README references them directly.
