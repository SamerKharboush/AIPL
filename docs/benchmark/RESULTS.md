# Benchmark campaign results

Every number here came from `trustbioeval.gate.evaluate` through `admet_campaign.runner`, on a split that passed the leakage audit. Each is tied to a `dataset_digest`, a split kind, three seeds and a resolved hyperparameter set; `docs/benchmark/results/` holds the full records and `docs/benchmark/curation_manifest.json` records how each corpus was built.

**Point estimate columns carry two spreads.** The bracketed interval is the bootstrap confidence interval of the first seed's estimate on its own test set. The seed-range column is how far the value moved across the three seeds. They measure different things and are never merged.

## Scaffold split

Whole Bemis-Murcko scaffold groups sit on one side of the boundary, with the rarest scaffolds in test, so the test set measures generalization to unseen chemistry rather than interpolation within a series.

| Endpoint | Task | Rows | Test | Primary metric | Seed range | Conformal | Worst class | Capacity |
|---|---|---|---|---|---|---|---|---|
| `ames_mutagenicity` | binary | 6634 | 1296 | AUROC 0.7591 [0.7458, 0.7947] | 0.7497-0.7717 | 0.894 cov | 0.876 (class 1) | 1200t/63l |
| `ames_mutagenicity_hansen` | binary | 6487 | 1275 | AUROC 0.7558 [0.7319, 0.7833] | 0.7516-0.7579 | 0.895 cov | 0.878 (class 1) | 1200t/63l |
| `aqueous_solubility_chembl` | regression | 12894 | 2578 | **refused** | -- | -- | -- | Split has leakage findings at or above warning |
| `aqueous_solubility_esol` | regression | 1115 | 213 | MAE 0.8755 [0.7893, 0.9549] | 0.8568-0.8971 | 0.016 dev | -- | 1200t/63l |
| `aqueous_solubility_ons` | regression | 898 | 179 | MAE 0.8590 [0.7336, 0.9525] | 0.8388-0.8848 | 0.015 dev | -- | 200t/31l |
| `bbb_penetration` | binary | 1906 | 381 | **refused** | -- | -- | -- | Split has leakage findings at or above warning |
| `bbb_penetration_b3db` | binary | 3935 | 787 | **refused** | -- | -- | -- | Split has leakage findings at or above warning |
| `clearance_invivo` | regression | 5897 | 1178 | **refused** | -- | -- | -- | Split has leakage findings at or above warning |
| `cyp2c9_inhibition` | regression | 965 | 193 | MAE 0.5760 [0.5035, 0.6602] | 0.5712-0.5816 | 0.019 dev | -- | 1200t/63l |
| `cyp2d6_inhibition` | regression | 1122 | 224 | **refused** | -- | -- | -- | Split has leakage findings at or above warning |
| `cyp3a4_inhibition` | regression | 1985 | 397 | **refused** | -- | -- | -- | Split has leakage findings at or above warning |
| `lipophilicity_logd74` | regression | 4102 | 819 | **refused** | -- | -- | -- | Split has leakage findings at or above warning |
| `logd_chembl` | regression | 20611 | 4121 | **refused** | -- | -- | -- | Split has leakage findings at or above warning |
| `plasma_protein_binding` | regression | 1980 | 396 | **refused** | -- | -- | -- | Split has leakage findings at or above warning |

## Temporal split

Train is the earlier literature and test the later, ordered by the publication year of the measurement. This is the split that answers "would this model have been right about what came next", and it is the one most ADMET papers do not report.

| Endpoint | Task | Rows | Test | Primary metric | Seed range | Conformal | Worst class | Capacity |
|---|---|---|---|---|---|---|---|---|
| `aqueous_solubility_chembl` | regression | 12894 | 2579 | **refused** | -- | -- | -- | Split has leakage findings at or above warning |
| `clearance_invivo` | regression | 5897 | 1179 | **refused** | -- | -- | -- | Split has leakage findings at or above warning |
| `cyp2c9_inhibition` | regression | 965 | 193 | MAE 0.6059 [0.5348, 0.6618] | 0.5982-0.6186 | 0.013 dev | -- | 1200t/63l |
| `cyp2d6_inhibition` | regression | 1122 | 224 | MAE 0.6438 [0.5847, 0.7137] | 0.6384-0.6508 | 0.012 dev | -- | 1200t/63l |
| `cyp3a4_inhibition` | regression | 1985 | 397 | **refused** | -- | -- | -- | Split has leakage findings at or above warning |
| `logd_chembl` | regression | 20611 | 4122 | **refused** | -- | -- | -- | Split has leakage findings at or above warning |
| `plasma_protein_binding` | regression | 1980 | 396 | **refused** | -- | -- | -- | Split has leakage findings at or above warning |

## Every metric, every endpoint

### `ames_mutagenicity` / scaffold

6634 structures, digest `7bca686ca7d0bd34`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 1200, 'num_leaves': 63, 'learning_rate': 0.02, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

| Metric | Mean across seeds | Bootstrap CI (seed 1) | Seed range |
|---|---|---|---|
| `auroc` | 0.7591 | [0.7458, 0.7947] | 0.7497-0.7717 |
| `auprc` | 0.7709 | [0.7494, 0.8107] | 0.7639-0.7822 |
| `brier` | 0.2397 | [0.2146, 0.2500] | 0.2311-0.2487 |
| `expected_calibration_error` | 0.1786 | [0.1509, 0.1973] | 0.1694-0.1964 |
| `conformal_coverage` | 0.8935 | [0.8804, 0.9136] | 0.8897-0.8981 |
| `conformal_coverage[class=0]` | 0.9118 | [0.8898, 0.9323] | 0.9071-0.9165 |
| `conformal_coverage[class=1]` | 0.8759 | [0.8593, 0.9077] | 0.8638-0.8850 |
| `error_at_coverage` | 0.2602 | [0.2268, 0.2806] | 0.2513-0.2647 |

Audit checks run: structure_key, near_duplicate, scaffold.

- `info` temporal_not_run: temporal check did not run: dates were not supplied

### `ames_mutagenicity_hansen` / scaffold

6487 structures, digest `cd10e09890e7c43f`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 1200, 'num_leaves': 63, 'learning_rate': 0.02, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

| Metric | Mean across seeds | Bootstrap CI (seed 1) | Seed range |
|---|---|---|---|
| `auroc` | 0.7558 | [0.7319, 0.7833] | 0.7516-0.7579 |
| `auprc` | 0.7617 | [0.7267, 0.7932] | 0.7596-0.7646 |
| `brier` | 0.2429 | [0.2212, 0.2558] | 0.2361-0.2530 |
| `expected_calibration_error` | 0.1851 | [0.1512, 0.1990] | 0.1703-0.2071 |
| `conformal_coverage` | 0.8946 | [0.8729, 0.9075] | 0.8902-0.8980 |
| `conformal_coverage[class=0]` | 0.9110 | [0.8823, 0.9278] | 0.9058-0.9152 |
| `conformal_coverage[class=1]` | 0.8783 | [0.8495, 0.8997] | 0.8746-0.8809 |
| `error_at_coverage` | 0.2737 | [0.2441, 0.3031] | 0.2609-0.2847 |

Audit checks run: structure_key, near_duplicate, scaffold.

- `info` temporal_not_run: temporal check did not run: dates were not supplied

### `aqueous_solubility_chembl` / scaffold

12894 structures (log S (mol/L)), digest `ece4af58c9a8320b`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 1200, 'num_leaves': 63, 'learning_rate': 0.02, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

**The gate refused this endpoint.** Reasons, verbatim:

- seed 11: Split has leakage findings at or above warning: [warning] 46 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9725)
- seed 23: Split has leakage findings at or above warning: [warning] 46 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9725)
- seed 37: Split has leakage findings at or above warning: [warning] 46 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9725)

### `aqueous_solubility_chembl` / temporal

12894 structures (log S (mol/L)), digest `ece4af58c9a8320b`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 1200, 'num_leaves': 63, 'learning_rate': 0.02, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

**The gate refused this endpoint.** Reasons, verbatim:

- seed 11: Split has leakage findings at or above warning: [warning] 2 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.8866); [warning] 24 ring scaffold(s) shared across the split; 110/2579 test molecule(s) (4.3%) sit on a shared scaffold; [warning] the acyclic scaffold ("") is shared across the split: 1/2579 test molecule(s) (0.0%) are acyclic
- seed 23: Split has leakage findings at or above warning: [warning] 2 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.8866); [warning] 24 ring scaffold(s) shared across the split; 110/2579 test molecule(s) (4.3%) sit on a shared scaffold; [warning] the acyclic scaffold ("") is shared across the split: 1/2579 test molecule(s) (0.0%) are acyclic
- seed 37: Split has leakage findings at or above warning: [warning] 2 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.8866); [warning] 24 ring scaffold(s) shared across the split; 110/2579 test molecule(s) (4.3%) sit on a shared scaffold; [warning] the acyclic scaffold ("") is shared across the split: 1/2579 test molecule(s) (0.0%) are acyclic

### `aqueous_solubility_esol` / scaffold

1115 structures (log S (mol/L)), digest `07dd44a8449fd280`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 1200, 'num_leaves': 63, 'learning_rate': 0.02, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

| Metric | Mean across seeds | Bootstrap CI (seed 1) | Seed range |
|---|---|---|---|
| `mae` | 0.8755 | [0.7893, 0.9549] | 0.8568-0.8971 |
| `rmse` | 1.0805 | [0.9848, 1.1615] | 1.0561-1.1104 |
| `spearman` | 0.8645 | [0.8191, 0.8971] | 0.8629-0.8658 |
| `interval_score` | 4.2663 | [3.8693, 4.6807] | 4.1911-4.3694 |
| `coverage_error` | 0.0158 | [0.0014, 0.0456] | 0.0033-0.0268 |
| `error_at_coverage` | 0.7910 | [0.6797, 0.8708] | 0.7675-0.8280 |

Audit checks run: structure_key, near_duplicate, scaffold.

- `info` temporal_not_run: temporal check did not run: dates were not supplied

### `aqueous_solubility_ons` / scaffold

898 structures (log S (mol/L)), digest `64d97986086ed439`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 200, 'num_leaves': 31, 'learning_rate': 0.1, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

| Metric | Mean across seeds | Bootstrap CI (seed 1) | Seed range |
|---|---|---|---|
| `mae` | 0.8590 | [0.7336, 0.9525] | 0.8388-0.8848 |
| `rmse` | 1.1387 | [0.9661, 1.2665] | 1.1187-1.1743 |
| `spearman` | 0.8124 | [0.7313, 0.8737] | 0.8031-0.8230 |
| `interval_score` | 5.3769 | [4.6412, 5.9791] | 5.1990-5.6895 |
| `coverage_error` | 0.0147 | [0.0006, 0.0497] | 0.0050-0.0285 |
| `error_at_coverage` | 0.8185 | [0.6367, 0.9531] | 0.7932-0.8423 |

Audit checks run: structure_key, near_duplicate, scaffold.

- `info` temporal_not_run: temporal check did not run: dates were not supplied

### `bbb_penetration` / scaffold

1906 structures, digest `755145a506c9e034`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 600, 'num_leaves': 31, 'learning_rate': 0.05, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

**The gate refused this endpoint.** Reasons, verbatim:

- seed 11: Split has leakage findings at or above warning: [warning] 2 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9231)
- seed 23: Split has leakage findings at or above warning: [warning] 2 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9231)
- seed 37: Split has leakage findings at or above warning: [warning] 2 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9231)

### `bbb_penetration_b3db` / scaffold

3935 structures, digest `fbcec90e559ef454`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 600, 'num_leaves': 63, 'learning_rate': 0.05, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

**The gate refused this endpoint.** Reasons, verbatim:

- seed 11: Split has leakage findings at or above warning: [warning] 2 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9231)
- seed 23: Split has leakage findings at or above warning: [warning] 2 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9231)
- seed 37: Split has leakage findings at or above warning: [warning] 2 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9231)

### `clearance_invivo` / scaffold

5897 structures (log10 mL/min/kg), digest `7c2278d55f585418`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 1200, 'num_leaves': 63, 'learning_rate': 0.02, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

**The gate refused this endpoint.** Reasons, verbatim:

- seed 11: Split has leakage findings at or above warning: [warning] 18 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9604)
- seed 23: Split has leakage findings at or above warning: [warning] 18 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9604)
- seed 37: Split has leakage findings at or above warning: [warning] 18 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9604)

### `clearance_invivo` / temporal

5897 structures (log10 mL/min/kg), digest `7c2278d55f585418`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 1200, 'num_leaves': 63, 'learning_rate': 0.02, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

**The gate refused this endpoint.** Reasons, verbatim:

- seed 11: Split has leakage findings at or above warning: [warning] 1 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.8534); [warning] 11 ring scaffold(s) shared across the split; 16/1179 test molecule(s) (1.4%) sit on a shared scaffold
- seed 23: Split has leakage findings at or above warning: [warning] 1 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.8534); [warning] 11 ring scaffold(s) shared across the split; 16/1179 test molecule(s) (1.4%) sit on a shared scaffold
- seed 37: Split has leakage findings at or above warning: [warning] 1 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.8534); [warning] 11 ring scaffold(s) shared across the split; 16/1179 test molecule(s) (1.4%) sit on a shared scaffold

### `cyp2c9_inhibition` / scaffold

965 structures (pIC50), digest `d35d1c61286fb338`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 1200, 'num_leaves': 63, 'learning_rate': 0.02, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

| Metric | Mean across seeds | Bootstrap CI (seed 1) | Seed range |
|---|---|---|---|
| `mae` | 0.5760 | [0.5035, 0.6602] | 0.5712-0.5816 |
| `rmse` | 0.8002 | [0.6702, 0.9457] | 0.7872-0.8164 |
| `spearman` | 0.2762 | [0.1636, 0.4354] | 0.2642-0.2995 |
| `interval_score` | 3.6942 | [2.8647, 4.7589] | 3.5955-3.7495 |
| `coverage_error` | 0.0192 | [0.0016, 0.0813] | 0.0088-0.0347 |
| `error_at_coverage` | 0.5355 | [0.4314, 0.6299] | 0.5174-0.5616 |

Audit checks run: structure_key, near_duplicate, scaffold.

- `info` temporal_not_run: temporal check did not run: dates were not supplied

### `cyp2c9_inhibition` / temporal

965 structures (pIC50), digest `d35d1c61286fb338`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 1200, 'num_leaves': 63, 'learning_rate': 0.02, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

| Metric | Mean across seeds | Bootstrap CI (seed 1) | Seed range |
|---|---|---|---|
| `mae` | 0.6059 | [0.5348, 0.6618] | 0.5982-0.6186 |
| `rmse` | 0.7579 | [0.6704, 0.8280] | 0.7421-0.7792 |
| `spearman` | 0.1062 | [-0.0242, 0.2536] | 0.0752-0.1348 |
| `interval_score` | 3.2463 | [2.9061, 3.7150] | 3.1132-3.3428 |
| `coverage_error` | 0.0133 | [0.0016, 0.0503] | 0.0067-0.0244 |
| `error_at_coverage` | 0.6005 | [0.5096, 0.6674] | 0.5817-0.6146 |

Audit checks run: structure_key, near_duplicate, scaffold, temporal.

### `cyp2d6_inhibition` / scaffold

1122 structures (pIC50), digest `9c1a1463ce9ff10b`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 1200, 'num_leaves': 63, 'learning_rate': 0.02, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

**The gate refused this endpoint.** Reasons, verbatim:

- seed 11: Split has leakage findings at or above warning: [warning] 2 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.8806)
- seed 23: Split has leakage findings at or above warning: [warning] 2 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.8806)
- seed 37: Split has leakage findings at or above warning: [warning] 2 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.8806)

### `cyp2d6_inhibition` / temporal

1122 structures (pIC50), digest `9c1a1463ce9ff10b`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 1200, 'num_leaves': 63, 'learning_rate': 0.02, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

| Metric | Mean across seeds | Bootstrap CI (seed 1) | Seed range |
|---|---|---|---|
| `mae` | 0.6438 | [0.5847, 0.7137] | 0.6384-0.6508 |
| `rmse` | 0.8080 | [0.7344, 0.8851] | 0.8010-0.8150 |
| `spearman` | 0.1645 | [0.0589, 0.3060] | 0.1548-0.1756 |
| `interval_score` | 3.3114 | [2.8538, 3.6543] | 3.2122-3.4101 |
| `coverage_error` | 0.0125 | [0.0018, 0.0509] | 0.0027-0.0196 |
| `error_at_coverage` | 0.6499 | [0.5775, 0.7353] | 0.6247-0.6708 |

Audit checks run: structure_key, near_duplicate, scaffold, temporal.

### `cyp3a4_inhibition` / scaffold

1985 structures (pIC50), digest `1019e800532e15dc`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 1200, 'num_leaves': 63, 'learning_rate': 0.02, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

**The gate refused this endpoint.** Reasons, verbatim:

- seed 11: Split has leakage findings at or above warning: [warning] 3 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9468)
- seed 23: Split has leakage findings at or above warning: [warning] 3 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9468)
- seed 37: Split has leakage findings at or above warning: [warning] 3 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9468)

### `cyp3a4_inhibition` / temporal

1985 structures (pIC50), digest `1019e800532e15dc`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 1200, 'num_leaves': 63, 'learning_rate': 0.02, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

**The gate refused this endpoint.** Reasons, verbatim:

- seed 11: Split has leakage findings at or above warning: [warning] 1 ring scaffold(s) shared across the split; 2/397 test molecule(s) (0.5%) sit on a shared scaffold
- seed 23: Split has leakage findings at or above warning: [warning] 1 ring scaffold(s) shared across the split; 2/397 test molecule(s) (0.5%) sit on a shared scaffold
- seed 37: Split has leakage findings at or above warning: [warning] 1 ring scaffold(s) shared across the split; 2/397 test molecule(s) (0.5%) sit on a shared scaffold

### `lipophilicity_logd74` / scaffold

4102 structures (log D (octanol/water, pH 7.4)), digest `58b6b17989cbc9b8`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 600, 'num_leaves': 31, 'learning_rate': 0.05, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

**The gate refused this endpoint.** Reasons, verbatim:

- seed 11: Split has leakage findings at or above warning: [warning] 13 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9691)
- seed 23: Split has leakage findings at or above warning: [warning] 13 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9691)
- seed 37: Split has leakage findings at or above warning: [warning] 13 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9691)

### `logd_chembl` / scaffold

20611 structures (log D), digest `da015ee1e2090a85`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 600, 'num_leaves': 31, 'learning_rate': 0.05, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

**The gate refused this endpoint.** Reasons, verbatim:

- seed 11: Split has leakage findings at or above warning: [warning] 175 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9725)
- seed 23: Split has leakage findings at or above warning: [warning] 175 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9725)
- seed 37: Split has leakage findings at or above warning: [warning] 175 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9725)

### `logd_chembl` / temporal

20611 structures (log D), digest `da015ee1e2090a85`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 600, 'num_leaves': 31, 'learning_rate': 0.05, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

**The gate refused this endpoint.** Reasons, verbatim:

- seed 11: Split has leakage findings at or above warning: [warning] 1 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.8519); [warning] 50 ring scaffold(s) shared across the split; 184/4122 test molecule(s) (4.5%) sit on a shared scaffold; [warning] the acyclic scaffold ("") is shared across the split: 3/4122 test molecule(s) (0.1%) are acyclic
- seed 23: Split has leakage findings at or above warning: [warning] 1 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.8519); [warning] 50 ring scaffold(s) shared across the split; 184/4122 test molecule(s) (4.5%) sit on a shared scaffold; [warning] the acyclic scaffold ("") is shared across the split: 3/4122 test molecule(s) (0.1%) are acyclic
- seed 37: Split has leakage findings at or above warning: [warning] 1 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.8519); [warning] 50 ring scaffold(s) shared across the split; 184/4122 test molecule(s) (4.5%) sit on a shared scaffold; [warning] the acyclic scaffold ("") is shared across the split: 3/4122 test molecule(s) (0.1%) are acyclic

### `plasma_protein_binding` / scaffold

1980 structures (% bound), digest `5024ac6c3dfcc82e`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 1200, 'num_leaves': 63, 'learning_rate': 0.02, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

**The gate refused this endpoint.** Reasons, verbatim:

- seed 11: Split has leakage findings at or above warning: [warning] 1 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9018)
- seed 23: Split has leakage findings at or above warning: [warning] 1 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9018)
- seed 37: Split has leakage findings at or above warning: [warning] 1 cross-boundary pair(s) exceed count-Tanimoto 0.85 (max 0.9018)

### `plasma_protein_binding` / temporal

1980 structures (% bound), digest `5024ac6c3dfcc82e`, seeds [11, 23, 37], 1000 bootstrap resamples, capacity `{'n_estimators': 1200, 'num_leaves': 63, 'learning_rate': 0.02, 'n_jobs': -1, 'deterministic': True, 'force_row_wise': True}`.

**The gate refused this endpoint.** Reasons, verbatim:

- seed 11: Split has leakage findings at or above warning: [warning] 8 ring scaffold(s) shared across the split; 13/396 test molecule(s) (3.3%) sit on a shared scaffold; [warning] the acyclic scaffold ("") is shared across the split: 1/396 test molecule(s) (0.3%) are acyclic
- seed 23: Split has leakage findings at or above warning: [warning] 8 ring scaffold(s) shared across the split; 13/396 test molecule(s) (3.3%) sit on a shared scaffold; [warning] the acyclic scaffold ("") is shared across the split: 1/396 test molecule(s) (0.3%) are acyclic
- seed 37: Split has leakage findings at or above warning: [warning] 8 ring scaffold(s) shared across the split; 13/396 test molecule(s) (3.3%) sit on a shared scaffold; [warning] the acyclic scaffold ("") is shared across the split: 1/396 test molecule(s) (0.3%) are acyclic

## Published reference points

These are **not** like-for-like comparisons and no delta against them is computed anywhere in this repository. Row counts differ after standardization and skeleton-level deduplication; the published figures are third-party snapshots rather than a live leaderboard read; and a leaderboard entry is tuned against its own split. They are here to put the magnitudes in context.

| Our endpoint | Benchmark | Metric | Published | Model | Source |
|---|---|---|---|---|---|
| `ames_mutagenicity` | TDC AMES | AUROC | 0.8723 | best configuration after optimization | biorxiv.org/content/10.64898/2026.02.26.708193v1 (2026 critical-assessment paper) |
| `ames_mutagenicity` | TDC AMES | AUROC | 0.837 | ContextPred | benchmarklist.com/models/contextpred/ (2026-05-28 snapshot) |
| `bbb_penetration` | TDC BBB_Martins | AUROC | 0.924 | MiniMol (rank 1 in snapshot) | benchmarklist.com/benchmarks/tdc_bbb_martins/ (2026-05-28 snapshot) |
| `bbb_penetration` | TDC BBB_Martins | AUROC | 0.916 | MapLight | benchmarklist.com/benchmarks/tdc_bbb_martins/ (2026-05-28 snapshot) |
| `bbb_penetration` | TDC BBB_Martins | AUROC | 0.821 | Chemprop | benchmarklist.com/benchmarks/tdc_bbb_martins/ (2026-05-28 snapshot) |
| `lipophilicity_logd74` | TDC Lipophilicity_AstraZeneca | MAE | 0.467 | Chemprop-RDKit | benchmarklist.com/models/chemprop-rdkit/ (2026-05-28 snapshot) |
| `lipophilicity_logd74` | TDC Lipophilicity_AstraZeneca | MAE | 0.512 | ADMETrix | benchmarklist.com/models/admetrix/ (2026-05-28 snapshot) |

The 2026 critical assessment cited above independently reports leakage and overfitting concerns in TDC leaderboard entries, with one Lipophilicity result moving from rank 13 to rank 5 under a stricter protocol. That is the same failure mode this platform's leakage gate exists to make impossible, which is a reason to read any leaderboard delta -- including one computed from this table -- with care.
