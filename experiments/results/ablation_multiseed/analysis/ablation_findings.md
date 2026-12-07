# Multi-seed ablation analysis

- Seeds: 7, 42, 99, 123, 2025
- Observations: 25 (five configurations per seed)
- All contrasts are paired by seed.
- The same patient-group-disjoint train/validation/test split is reused.

## Aggregate performance

| Configuration | PR-AUC | ROC-AUC | Precision | Recall | F1 | F2 |
|---|---:|---:|---:|---:|---:|---:|
| Centralized NN | 0.2145 ± 0.0029 | 0.6719 ± 0.0028 | 0.1433 ± 0.0011 | 0.7833 ± 0.0191 | 0.2422 ± 0.0013 | 0.4136 ± 0.0036 |
| FedAvg, no DP, non-IID | 0.2038 ± 0.0010 | 0.6665 ± 0.0011 | 0.1458 ± 0.0024 | 0.7709 ± 0.0191 | 0.2452 ± 0.0024 | 0.4149 ± 0.0011 |
| FedAvg, DP, non-IID | 0.1689 ± 0.0038 | 0.6092 ± 0.0067 | 0.1224 ± 0.0022 | 0.8451 ± 0.0157 | 0.2139 ± 0.0030 | 0.3875 ± 0.0030 |
| FedAvg, no DP, IID | 0.2057 ± 0.0012 | 0.6686 ± 0.0012 | 0.1453 ± 0.0017 | 0.7847 ± 0.0095 | 0.2452 ± 0.0021 | 0.4173 ± 0.0016 |
| FedAvg, DP, IID | 0.1693 ± 0.0030 | 0.6099 ± 0.0052 | 0.1218 ± 0.0025 | 0.8538 ± 0.0259 | 0.2131 ± 0.0030 | 0.3875 ± 0.0013 |

Values are mean ± standard deviation across five training seeds.

## Paired effects

Differences are right configuration minus left configuration, paired within seed.

| Comparison | Δ PR-AUC | Δ ROC-AUC | Δ Precision | Δ Recall | Δ F1 | Δ F2 |
|---|---:|---:|---:|---:|---:|---:|
| DP effect, non-IID | -0.0348 | -0.0574 | -0.0234 | +0.0742 | -0.0314 | -0.0275 |
| DP effect, IID | -0.0363 | -0.0586 | -0.0235 | +0.0692 | -0.0321 | -0.0298 |
| Partition effect, no DP | +0.0019 | +0.0020 | -0.0005 | +0.0138 | approximately 0 | +0.0024 |
| Partition effect, DP | +0.0004 | +0.0008 | -0.0007 | +0.0088 | -0.0008 | approximately 0 |
| FedAvg IID no-DP vs centralized | -0.0088 | -0.0033 | +0.0020 | +0.0013 | +0.0030 | +0.0037 |

## Interpretation

- The centralized neural network achieved the strongest average PR-AUC and ROC-AUC.
- Non-private FedAvg was relatively close to the centralized model on ranking metrics in this experiment.
- Enabling DP was associated with lower PR-AUC, ROC-AUC, precision, F1, and F2, alongside higher recall.
- IID versus non-IID partitioning produced comparatively small differences in these experiments.
- These findings are specific to this dataset, model, partitioning method, and training configuration. They are not universal properties of federated learning.

## Privacy accounting

| Configuration | Maximum client epsilon |
|---|---:|
| FedAvg, no DP, non-IID | N/A — DP disabled |
| FedAvg, DP, non-IID | 3.6155 ± 0.1789 |
| FedAvg, no DP, IID | N/A — DP disabled |
| FedAvg, DP, IID | 3.3043 ± 0.0000 |

The reported epsilon values are experimental basic-composition accounting estimates, not formal privacy guarantees. Secure RNG was disabled. These values should not be interpreted as a production privacy certification.

## Limitations

- Seeds vary training and, where applicable, partition randomness on one fixed patient-group-disjoint split. They do not measure uncertainty from resampling the population or creating new data splits.
- Five seeds provide a stability check, not a basis for strong statistical-significance claims.
- Clients are simulated partitions of one public dataset, not actual hospitals.
- FedAvg runs in one process and does not implement secure aggregation or real cross-hospital deployment.
- Secure RNG was disabled; privacy accounting and threat-model assumptions require further validation before formal privacy claims.
- The centralized and federated optimization procedures are not identical, even though the nominal epoch budget is matched.
- This is a research and portfolio experiment, not clinical validation or a clinical tool.

## Figures

The `figures/` directory contains metric comparisons with standard-deviation error bars and the DP/partition PR-AUC comparison.
