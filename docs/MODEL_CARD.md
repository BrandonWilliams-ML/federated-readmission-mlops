# Model and System Card

## Project

Federated Hospital Readmission Prediction Platform

This project investigates retrospective prediction of hospital readmission within 30 days. It compares a centralized neural-network benchmark with simulated FedAvg configurations, including IID and non-IID client partitions and optional differentially private training.

## Intended use

Educational, research, and engineering portfolio demonstration.

The models are not intended for:
- Clinical diagnosis or treatment decisions
- Patient prioritization or resource allocation
- Hospital reimbursement or insurance decisions
- Deployment in a real clinical workflow

No clinical utility, prospective validation, or improvement in patient outcomes has been demonstrated.

## Dataset and target

- Dataset: UCI Diabetes 130-US Hospitals (1999–2008)
- Original encounters: 101,766
- Unique patients: 71,518
- Positive label: `readmitted == '<30'`
- Negative label: `readmitted == '>30'` or `readmitted == 'NO'`

The dataset is historical and may contain selection, documentation, and population biases. Its results should not be assumed to generalize to current hospitals or patient populations.

## Prediction framing and features

The project frames prediction at hospital discharge. Discharge-related fields are therefore interpreted as available at that prediction moment.

Patient identifiers are used for group-aware splitting and excluded from model features. Preprocessing is fitted on training data only. The feature definition is maintained in `src/config.py`.

## Data splitting and leakage controls

Train, validation, and test partitions are separated at the patient level so encounters from the same patient do not cross partitions.

The validation set is used for threshold selection. The held-out test set is used for final evaluation, not threshold tuning.

The same prepared patient-group-disjoint split is reused across the five-seed ablation. Consequently, seed variation measures training and partition variability conditional on that split, not uncertainty across independently sampled populations.

## Models and federated simulation

The project evaluates:
- A centralized neural network
- FedAvg with IID client partitions, without DP
- FedAvg with non-IID client partitions, without DP
- FedAvg with IID client partitions and DP-SGD
- FedAvg with non-IID client partitions and DP-SGD

Federated clients are simulated patient-level partitions of one public dataset. Training runs in one process. This is not a deployment across independent hospitals and is not a security boundary.

The implementation does not provide secure aggregation, encrypted cross-silo communication, or a production distributed orchestration system.

## Multi-seed results

Across five seeds:

| Configuration | PR-AUC | ROC-AUC | Precision | Recall | F1 | F2 |
|---|---:|---:|---:|---:|---:|---:|
| Centralized NN | 0.2145 ± 0.0029 | 0.6719 ± 0.0028 | 0.1433 ± 0.0011 | 0.7833 ± 0.0191 | 0.2422 ± 0.0013 | 0.4136 ± 0.0036 |
| FedAvg, no DP, non-IID | 0.2038 ± 0.0010 | 0.6665 ± 0.0011 | 0.1458 ± 0.0024 | 0.7709 ± 0.0191 | 0.2452 ± 0.0024 | 0.4149 ± 0.0011 |
| FedAvg, DP, non-IID | 0.1689 ± 0.0038 | 0.6092 ± 0.0067 | 0.1224 ± 0.0022 | 0.8451 ± 0.0157 | 0.2139 ± 0.0030 | 0.3875 ± 0.0030 |
| FedAvg, no DP, IID | 0.2057 ± 0.0012 | 0.6686 ± 0.0012 | 0.1453 ± 0.0017 | 0.7847 ± 0.0095 | 0.2452 ± 0.0021 | 0.4173 ± 0.0016 |
| FedAvg, DP, IID | 0.1693 ± 0.0030 | 0.6099 ± 0.0052 | 0.1218 ± 0.0025 | 0.8538 ± 0.0259 | 0.2131 ± 0.0030 | 0.3875 ± 0.0013 |

Values are mean ± standard deviation across five seeds on the same fixed split.

The centralized neural network had the strongest average PR-AUC and ROC-AUC. Non-private FedAvg was relatively close on these metrics. In this setup, DP configurations had lower ranking and F1/F2 metrics but higher recall. These are empirical results for this implementation, not general conclusions about federated learning.

## Held-out evaluation and calibration diagnostics

A separate seed-42 evaluation report compares the centralized logistic-regression benchmark and the federated DP model:

| Metric | Centralized logistic regression | Federated DP |
|---|---:|---:|
| PR-AUC | 0.2115 | 0.1678 |
| ROC-AUC | 0.6707 | 0.6083 |
| Precision | 0.1448 | 0.1229 |
| Recall | 0.7875 | 0.8325 |
| F1 | 0.2447 | 0.2142 |
| F2 | 0.4172 | 0.3864 |
| Brier score | 0.2242 | 0.1020 |
| Log loss | 0.6418 | 0.4022 |

Thresholds in this evaluation were selected using validation data before test evaluation.

The test prevalence was approximately 10.87%. The constant-prevalence reference has an approximate Brier score of 0.0969 and log loss of 0.344. Both evaluated models had worse probability scores than these simple reference values. The probability outputs should therefore not be treated as well-calibrated risk estimates.

These seed-42 diagnostics concern the logistic-regression and federated DP models and should not be conflated with the five-seed neural-network ablation results.

## Subgroup analysis

The project includes descriptive subgroup metrics by age, gender, and race for groups meeting a minimum sample-size threshold.

The analysis found substantial differences in false-positive rates across groups, with the federated model generally producing higher false-positive rates in the evaluated subgroups. Some smaller groups showed particularly unstable or extreme estimates.

These results are exploratory. They are not a formal fairness audit, do not establish causality, and do not demonstrate that the models are fair or unbiased. Group sample sizes, historical data quality, and the choice of metrics all affect interpretation.

## Differential privacy scope

Opacus DP-SGD is used in selected federated experiments. The reported maximum-client epsilon values are experimental basic-composition estimates.

Important limitations:
- Secure RNG was disabled during experiments.
- Privacy accounting and threat-model assumptions have not undergone an independent formal audit.
- The simulation does not implement secure aggregation.
- Global preprocessing and class-weight calculations are not a complete decentralized privacy-preserving pipeline.

The project does not claim a production privacy guarantee or formal certification.

## Known limitations and risks

- Historical dataset with uncertain contemporary external validity.
- No external or prospective validation.
- No demonstrated clinical utility or patient-outcome improvement.
- Potential selection, documentation, and measurement bias.
- Subgroup results are descriptive and not a formal fairness assessment.
- Probability outputs show poor calibration against simple prevalence references in the seed-42 diagnostic evaluation.
- Federated clients are simulated, and training occurs in one process.
- Privacy accounting and implementation assumptions require further validation.
- Five seeds on one fixed split do not quantify population-sampling uncertainty.
- Centralized and federated optimization procedures are not identical.

## Responsible-use statement

This project is a technical portfolio demonstration only. It is not clinically validated, approved for patient-care decisions, HIPAA-certified, or deployed across real hospitals. No output should be used to make decisions about an individual patient.
