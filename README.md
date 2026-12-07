# Federated Hospital Readmission Prediction Platform

A reproducible applied machine learning and MLOps research project
comparing centralized learning with simulated federated learning for
retrospective 30-day hospital readmission prediction.

The project investigates how client data heterogeneity and differential
privacy affect model performance. It includes patient-level data
splitting, train-only preprocessing, FedAvg, Opacus DP-SGD, multi-seed
ablation experiments, threshold and subgroup analysis, MLflow tracking,
automated tests, and a FastAPI inference service.

> **Research and portfolio demonstration only.** This project is not
> clinically validated, approved for patient-care decisions,
> HIPAA-certified, or deployed across real hospitals. Federated clients
> are simulated patient-level partitions in a single process. The
> implementation does not include secure aggregation or a production
> privacy guarantee.

## At a glance

-   **Task:** Binary classification of readmission within 30 days.
-   **Dataset:** UCI Diabetes 130-US Hospitals (1999--2008).
-   **Rows:** 101,766 encounters from 71,518 unique patients.
-   **Features:** 144 transformed features.
-   **Training approaches:** Centralized neural network and simulated
    federated FedAvg.
-   **Federated conditions:** IID and Dirichlet non-IID client
    partitions.
-   **Privacy experiment:** Optional client-side DP-SGD using Opacus.
-   **Experiment design:** Five configurations evaluated across five
    random seeds.
-   **Serving:** FastAPI.
-   **Experiment tracking:** MLflow.

## Research question

How do federated training, client data heterogeneity, and differential
privacy affect predictive performance in a retrospective hospital
readmission prediction task?

The experiments are designed to expose trade-offs rather than assume
that federated learning or differential privacy necessarily improves
model performance.

## Dataset and target

The project uses the **Diabetes 130-US Hospitals for Years 1999--2008**
dataset from the UCI Machine Learning Repository.

-   Dataset page:
    https://archive.ics.uci.edu/dataset/296/diabetes+130-us-hospitals+for+years+1999-2008
-   DOI: `10.24432/C54889`
-   Historical period: 1999--2008
-   Encounters: 101,766
-   Unique patients: 71,518

### Target definition

The binary target is defined as follows:

  Original `readmitted` value     Target
  ----------------------------- --------
  `<30`                                1
  `>30`                                0
  `NO`                                 0

The positive class represents readmission within 30 days.

`patient_nbr` is used for patient-group splitting and excluded from
model inputs. Patient and encounter identifiers are not used as
predictive features.

### Prediction framing

The prediction is framed at hospital discharge. Features must be
interpreted according to what is available at that point. This
retrospective experiment does not establish prospective clinical
utility.

### Federated client interpretation

The public dataset does not provide a reliable hospital identifier.
Therefore, the federated clients are simulated patient-level partitions,
not actual hospitals or independent healthcare institutions.

## Data preparation and leakage prevention

Repeated encounters per patient create a risk of patient overlap between
training and evaluation data. The project uses patient-group-disjoint
partitions:

  Partition       Encounters
  ------------ -------------
  Training            71,326
  Validation          15,332
  Test                15,108
  **Total**      **101,766**

The preprocessing pipeline is fitted on training data only. It includes:

-   Numeric median imputation.
-   Numeric standardization.
-   Categorical most-frequent imputation.
-   One-hot encoding with a category limit.
-   Unknown-category handling.

The resulting feature matrix contains 144 transformed features.

The same prepared train, validation, and test partitions are reused
across the multi-seed experiments. This makes comparisons paired on the
same data split.

**Important:** the five-seed analysis measures training and
client-partition variability conditional on one fixed split. It does not
measure full data-sampling uncertainty from independently generated
train/test partitions.

## Experimental design

The controlled ablation evaluates five configurations:

  Configuration       Training approach            Client partition   DP-SGD
  ------------------- ---------------------------- ------------------ --------
  Centralized NN      Centralized neural network   N/A                No
  FedAvg non-IID      Federated                    Dirichlet          No
  FedAvg DP non-IID   Federated                    Dirichlet          Yes
  FedAvg IID          Federated                    IID                No
  FedAvg DP IID       Federated                    IID                Yes

Five random seeds are used:

`42, 123, 2025, 7, 99`

Seeds vary model initialization, minibatch order, DP noise, and
federated client partitioning where applicable. All configurations reuse
the same patient-group-disjoint data split.

The centralized and federated optimization procedures have comparable
nominal training budgets, but they are not mathematically identical
optimization procedures.

## Five-seed ablation results

The table reports mean metrics across five seeds.

  ----------------------------------------------------------------------------------
  Configuration       PR-AUC    ROC-AUC   Precision     Recall         F1         F2
  --------------- ---------- ---------- ----------- ---------- ---------- ----------
  Centralized NN      0.2145     0.6719      0.1433     0.7833     0.2422     0.4136

  FedAvg, no DP,      0.2038     0.6665      0.1458     0.7709     0.2452     0.4149
  non-IID                                                                 

  FedAvg, DP,         0.1689     0.6092      0.1224     0.8451     0.2139     0.3875
  non-IID                                                                 

  FedAvg, no DP,      0.2057     0.6686      0.1453     0.7847     0.2452     0.4173
  IID                                                                     

  FedAvg, DP, IID     0.1693     0.6099      0.1218     0.8538     0.2131     0.3875
  ----------------------------------------------------------------------------------

These are five-seed averages, not metrics from a single trained model.

### Main findings

**1. Centralized training achieved the strongest ranking performance.**

The centralized neural network achieved mean PR-AUC of 0.2145 and
ROC-AUC of 0.6719. Non-private federated configurations approached, but
did not match, its ranking performance.

**2. Differential privacy introduced a measurable utility trade-off.**

Across both IID and non-IID configurations, enabling DP-SGD reduced
PR-AUC and precision while increasing recall.

For the non-IID comparison, the paired mean changes when enabling DP
were approximately:

  Metric         Change
  ----------- ---------
  PR-AUC        -0.0348
  ROC-AUC       -0.0574
  Precision     -0.0234
  Recall        +0.0742
  F1            -0.0314
  F2            -0.0275

This illustrates that privacy-related optimization constraints can
materially affect model utility.

**3. IID versus non-IID partitioning had smaller effects in this
experiment.**

The IID and non-IID non-private configurations produced relatively
similar aggregate results. This is specific to this dataset, partition
strategy, and training setup; it is not evidence that client
heterogeneity is generally unimportant.

**4. Five seeds provide a stability check, not statistical proof.**

The experiments report means and standard deviations and use paired
comparisons by seed. Five seeds are insufficient to support strong
statistical significance claims.

## Differential privacy reporting

The DP experiments use Opacus for per-sample gradient clipping and noise
addition.

Experimental mean maximum-client epsilon estimates:

  Configuration                  Mean epsilon   Standard deviation
  ----------------------- ------------------- --------------------
  FedAvg DP non-IID                    3.6155               0.1789
  FedAvg DP IID                        3.3043               0.0000
  Non-DP configurations     N/A (DP disabled)                  N/A

Epsilon is not reported as zero for non-DP configurations because
differential privacy is disabled in those experiments.

The reported epsilon values are experimental accounting estimates under
the implemented assumptions. Secure RNG was disabled during these
experiments. The implementation is not a formally audited privacy
deployment.

Additional limitations:

-   No secure aggregation.
-   No encrypted distributed communication protocol.
-   No real hospital boundaries or independent institutions.
-   Class weights are calculated using global training labels before
    client partitioning.
-   Preprocessing is fitted globally on the training partition before
    client partitioning.
-   These global operations expose information that would require
    explicit treatment in a real federated design.

## Evaluation and analysis

The evaluation workflow includes:

-   PR-AUC and ROC-AUC.
-   Precision, recall, F1, and F2.
-   Confusion matrices.
-   Precision-recall and ROC curves.
-   Probability distributions.
-   Calibration curves.
-   Threshold sensitivity analysis.
-   Exploratory age, gender, and race subgroup metrics.
-   Paired multi-seed ablation comparisons.

Thresholds are selected using validation data. The held-out test
partition is used for final evaluation after model training and
threshold selection.

The threshold analysis demonstrates that operating-point selection
changes precision, recall, and the volume of cases flagged for review.
Comparisons of thresholded metrics therefore describe
model-and-threshold systems, not only learned representations.

Subgroup metrics are descriptive. They are not a formal fairness audit,
do not establish causal discrimination, and may be unstable for smaller
groups.

Calibration plots are exploratory. Neither retrospective discrimination
metrics nor calibration plots establish clinical utility.

## Project architecture

```text
federated-readmission-platform/
├── api.py
├── prepare_data.py
├── train_centralized.py
├── train_federated.py
├── src/
│   ├── api.py
│   ├── config.py
│   ├── data.py
│   ├── metrics.py
│   ├── model.py
│   ├── train_centralized.py
│   └── train_federated.py
├── experiments/
│   ├── run_multiseed.py
│   ├── run_ablation.py
│   ├── analyze_ablation_results.py
│   ├── analyze_thresholds.py
│   ├── analyze_subgroups.py
│   ├── evaluate_models.py
│   └── results/
│       ├── ablation_multiseed/
│       │   ├── aggregate metrics and per-seed results
│       │   └── analysis/
│       │       ├── ablation_findings.md
│       │       └── figures/
│       └── seed_42/
│           └── artifacts/evaluation/
├── data/
│   └── raw/
│       └── README.md
├── artifacts/
├── docs/
│   └── MODEL_CARD.md
├── tests/
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .env.example
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

Generated data, trained model binaries, MLflow databases, and local
environment files should not be committed to the source repository.

## Environment setup

Developed and tested on Ubuntu with Python 3.12.

Create and activate a virtual environment:

``` bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install a compatible CPU build of PyTorch for your Python version and
platform using the official PyTorch installation selector:

https://pytorch.org/get-started/locally/

Then install the project dependencies:

``` bash
pip install -r requirements.txt
```

The project pins versions for its principal Python dependencies.
Serialized scikit-learn artifacts are version-sensitive; use compatible
dependency versions when loading existing artifacts.

## Obtain and prepare the dataset

Download the UCI dataset and place the source files in:

``` text
data/raw/diabetic_data.csv
data/raw/IDS_mapping.csv
```

Prepare the processed dataset:

``` bash
python prepare_data.py
```

This creates the processed patient-group-disjoint partitions and fitted
preprocessing artifact.

Do not regenerate the prepared split between seeds when reproducing the
fixed-split multi-seed experiments.

## Training

Run centralized training:

``` bash
python -m src.train_centralized
```

Run federated training:

``` bash
python -m src.train_federated
```

The default random seed is 42. It can be changed through the
environment:

``` bash
RANDOM_STATE=123 python -m src.train_centralized
RANDOM_STATE=123 python -m src.train_federated
```

Important federated configuration variables include:

  -----------------------------------------------------------------------------
  Variable                                        Default Purpose
  -------------------------- ---------------------------- ---------------------
  `RANDOM_STATE`                                       42 Training and
                                                          partition seed

  `DETERMINISTIC_TRAINING`                           true PyTorch deterministic
                                                          algorithm enforcement

  `FEDERATED_CLIENTS`                                   3 Number of simulated
                                                          clients

  `FEDERATED_ROUNDS`                                    3 FedAvg rounds

  `LOCAL_EPOCHS`                                        1 Local epochs per
                                                          round

  `BATCH_SIZE`                                        256 Client batch size

  `DIRICHLET_ALPHA`                                   5.0 Dirichlet label-skew
                                                          parameter

  `DP_NOISE_MULTIPLIER`                               1.1 DP-SGD noise
                                                          multiplier

  `DP_MAX_GRAD_NORM`                                  1.0 Per-sample gradient
                                                          clipping norm

  `DP_DELTA`                                         1e-5 Target delta
  -----------------------------------------------------------------------------

## Reproduce multi-seed experiments

Run centralized and federated experiments:

``` bash
python experiments/run_multiseed.py \
    --seeds 42 123 2025 7 99
```

Run the controlled five-configuration ablation:

``` bash
python -m experiments.run_ablation \
    --seeds 42 123 2025 7 99 \
    --output-dir experiments/results/ablation_multiseed
```

Analyze the ablation results:

``` bash
python -m experiments.analyze_ablation_results
```

The ablation runner refuses to overwrite populated output directories
unless `--overwrite` is explicitly provided.

## Tests

Run the automated test suite:

``` bash
python -m pytest -v
```

## MLflow tracking

The project uses MLflow with a local SQLite tracking database
(`mlflow.db`).

The database is local experiment state and is not intended to be
included in the source release archive.

## API service

The FastAPI application is defined in `src/api.py`.

Start the API:

``` bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

The service requires compatible trained model artifacts at the
configured paths.

## Responsible use and limitations

This project is a retrospective research and portfolio demonstration.

It does not establish:

-   Clinical validity or prospective clinical utility.
-   Improved patient outcomes.
-   External validity on contemporary hospital populations.
-   Causal relationships.
-   A formal fairness guarantee.
-   A formal privacy guarantee.
-   HIPAA compliance or regulatory approval.
-   Production readiness for clinical decisions.

The data is historical, and the modeling choices, label definition, and
retrospective evaluation all constrain interpretation.

Real-world deployment would require independent clinical validation,
privacy and security review, governance, prospective evaluation,
operational monitoring, and appropriate regulatory and legal review.

## License and data provenance

The project source code is distributed under the repository license.

The UCI dataset remains subject to its own terms and provenance. Do not
redistribute the raw dataset as part of this project's source archive
without confirming the applicable terms.
