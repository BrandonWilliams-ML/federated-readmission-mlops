import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)

from src.config import GROUP
from src.data import load_raw, load_split, patient_group_split


PREDICTIONS_PATH = (
    "experiments/results/seed_42/artifacts/"
    "evaluation/test_predictions.csv"
)

MIN_GROUP_SIZE = 100

# Load existing predictions. No model retraining.
predictions = pd.read_csv(PREDICTIONS_PATH)

# Reconstruct the original patient-group split.
raw = load_raw()
_, _, test_df = patient_group_split(raw)

# Verify exact row alignment before joining demographics.
_, _, saved_test_patient_ids = load_split("test")

reconstructed_ids = test_df[GROUP].to_numpy()

if not np.array_equal(reconstructed_ids, saved_test_patient_ids):
    raise RuntimeError(
        "Test-row alignment verification failed. "
        "Do not continue: reconstructed rows do not match saved test rows."
    )

if len(test_df) != len(predictions):
    raise RuntimeError(
        f"Row-count mismatch: test data={len(test_df)}, "
        f"predictions={len(predictions)}"
    )

print("Test-row alignment verified.")
print(f"Test encounters: {len(test_df):,}")

# Attach demographic fields in verified row order.
df = predictions.copy().reset_index(drop=True)

for column in ["age", "gender", "race"]:
    df[column] = (
        test_df[column]
        .reset_index(drop=True)
        .fillna("Unknown")
        .astype(str)
    )

models = {
    "Centralized": "centralized_prediction",
    "Federated": "federated_prediction",
}

def calculate_metrics(group, prediction_column):
    y_true = group["actual"].astype(int)
    y_pred = group[prediction_column].astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())

    return {
        "encounters": len(group),
        "readmission_rate_pct": 100 * y_true.mean(),
        "predicted_positive_pct": 100 * y_pred.mean(),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "f2": fbeta_score(
            y_true, y_pred, beta=2, zero_division=0
        ),
        "false_positive_rate": (
            fp / (fp + tn) if (fp + tn) else 0.0
        ),
        "false_negatives": fn,
        "false_positives": fp,
    }


all_results = []

for demographic in ["age", "gender", "race"]:
    print("\n" + "=" * 100)
    print(f"SUBGROUP ANALYSIS: {demographic.upper()}")
    print("=" * 100)

    group_sizes = df[demographic].value_counts(dropna=False)

    for subgroup, size in group_sizes.items():
        if size < MIN_GROUP_SIZE:
            print(
                f"Low-support group: {subgroup!r} "
                f"({size} encounters; metrics suppressed)"
            )
            continue

        subset = df[df[demographic] == subgroup]

        for model_name, prediction_column in models.items():
            metrics = calculate_metrics(subset, prediction_column)

            result = {
                "demographic": demographic,
                "subgroup": subgroup,
                "model": model_name,
                **metrics,
            }
            all_results.append(result)

    if all_results:
        current = pd.DataFrame(
            [
                row for row in all_results
                if row["demographic"] == demographic
            ]
        )

        if not current.empty:
            columns = [
                "subgroup",
                "model",
                "encounters",
                "readmission_rate_pct",
                "predicted_positive_pct",
                "precision",
                "recall",
                "f1",
                "f2",
                "false_positive_rate",
                "false_negatives",
                "false_positives",
            ]

            print(
                current[columns].round(4).to_string(index=False)
            )

output_path = (
    "experiments/results/seed_42/artifacts/"
    "evaluation/subgroup_metrics.csv"
)

results = pd.DataFrame(all_results)
results.to_csv(output_path, index=False)

print("\n" + "=" * 100)
print(f"Saved subgroup results to: {output_path}")
print(f"Reported subgroup/model combinations: {len(results)}")
print("Minimum subgroup size:", MIN_GROUP_SIZE)
