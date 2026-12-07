"""Leakage-aware threshold comparison for centralized and federated models.

Thresholds are selected using validation probabilities only.
The held-out test set is used only for final evaluation.
No models are retrained and no preprocessing is refitted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import ARTIFACT_DIR
from src.data import load_split

from experiments.evaluate_models import (
    load_models,
    predict_centralized,
    predict_federated,
)


MIN_VALIDATION_RECALL = 0.75


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare validation-selected operating thresholds."
    )

    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=ARTIFACT_DIR,
        help="Directory containing trained model artifacts.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for threshold analysis.",
    )

    return parser.parse_args()


def select_max_fbeta(y_true, probabilities, beta):
    """Select the threshold maximizing F-beta on validation data."""

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
    )

    # The final precision/recall values have no corresponding threshold.
    precision = precision[:-1]
    recall = recall[:-1]

    beta_squared = beta ** 2

    denominator = (
        beta_squared * precision + recall
    )

    scores = np.divide(
        (1 + beta_squared) * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )

    best_score = np.max(scores)
    best_indices = np.flatnonzero(scores == best_score)

    # Prefer the higher threshold when scores tie.
    best_index = best_indices[
        np.argmax(thresholds[best_indices])
    ]

    return {
        "threshold": float(thresholds[best_index]),
        "validation_objective": float(best_score),
        "validation_precision": float(precision[best_index]),
        "validation_recall": float(recall[best_index]),
    }


def select_min_fpr_at_recall(
    y_true,
    probabilities,
    minimum_recall=MIN_VALIDATION_RECALL,
):
    """Minimize validation FPR subject to a recall constraint."""

    fpr, tpr, thresholds = roc_curve(
        y_true,
        probabilities,
    )

    feasible = np.flatnonzero(tpr >= minimum_recall)

    if len(feasible) == 0:
        raise ValueError(
            f"No threshold achieves validation recall >= "
            f"{minimum_recall:.3f}."
        )

    best_fpr = np.min(fpr[feasible])

    best_indices = feasible[
        fpr[feasible] == best_fpr
    ]

    # Prefer the higher threshold when FPR values tie.
    best_index = best_indices[
        np.argmax(thresholds[best_indices])
    ]

    return {
        "threshold": float(thresholds[best_index]),
        "validation_objective": float(fpr[best_index]),
        "validation_fpr": float(fpr[best_index]),
        "validation_recall": float(tpr[best_index]),
        "minimum_validation_recall": float(minimum_recall),
    }


def evaluate_at_threshold(y_true, probabilities, threshold):
    """Calculate operating-point metrics at a fixed threshold."""

    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    return {
        "threshold": float(threshold),
        "pr_auc": float(
            average_precision_score(y_true, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f2": float(
            fbeta_score(
                y_true,
                predictions,
                beta=2,
                zero_division=0,
            )
        ),
        "false_positive_rate": float(
            fp / (fp + tn) if (fp + tn) else 0.0
        ),
        "predicted_positive_count": int(predictions.sum()),
        "predicted_positive_pct": float(
            100 * predictions.mean()
        ),
        "actual_positive_count": int(y_true.sum()),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "brier_score": float(
            np.mean((probabilities - y_true) ** 2)
        ),
        "log_loss": float(
            log_loss(
                y_true,
                probabilities,
                labels=[0, 1],
            )
        ),
    }


def main():
    args = parse_args()

    artifact_dir = args.artifact_dir

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else artifact_dir / "evaluation" / "threshold_analysis"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load existing fitted models and their original thresholds.
    (
        centralized_model,
        centralized_original_threshold,
        federated_model,
        federated_original_threshold,
    ) = load_models(artifact_dir)

    # Load the existing prepared splits.
    X_val, y_val, _ = load_split("validation")
    X_test, y_test, _ = load_split("test")

    y_val = np.asarray(y_val).astype(int)
    y_test = np.asarray(y_test).astype(int)

    # Generate probabilities without fitting or retraining anything.
    validation_probabilities = {
        "centralized": predict_centralized(
            centralized_model,
            X_val,
        ),
        "federated": predict_federated(
            federated_model,
            X_val,
        ),
    }

    test_probabilities = {
        "centralized": predict_centralized(
            centralized_model,
            X_test,
        ),
        "federated": predict_federated(
            federated_model,
            X_test,
        ),
    }

    original_thresholds = {
        "centralized": centralized_original_threshold,
        "federated": federated_original_threshold,
    }

    results = []
    selection_details = {}

    strategies = [
        "original_f2_threshold",
        "maximum_f1",
        "maximum_f2",
        "minimum_fpr_at_recall_75",
    ]

    for model_name in ["centralized", "federated"]:
        val_probs = validation_probabilities[model_name]
        test_probs = test_probabilities[model_name]

        selection_details[model_name] = {}

        # The original artifact threshold was already selected using
        # validation data during the original training workflow.
        selections = {
            "original_f2_threshold": {
                "threshold": original_thresholds[model_name],
                "selection_method": "Existing artifact threshold",
            },
            "maximum_f1": {
                **select_max_fbeta(
                    y_val,
                    val_probs,
                    beta=1.0,
                ),
                "selection_method": "Maximum validation F1",
            },
            "maximum_f2": {
                **select_max_fbeta(
                    y_val,
                    val_probs,
                    beta=2.0,
                ),
                "selection_method": "Maximum validation F2",
            },
            "minimum_fpr_at_recall_75": {
                **select_min_fpr_at_recall(
                    y_val,
                    val_probs,
                    minimum_recall=MIN_VALIDATION_RECALL,
                ),
                "selection_method": (
                    "Minimum validation FPR subject to "
                    "validation recall >= 0.75"
                ),
            },
        }

        for strategy in strategies:
            selection = selections[strategy]
            threshold = float(selection["threshold"])

            validation_metrics = evaluate_at_threshold(
                y_val,
                val_probs,
                threshold,
            )

            test_metrics = evaluate_at_threshold(
                y_test,
                test_probs,
                threshold,
            )

            row = {
                "model": model_name,
                "strategy": strategy,
                "selection_method": selection["selection_method"],
                "threshold": threshold,
                "validation_precision": validation_metrics["precision"],
                "validation_recall": validation_metrics["recall"],
                "validation_f1": validation_metrics["f1"],
                "validation_f2": validation_metrics["f2"],
                "validation_fpr": validation_metrics[
                    "false_positive_rate"
                ],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_f2": test_metrics["f2"],
                "test_fpr": test_metrics["false_positive_rate"],
                "test_predicted_positive_pct": test_metrics[
                    "predicted_positive_pct"
                ],
                "test_true_positives": test_metrics["true_positives"],
                "test_false_positives": test_metrics["false_positives"],
                "test_false_negatives": test_metrics["false_negatives"],
                "test_true_negatives": test_metrics["true_negatives"],
                "test_brier_score": test_metrics["brier_score"],
                "test_log_loss": test_metrics["log_loss"],
                "test_pr_auc": test_metrics["pr_auc"],
                "test_roc_auc": test_metrics["roc_auc"],
            }

            results.append(row)

            selection_details[model_name][strategy] = {
                "selection": selection,
                "validation_metrics": validation_metrics,
                "test_metrics": test_metrics,
            }

    results_df = pd.DataFrame(results)

    csv_path = output_dir / "threshold_comparison.csv"
    json_path = output_dir / "threshold_analysis.json"

    results_df.to_csv(
        csv_path,
        index=False,
    )

    report = {
        "experiment": "Validation-selected threshold comparison",
        "validation_encounters": int(len(y_val)),
        "test_encounters": int(len(y_test)),
        "validation_positive_rate": float(y_val.mean()),
        "test_positive_rate": float(y_test.mean()),
        "minimum_validation_recall_constraint": MIN_VALIDATION_RECALL,
        "threshold_selection_data": "validation",
        "final_evaluation_data": "test",
        "test_used_for_threshold_selection": False,
        "models_retrained": False,
        "strategies": selection_details,
    }

    with json_path.open("w") as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    display_columns = [
        "model",
        "strategy",
        "threshold",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_f2",
        "test_fpr",
        "test_predicted_positive_pct",
        "test_false_positives",
        "test_false_negatives",
    ]

    print("\nTHRESHOLD COMPARISON")
    print("=" * 120)
    print(
        results_df[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nEXPERIMENT DETAILS")
    print("=" * 120)
    print(f"Validation encounters: {len(y_val):,}")
    print(f"Test encounters:       {len(y_test):,}")
    print(f"Validation prevalence: {y_val.mean():.4%}")
    print(f"Test prevalence:       {y_test.mean():.4%}")
    print(
        "Minimum validation recall constraint: "
        f"{MIN_VALIDATION_RECALL:.0%}"
    )
    print("Models retrained: No")
    print("Test used for threshold selection: No")

    print("\nOUTPUT FILES")
    print("=" * 120)
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
