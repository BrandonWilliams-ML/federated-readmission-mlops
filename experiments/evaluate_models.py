
"""Standalone, leakage-aware evaluation of centralized and federated models.

Loads existing trained artifacts and the existing held-out test split.
Does not retrain models, fit preprocessing, or select thresholds on test data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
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
from src.model import ReadmissionNet


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate existing centralized and federated models."
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=ARTIFACT_DIR,
        help="Directory containing both trained model artifacts.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to ARTIFACT_DIR/evaluation.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=10,
        help="Number of bins for calibration curves.",
    )
    return parser.parse_args()


def load_models(artifact_dir: Path):
    """Load both trained models and their validation-selected thresholds."""

    centralized_path = artifact_dir / "centralized_model.joblib"
    federated_path = artifact_dir / "federated_model.pt"

    if not centralized_path.exists():
        raise FileNotFoundError(f"Missing artifact: {centralized_path}")

    if not federated_path.exists():
        raise FileNotFoundError(f"Missing artifact: {federated_path}")

    # Centralized artifact stores the fitted sklearn estimator and metadata.
    centralized_artifact = joblib.load(centralized_path)

    if "model" not in centralized_artifact:
        raise KeyError(
            "Centralized artifact does not contain the expected 'model' key."
        )

    centralized_model = centralized_artifact["model"]
    centralized_threshold = float(centralized_artifact["threshold"])

    # Federated artifact stores the PyTorch state_dict and input dimension.
    federated_artifact = torch.load(
        federated_path,
        map_location="cpu",
        weights_only=True,
    )

    input_dim = int(federated_artifact["input_dim"])

    federated_model = ReadmissionNet(input_dim=input_dim)
    federated_model.load_state_dict(federated_artifact["state_dict"])
    federated_model.eval()

    federated_threshold = float(federated_artifact["threshold"])

    return (
        centralized_model,
        centralized_threshold,
        federated_model,
        federated_threshold,
    )


def predict_centralized(model, X):
    """Return positive-class probabilities from sklearn."""
    return model.predict_proba(X)[:, 1]


def predict_federated(model, X):
    """Return positive-class probabilities from the PyTorch model."""
    model.eval()

    with torch.no_grad():
        features = torch.from_numpy(
            np.asarray(X, dtype=np.float32)
        )

        logits = model(features)
        probabilities = torch.softmax(logits, dim=1)[:, 1]

    return probabilities.cpu().numpy()


def probability_summary(probabilities):
    """Return useful probability distribution diagnostics."""
    quantiles = np.quantile(
        probabilities,
        [0.00, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1.00],
    )

    names = [
        "min", "p01", "p05", "p25", "p50",
        "p75", "p95", "p99", "max",
    ]

    return {
        name: float(value)
        for name, value in zip(names, quantiles)
    }


def error_labels(y_true, y_pred):
    """Describe each prediction as TP, FP, TN, or FN."""
    labels = []

    for actual, predicted in zip(y_true, y_pred):
        if actual == 1 and predicted == 1:
            labels.append("TP")
        elif actual == 0 and predicted == 1:
            labels.append("FP")
        elif actual == 0 and predicted == 0:
            labels.append("TN")
        else:
            labels.append("FN")

    return labels


def evaluate_model(y_true, probabilities, threshold):
    """Evaluate one model using its preselected operating threshold."""
    predictions = (probabilities >= threshold).astype(int)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "f2": float(
            fbeta_score(y_true, predictions, beta=2, zero_division=0)
        ),
        "brier_score": float(
            brier_score_loss(y_true, probabilities)
        ),
        "log_loss": float(
            log_loss(y_true, probabilities, labels=[0, 1])
        ),
        "confusion_matrix": matrix.tolist(),
        "true_negatives": int(matrix[0, 0]),
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0]),
        "true_positives": int(matrix[1, 1]),
        "predicted_positive_count": int(predictions.sum()),
        "actual_positive_count": int(y_true.sum()),
        "classification_report": classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=["not_readmitted_within_30d", "readmitted_within_30d"],
            output_dict=True,
            zero_division=0,
        ),
        "probability_summary": probability_summary(probabilities),
    }


def save_confusion_matrices(results, output_dir):
    """Plot side-by-side confusion matrices."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, name in zip(
        axes,
        ["centralized", "federated"],
    ):
        matrix = np.asarray(results[name]["confusion_matrix"])

        ax.imshow(matrix, cmap="Blues")
        ax.set_title(f"{name.title()} Model")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
        ax.set_xticks([0, 1], ["Negative", "Positive"])
        ax.set_yticks([0, 1], ["Negative", "Positive"])

        for row in range(2):
            for col in range(2):
                ax.text(
                    col,
                    row,
                    f"{matrix[row, col]:,}",
                    ha="center",
                    va="center",
                    fontsize=12,
                )

    fig.suptitle("Held-Out Test Set: Confusion Matrices")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=160)
    plt.close(fig)


def save_precision_recall_curve(y_true, probabilities, output_dir):
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, probs in probabilities.items():
        precision, recall, _ = precision_recall_curve(y_true, probs)
        score = average_precision_score(y_true, probs)

        ax.plot(
            recall,
            precision,
            label=f"{name.title()} (AP={score:.3f})",
        )

    ax.set_title("Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curve.png", dpi=160)
    plt.close(fig)


def save_roc_curve(y_true, probabilities, output_dir):
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, probs in probabilities.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        score = roc_auc_score(y_true, probs)

        ax.plot(
            fpr,
            tpr,
            label=f"{name.title()} (AUC={score:.3f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    ax.set_title("Receiver Operating Characteristic")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curve.png", dpi=160)
    plt.close(fig)


def save_calibration_curves(y_true, probabilities, output_dir, bins):
    """Compare predicted probabilities with observed event frequencies."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, probs in probabilities.items():
        fraction_positive, mean_predicted = calibration_curve(
            y_true,
            probs,
            n_bins=bins,
            strategy="quantile",
        )

        ax.plot(
            mean_predicted,
            fraction_positive,
            marker="o",
            label=name.title(),
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    ax.set_title("Probability Calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive frequency")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "calibration_curves.png", dpi=160)
    plt.close(fig)


def save_probability_distributions(probabilities, output_dir):
    fig, ax = plt.subplots(figsize=(9, 6))

    for name, probs in probabilities.items():
        ax.hist(
            probs,
            bins=50,
            alpha=0.5,
            density=True,
            label=name.title(),
        )

    ax.set_title("Predicted Probability Distributions")
    ax.set_xlabel("Predicted probability of readmission within 30 days")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "probability_distributions.png", dpi=160)
    plt.close(fig)


def save_predictions(y_true, probabilities, thresholds, output_dir):
    """Save per-row predictions without exporting patient identifiers."""
    frame = pd.DataFrame({
        "test_row_index": np.arange(len(y_true)),
        "actual": y_true,
    })

    for name, probs in probabilities.items():
        predictions = (probs >= thresholds[name]).astype(int)

        frame[f"{name}_probability"] = probs
        frame[f"{name}_prediction"] = predictions
        frame[f"{name}_error_type"] = error_labels(y_true, predictions)
        frame[f"{name}_correct"] = predictions == y_true

    frame.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )


def main():
    args = parse_args()

    artifact_dir = args.artifact_dir
    output_dir = args.output_dir or artifact_dir / "evaluation"

    if args.bins < 2:
        raise ValueError("--bins must be at least 2.")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading artifacts from: {artifact_dir}")
    print(f"Writing evaluation outputs to: {output_dir}")

    (
        centralized_model,
        centralized_threshold,
        federated_model,
        federated_threshold,
    ) = load_models(artifact_dir)

    # Reuse the existing held-out test split. No preprocessing is fitted here.
    X_test, y_test, _ = load_split("test")

    y_test = np.asarray(y_test, dtype=int)
    X_test = np.asarray(X_test, dtype=np.float32)

    centralized_probabilities = predict_centralized(
        centralized_model,
        X_test,
    )

    federated_probabilities = predict_federated(
        federated_model,
        X_test,
    )

    if len(centralized_probabilities) != len(y_test):
        raise RuntimeError("Centralized predictions do not match test labels.")

    if len(federated_probabilities) != len(y_test):
        raise RuntimeError("Federated predictions do not match test labels.")

    probabilities = {
        "centralized": centralized_probabilities,
        "federated": federated_probabilities,
    }

    thresholds = {
        "centralized": centralized_threshold,
        "federated": federated_threshold,
    }

    results = {
        name: evaluate_model(
            y_test,
            probabilities[name],
            thresholds[name],
        )
        for name in probabilities
    }

    report = {
        "evaluation": {
            "test_rows": int(len(y_test)),
            "positive_test_rows": int(y_test.sum()),
            "negative_test_rows": int((y_test == 0).sum()),
            "positive_rate": float(y_test.mean()),
            "threshold_selection": "Previously selected using validation data",
            "test_set_used_for_threshold_selection": False,
            "patient_identifiers_exported": False,
        },
        "models": results,
    }

    (output_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2)
    )

    save_confusion_matrices(results, output_dir)
    save_precision_recall_curve(y_test, probabilities, output_dir)
    save_roc_curve(y_test, probabilities, output_dir)
    save_calibration_curves(
        y_test,
        probabilities,
        output_dir,
        args.bins,
    )
    save_probability_distributions(probabilities, output_dir)
    save_predictions(y_test, probabilities, thresholds, output_dir)

    comparison = pd.DataFrame([
        {
            "model": name,
            "threshold": results[name]["threshold"],
            "PR_AUC": results[name]["pr_auc"],
            "ROC_AUC": results[name]["roc_auc"],
            "precision": results[name]["precision"],
            "recall": results[name]["recall"],
            "F1": results[name]["f1"],
            "F2": results[name]["f2"],
            "Brier": results[name]["brier_score"],
            "log_loss": results[name]["log_loss"],
            "false_positives": results[name]["false_positives"],
            "false_negatives": results[name]["false_negatives"],
        }
        for name in results
    ])

    comparison.to_csv(
        output_dir / "model_comparison.csv",
        index=False,
    )

    print("\n=== Held-Out Test Set Comparison ===")
    print(comparison.to_string(index=False))

    print("\n=== Output Files ===")
    for path in sorted(output_dir.iterdir()):
        print(path)

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
