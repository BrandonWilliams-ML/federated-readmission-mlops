
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
)


def choose_threshold(y_true, probabilities, beta=2.0):
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)

    if y_true.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("y_true and probabilities must be one-dimensional.")

    if len(y_true) != len(probabilities):
        raise ValueError("y_true and probabilities must have equal lengths.")

    if len(y_true) == 0:
        raise ValueError("Cannot select a threshold from empty data.")

    if not np.all(np.isin(y_true, [0, 1])):
        raise ValueError("y_true must contain only binary labels: 0 and 1.")

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Predicted probabilities contain non-finite values.")

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Predicted probabilities must be between 0 and 1.")

    if len(np.unique(y_true)) < 2:
        raise ValueError("Threshold selection requires both classes.")

    candidates = np.unique(
        np.quantile(probabilities, np.linspace(0.0, 1.0, 201))
    )

    best_threshold = None
    best_score = -1.0

    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)

        # Exclude thresholds that predict every record as one class.
        predicted_positive_count = int(predictions.sum())

        if predicted_positive_count == 0:
            continue

        if predicted_positive_count == len(predictions):
            continue

        score = fbeta_score(
            y_true,
            predictions,
            beta=beta,
            zero_division=0,
        )

        # Prefer the higher threshold when F-beta scores tie.
        if (
            score > best_score
            or (
                score == best_score
                and (
                    best_threshold is None
                    or threshold > best_threshold
                )
            )
        ):
            best_score = score
            best_threshold = float(threshold)

    if best_threshold is None:
        raise ValueError(
            "Could not find a threshold producing both positive "
            "and negative predictions."
        )

    return best_threshold


def binary_metrics(y_true, probabilities, threshold):
    predictions = (
        np.asarray(probabilities) >= threshold
    ).astype(int)

    return {
        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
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
        "confusion_matrix": (
            confusion_matrix(
                y_true,
                predictions,
            ).tolist()
        ),
        "predicted_positive_count": int(
            predictions.sum()
        ),
        "actual_positive_count": int(
            np.asarray(y_true).sum()
        ),
    }

