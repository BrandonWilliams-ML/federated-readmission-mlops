"""Train a centralized, leakage-aware logistic-regression benchmark."""

import json

import joblib
import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression

from .config import (
    PROCESSED_DIR,
    ARTIFACT_DIR,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
    FEATURES,
    RANDOM_STATE,
)
from .data import prepare_data, load_split
from .metrics import choose_threshold, binary_metrics


def main():
    """Train, evaluate, and track the centralized benchmark."""

    metadata_path = PROCESSED_DIR / "metadata.json"
    if not metadata_path.exists():
        prepare_data()

    X_train, y_train, _ = load_split("train")
    X_val, y_val, _ = load_split("validation")
    X_test, y_test, _ = load_split("test")

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        C=1.0,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    # Select the classification threshold using validation data only.
    val_probabilities = model.predict_proba(X_val)[:, 1]
    threshold = choose_threshold(y_val, val_probabilities)

    # Evaluate the held-out test set once using the selected threshold.
    test_probabilities = model.predict_proba(X_test)[:, 1]
    metrics = binary_metrics(y_test, test_probabilities, threshold)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    preprocessor = joblib.load(PROCESSED_DIR / "preprocessor.joblib")

    artifact = {
        "model": model,
        "preprocessor": preprocessor,
        "threshold": threshold,
        "feature_count": int(X_train.shape[1]),
        "feature_names": FEATURES,
        "model_type": "LogisticRegression",
        "target": "30-day readmission",
        "random_state": RANDOM_STATE,
    }

    artifact_path = ARTIFACT_DIR / "centralized_model.joblib"
    metrics_path = ARTIFACT_DIR / "centralized_metrics.json"

    joblib.dump(artifact, artifact_path, compress=3)
    metrics_path.write_text(json.dumps(metrics, indent=2))

    # MLflow tracking: each seed gets a distinct run name and parameter.
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(
        run_name=f"centralized-logistic-regression-seed-{RANDOM_STATE}"
    ):
        mlflow.log_params({
            "model": "LogisticRegression",
            "class_weight": "balanced",
            "solver": "lbfgs",
            "C": 1.0,
            "random_state": RANDOM_STATE,
            "threshold_selection": "validation F2",
            "threshold": float(threshold),
            "feature_count": int(X_train.shape[1]),
        })

        mlflow.log_metrics({
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float, np.number))
        })
        mlflow.log_artifact(str(artifact_path), artifact_path="model")
        mlflow.log_artifact(str(metrics_path))

    print(json.dumps({
        "random_state": RANDOM_STATE,
        "threshold": threshold,
        "test_metrics": metrics,
        "model_artifact": str(artifact_path),
    }, indent=2))


if __name__ == "__main__":
    main()
