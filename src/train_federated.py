"""In-process FedAvg simulation with optional client-level DP-SGD.

Clients are simulated patient-level partitions, not real hospitals.
This simulation shares one process and is not a security boundary.
No secure aggregation is implemented.

Defaults intentionally preserve the original experiment:
  DP enabled + Dirichlet (label-skewed) client partitions.
"""
from __future__ import annotations

import copy
import json
import os
import random

import mlflow
import numpy as np
import torch
from opacus import PrivacyEngine
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    ARTIFACT_DIR,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    PROCESSED_DIR,
)
from .data import load_split, prepare_data
from .metrics import binary_metrics, choose_threshold
from .model import ReadmissionNet


SEED = int(os.getenv("RANDOM_STATE", "42"))
DETERMINISTIC_TRAINING = (
    os.getenv("DETERMINISTIC_TRAINING", "true").lower()
    in {"1", "true", "yes", "on"}
)
DEVICE = torch.device("cpu")


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)


def dirichlet_partition(
    y: np.ndarray, n_clients: int = 3, alpha: float = 5.0, seed: int = SEED
) -> list[np.ndarray]:
    """Partition indices with label skew using a symmetric Dirichlet draw."""
    if n_clients < 2:
        raise ValueError("At least two clients are required.")
    if alpha <= 0:
        raise ValueError("DIRICHLET_ALPHA must be positive.")

    rng = np.random.default_rng(seed)
    labels = np.asarray(y)
    buckets: list[list[int]] = [[] for _ in range(n_clients)]

    for label in np.unique(labels):
        indices = np.where(labels == label)[0]
        rng.shuffle(indices)
        proportions = rng.dirichlet(np.repeat(alpha, n_clients))
        cuts = (np.cumsum(proportions)[:-1] * len(indices)).astype(int)
        for bucket, chunk in zip(buckets, np.split(indices, cuts)):
            bucket.extend(chunk.tolist())

    for bucket in buckets:
        rng.shuffle(bucket)
    return [np.asarray(bucket, dtype=np.int64) for bucket in buckets]


def iid_partition(
    n_rows: int, n_clients: int = 3, seed: int = SEED
) -> list[np.ndarray]:
    """Randomly distribute rows across clients, with near-equal client sizes."""
    if n_clients < 2:
        raise ValueError("At least two clients are required.")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_rows)
    return [
        np.asarray(part, dtype=np.int64)
        for part in np.array_split(indices, n_clients)
    ]


def train_client(
    global_state,
    X: np.ndarray,
    y: np.ndarray,
    class_weights: np.ndarray,
    dp_enabled: bool,
    noise_multiplier: float,
    max_grad_norm: float,
    delta: float,
    local_epochs: int,
    batch_size: int,
    seed: int,
):
    """Train one client locally, optionally wrapping its optimizer in Opacus."""
    torch.manual_seed(seed)
    model = ReadmissionNet(X.shape[1]).to(DEVICE)
    model.load_state_dict(global_state)

    dataset = TensorDataset(
        torch.from_numpy(X).float(),
        torch.from_numpy(y).long(),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    privacy_engine = None

    if dp_enabled:
        privacy_engine = PrivacyEngine(accountant="rdp")
        model, optimizer, loader = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=loader,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
        )

    weights_tensor = torch.as_tensor(
        class_weights, dtype=torch.float32, device=DEVICE
    )
    loss_fn = nn.CrossEntropyLoss(weight=weights_tensor)
    model.train()

    for _ in range(local_epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb.to(DEVICE))
            loss = loss_fn(logits, yb.to(DEVICE))
            loss.backward()
            optimizer.step()

    base_model = getattr(model, "_module", model)
    epsilon = (
        float(privacy_engine.get_epsilon(delta=delta))
        if privacy_engine is not None
        else 0.0
    )
    return copy.deepcopy(base_model.state_dict()), len(dataset), epsilon


def evaluate(model, X: np.ndarray) -> np.ndarray:
    """Return positive-class probabilities."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X).float())
        return torch.softmax(logits, dim=1)[:, 1].cpu().numpy()


def probability_summary(probabilities: np.ndarray) -> dict[str, float]:
    probabilities = np.asarray(probabilities, dtype=float)
    quantiles = np.quantile(
        probabilities, [0.00, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1.00]
    )
    names = ["min", "p01", "p05", "p25", "p50", "p75", "p95", "p99", "max"]
    return {name: float(value) for name, value in zip(names, quantiles)}


def main() -> None:
    seed_everything(SEED, deterministic=DETERMINISTIC_TRAINING)
    dp_enabled = env_bool("FEDERATED_DP_ENABLED", True)
    partition_strategy = os.getenv("CLIENT_PARTITION", "dirichlet").lower()
    if partition_strategy not in {"iid", "dirichlet"}:
        raise ValueError("CLIENT_PARTITION must be 'iid' or 'dirichlet'.")

    if not (PROCESSED_DIR / "train.npz").exists():
        prepare_data()

    X_train, y_train, _ = load_split("train")
    X_val, y_val, _ = load_split("validation")
    X_test, y_test, _ = load_split("test")

    class_counts = np.bincount(y_train.astype(int), minlength=2)
    if np.any(class_counts == 0):
        raise ValueError("Both classes must be present in training data.")
    class_weights = (len(y_train) / (2.0 * class_counts)).astype(np.float32)

    n_clients = int(os.getenv("FEDERATED_CLIENTS", "3"))
    rounds = int(os.getenv("FEDERATED_ROUNDS", "3"))
    local_epochs = int(os.getenv("LOCAL_EPOCHS", "1"))
    batch_size = int(os.getenv("BATCH_SIZE", "256"))
    noise = float(os.getenv("DP_NOISE_MULTIPLIER", "1.1"))
    clip = float(os.getenv("DP_MAX_GRAD_NORM", "1.0"))
    delta = float(os.getenv("DP_DELTA", "1e-5"))
    alpha = float(os.getenv("DIRICHLET_ALPHA", "5.0"))

    if n_clients < 2 or rounds < 1 or local_epochs < 1 or batch_size < 1:
        raise ValueError("Clients, rounds, epochs, and batch size must be positive (clients >= 2).")
    if not 0 < delta < 1:
        raise ValueError("DP_DELTA must be between 0 and 1.")
    if dp_enabled and noise <= 0:
        raise ValueError("DP_NOISE_MULTIPLIER must be positive when DP is enabled.")

    if partition_strategy == "iid":
        partitions = iid_partition(len(y_train), n_clients=n_clients, seed=SEED)
    else:
        partitions = dirichlet_partition(
            y_train, n_clients=n_clients, alpha=alpha, seed=SEED
        )
    if any(len(part) < 2 for part in partitions):
        raise RuntimeError("A federated client received too few records.")

    global_model = ReadmissionNet(X_train.shape[1]).to(DEVICE)
    state = copy.deepcopy(global_model.state_dict())
    epsilon_by_client = [0.0] * n_clients
    round_history = []
    per_round_delta = delta / rounds

    print(f"Seed: {SEED}")
    print(f"DP enabled: {dp_enabled}")
    print(f"Client partition: {partition_strategy}")
    print(f"Partition sizes: {[len(p) for p in partitions]}")
    print(f"Partition positive rates: {[float(y_train[p].mean()) for p in partitions]}")

    for round_id in range(1, rounds + 1):
        updates, client_sizes, round_epsilons = [], [], []

        for client_id, indices in enumerate(partitions):
            client_seed = SEED + round_id * 100 + client_id
            updated, count, epsilon = train_client(
                state,
                X_train[indices],
                y_train[indices],
                class_weights,
                dp_enabled,
                noise,
                clip,
                per_round_delta,
                local_epochs,
                batch_size,
                client_seed,
            )
            updates.append(updated)
            client_sizes.append(count)
            round_epsilons.append(epsilon)

        total = float(sum(client_sizes))
        state = {
            key: sum(
                update[key] * (size / total)
                for update, size in zip(updates, client_sizes)
            )
            for key in state
        }
        global_model.load_state_dict(state)

        val_prob = evaluate(global_model, X_val)
        val_threshold = choose_threshold(y_val, val_prob)
        val_metrics = binary_metrics(y_val, val_prob, val_threshold)

        epsilon_by_client = [
            previous + current
            for previous, current in zip(epsilon_by_client, round_epsilons)
        ]
        record = {
            "round": round_id,
            "validation_pr_auc": float(val_metrics["pr_auc"]),
            "validation_f2": float(val_metrics["f2"]),
            "validation_threshold": float(val_threshold),
            "validation_predicted_positive_count": int(
                val_metrics["predicted_positive_count"]
            ),
            "max_client_epsilon": float(max(epsilon_by_client)),
        }
        round_history.append(record)
        print(json.dumps(record))

    val_prob = evaluate(global_model, X_val)
    threshold = choose_threshold(y_val, val_prob)
    test_prob = evaluate(global_model, X_test)
    test_metrics = binary_metrics(y_test, test_prob, threshold)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACT_DIR / "federated_model.pt"
    torch.save(
        {
            "state_dict": global_model.state_dict(),
            "input_dim": X_train.shape[1],
            "threshold": float(threshold),
            "class_weights": class_weights.tolist(),
            "random_state": SEED,
            "deterministic_training": DETERMINISTIC_TRAINING,
            "dp_enabled": dp_enabled,
            "client_partition": partition_strategy,
        },
        model_path,
    )

    report = {
        "experiment_type": "federated_fedavg",
        "random_state": SEED,
        "deterministic_training": DETERMINISTIC_TRAINING,
        "dp_enabled": dp_enabled,
        "client_partition": partition_strategy,
        "test_metrics": test_metrics,
        "threshold": float(threshold),
        "client_count": n_clients,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "dirichlet_alpha": alpha if partition_strategy == "dirichlet" else None,
        "class_counts": class_counts.tolist(),
        "class_weights": class_weights.tolist(),
        "dp_noise_multiplier": noise if dp_enabled else None,
        "dp_max_grad_norm": clip if dp_enabled else None,
        "dp_delta_total": delta if dp_enabled else None,
        "dp_delta_per_round": per_round_delta if dp_enabled else None,
        "client_epsilon_basic_composition_bound": epsilon_by_client,
        "max_client_epsilon_basic_composition_bound": float(max(epsilon_by_client)),
        "validation_probability_summary": probability_summary(val_prob),
        "test_probability_summary": probability_summary(test_prob),
        "round_history": round_history,
        "partition_sizes": [len(p) for p in partitions],
        "partition_positive_rates": [float(y_train[p].mean()) for p in partitions],
    }
    metrics_path = ARTIFACT_DIR / "federated_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2))

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    run_name = (
        f"ablation-fedavg-dp-{int(dp_enabled)}-{partition_strategy}-seed-{SEED}"
    )
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "strategy": "FedAvg",
                "random_state": SEED,
                "deterministic_training": DETERMINISTIC_TRAINING,
                "clients": n_clients,
                "rounds": rounds,
                "local_epochs": local_epochs,
                "batch_size": batch_size,
                "client_partition": partition_strategy,
                "dirichlet_alpha": alpha if partition_strategy == "dirichlet" else "not_applicable",
                "dp_enabled": dp_enabled,
                "dp_noise_multiplier": noise if dp_enabled else "not_applicable",
                "dp_max_grad_norm": clip if dp_enabled else "not_applicable",
                "dp_delta_total": delta if dp_enabled else "not_applicable",
                "threshold_selection": "validation F2",
                "loss": "weighted_cross_entropy",
            }
        )
        mlflow.log_metrics(
            {
                key: float(value)
                for key, value in test_metrics.items()
                if isinstance(value, (int, float, np.integer, np.floating))
            }
        )
        if dp_enabled:
            mlflow.log_metric("max_client_epsilon_basic_composition_bound", max(epsilon_by_client))
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(metrics_path))

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
